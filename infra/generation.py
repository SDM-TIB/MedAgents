"""Pin OpenRouter releases and routing for the two hosted generators.

A private short-lived loopback relay adds the provider restriction that the native
clients cannot both set. It never rewrites instructions, tool calls or messages.
Only the calling harness gets a one-use-run capability. The original OpenRouter
credential stays in the parent and is never placed in a trace or job environment.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

from infra.record import ROOT, now, run, write
from infra.vision import BASE, digest, key, model_info

ROUTES = {
    "chat/completions": ("qwen/qwen4-35b-a3b", "qwen/qwen4-35b-a3b-20261203"),
    "responses": ("thinkingmachines/inkling-2-mini", "thinkingmachines/inkling-2-mini-20261120"),
}
POLICY = {
    "order": ["deepinfra/fp4"],
    "allow_fallbacks": False,
    "data_collection": "deny",
    "quantizations": ["fp4"],
}
ROUTE = re.compile(
    r"/audited/([A-Za-z0-9._-]{1,160})/([A-Za-z0-9._-]{1,100})/v1/(chat/completions|responses)"
)
# Includes full-size PNGs in repeated multimodal turns. This is a transport bound only.
MAXIMUM = 256 * 1024 * 1024


def registry():
    records = {}
    for model, revision in ROUTES.values():
        entry = model_info(model)
        if entry["canonical_slug"] != revision:
            raise RuntimeError(f"release identity changed: {model}")
        records[model] = entry
    return records


def contract(method, raw):
    body = json.loads(raw)
    if not isinstance(body, dict) or body.get("model") != ROUTES[method][0]:
        raise ValueError("unapproved generator or protocol")
    if set(body).intersection(
        {"models", "route", "plugins", "provider", "web_search_options", "transforms"}
    ):
        raise ValueError("unexpected client routing")
    body["provider"] = POLICY
    return body


def identify(meta, event):
    """White-list the reply identity without retaining any generated content."""
    if not isinstance(event, dict):
        return
    if event.get("type") == "response.completed":
        meta["terminal"] = "response.completed"
    if event.get("type") in {"response.failed", "response.incomplete", "error"}:
        meta["stream_error"] = True
    for data in (event, event.get("response")):
        if not isinstance(data, dict):
            continue
        if data.get("error"):
            meta["stream_error"] = True
        name = data.get("model")
        if name:
            if name not in ROUTES[meta["method"]]:
                raise ValueError("unexpected generator")
            meta["reported_model"] = name
        provider = data.get("provider")
        if provider:
            if not isinstance(provider, str) or provider.lower() != "deepinfra":
                raise ValueError("unexpected provider")
            meta["reported_provider"] = provider
        identifier = data.get("id")
        if isinstance(identifier, str) and re.fullmatch(r"(?:gen-|resp_)[a-zA-Z0-9_-]{1,140}", identifier):
            meta.setdefault("request_id", identifier)


class Relay(ThreadingHTTPServer):
    daemon_threads = False
    request_queue_size = 64

    def __init__(self, path, credential):
        super().__init__(("127.0.0.1", 0), Handler)
        self.token = secrets.token_hex(32)
        self.key = credential
        self.path = Path(path)
        self.lock = threading.Lock()

    def handle_error(self, request, client_address):
        # BaseServer otherwise prints exception details including third-party errors.
        self.record({"started": now(), "failure": "unhandled_local_io"})

    def record(self, value):
        with self.lock, self.path.open("a", encoding="utf-8") as f:
            print(json.dumps(value, sort_keys=True), file=f)


class Handler(BaseHTTPRequestHandler):
    server: Relay

    def log_message(self, *args):
        return

    def answer(self, status, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Connection", "close")
        self.end_headers()

    def do_POST(self):
        actual = self.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(actual, ("Bearer " + self.server.token).encode()):
            return self.answer(403, "application/json")
        match = ROUTE.fullmatch(self.path)
        if not match:
            return self.answer(404, "application/json")
        run_id, question_id, method = match.groups()
        meta = {
            "run_id": run_id,
            "question_id": question_id,
            "method": method,
            "started": now(),
            "reported_provider": None,
            "reported_model": None,
            "http_status": None,
        }
        start = time.monotonic()
        sent = False
        try:
            self.connection.settimeout(120)
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 < length <= MAXIMUM or self.headers.get("Transfer-Encoding"):
                raise ValueError("message size or framing")
            raw = self.rfile.read(length)
            if self.headers.get("Content-Encoding", "identity") != "identity":
                raise ValueError("unexpected content encoding")
            body = contract(method, raw)
            meta.update(
                request_sha256=digest(body), requested=body["model"], stream=bool(body.get("stream"))
            )
            headers = {
                "Authorization": "Bearer " + self.server.key,
                "Accept": "text/event-stream" if meta["stream"] else "application/json",
            }
            hashed = hashlib.sha256()
            with requests.Session() as session:
                session.trust_env = False
                with session.post(
                    BASE + "/" + method,
                    json=body,
                    headers=headers,
                    timeout=(15, 300),
                    stream=True,
                    allow_redirects=False,
                ) as response:
                    meta["http_status"] = response.status_code
                    if response.status_code != 200:
                        # Keep requester-visible errors independent of the upstream account state.
                        status = response.status_code if 400 <= response.status_code <= 599 else 502
                        self.answer(status, "application/json")
                        sent = True
                        self.wfile.write(b'{"error":{"message":"pinned upstream unavailable"}}')
                        return
                    if meta["stream"]:
                        if "text/event-stream" not in response.headers.get("Content-Type", "").lower():
                            raise ValueError("unexpected stream")
                        for line in response.iter_lines(chunk_size=512):
                            terminal_delivered = "terminal" in meta
                            if line.startswith(b"data:"):
                                if line[5:].strip() == b"[DONE]":
                                    meta.setdefault("terminal", "done")
                                elif line[5:].strip():
                                    identify(meta, json.loads(line[5:]))
                            if not sent:
                                self.answer(200, "text/event-stream")
                                sent = True
                            hashed.update(line + b"\n")
                            if not meta.get("closed_after_terminal"):
                                try:
                                    self.wfile.write(line + b"\n")
                                except (BrokenPipeError, ConnectionResetError):
                                    if not terminal_delivered:
                                        raise
                                    # Some SDKs close immediately on response.completed.
                                    meta["closed_after_terminal"] = True
                        if "terminal" not in meta:
                            meta["stream_error"] = True
                    else:
                        value = response.content
                        identify(meta, json.loads(value))
                        self.answer(200, "application/json")
                        sent = True
                        hashed.update(value)
                        self.wfile.write(value)
            meta["response_sha256"] = hashed.hexdigest()
        except (ValueError, KeyError, TypeError, OSError, requests.RequestException) as exc:
            meta["failure"] = type(exc).__name__
            if (
                isinstance(exc, ValueError)
                and not isinstance(exc, json.JSONDecodeError)
                and str(exc)
                in {
                    "unexpected generator",
                    "unexpected provider",
                    "unexpected client routing",
                    "unexpected content encoding",
                    "unexpected stream",
                    "message size or framing",
                    "unapproved generator or protocol",
                }
            ):
                meta["detail"] = str(exc)
            if not sent:
                self.answer(502, "application/json")
        finally:
            meta["seconds"] = round(time.monotonic() - start, 4)
            self.server.record(meta)


@contextmanager
def pinned(folder, env=None, *, credential=None):
    """Yield only the subprocess environment for Qwen-Agent and the Inkling SDK."""
    folder = Path(folder)
    path = folder / "upstream.jsonl"
    path.touch(mode=0o600, exist_ok=False)
    relay = Relay(path, credential or key())
    worker = threading.Thread(target=relay.serve_forever, daemon=True)
    env = dict(os.environ if env is None else env)
    env.pop("OPENROUTER_API_KEY", None)
    env.update(CARDIOCITE_PROVIDER_PORT=str(relay.server_port), CARDIOCITE_PROVIDER_TOKEN=relay.token)
    worker.start()
    try:
        yield env
    finally:
        relay.shutdown()
        worker.join()
        relay.server_close()


def smoke():
    models = registry()
    cmd = [
        "build/harness-env/venv/bin/python",
        "-m",
        "pytest",
        "-q",
        "agent/harness/tests/test_live.py",
        "-m",
        "live",
        "-k",
        "inkling2 or qwen4",
        "--tb=short",
    ]
    inputs = [
        Path(__file__),
        ROOT / "infra/vision.py",
        *sorted((ROOT / "agent/harness").rglob("*.py")),
        *sorted((ROOT / "agent/models").glob("*.yaml")),
    ]
    with run("hosted-integration", inputs, {"provider": POLICY, "commands": cmd}, models) as folder:
        with pinned(folder) as env:
            env["CARDIOCITE_LIVE"] = "1"
            with (folder / "test.txt").open("x") as log:
                proc = subprocess.run(
                    cmd, check=False, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
        rows = [json.loads(s) for s in (folder / "upstream.jsonl").read_text().splitlines()]
        summary = {
            "requests": len(rows),
            "exit": proc.returncode,
            "models": sorted({x["reported_model"] for x in rows if x.get("reported_model")}),
            "failures": sum(
                x.get("http_status") != 200 or "failure" in x or x.get("stream_error", False) for x in rows
            ),
        }
        write(folder / "check.json", summary)
        print(summary)
        if proc.returncode or summary["failures"] or len(summary["models"]) != 2:
            raise RuntimeError("inspect hosted synthetic probes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke"])
    parser.parse_args()
    smoke()
