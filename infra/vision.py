"""Private, auditable image requests for corpus construction and reference checks."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from infra.record import ROOT, now, write

BASE = "https://openrouter.ai/api/v1"
SEED = 20261213
_LOCAL = re.compile(r"http://127\.0\.0\.1:[1-9][0-9]{2,4}/v1")
_FINANCIAL = re.compile(r"price|pricing|billing|cost|credits|charge|currency|discount", re.I)


def digest(x: Any) -> str:
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def key(name="OPENROUTER_API_KEY"):
    path = ROOT.parent / ".env"
    if path.stat().st_mode & 0o077:
        raise PermissionError("private environment needed")
    return next(
        s.partition("=")[2].strip().strip("\"'")
        for s in path.read_text().splitlines()
        if s.startswith(name + "=")
    )


def model_info(model, endpoint=BASE):
    if endpoint != BASE:
        if not _LOCAL.fullmatch(endpoint):
            raise ValueError("unapproved endpoint")
        record = requests.get(endpoint + "/models", timeout=10).json()
        return next(
            {k: r.get(k) for k in ("id", "root", "max_model_len")}
            for r in record["data"]
            if r["id"] == model
        )
    registry = requests.get(BASE + "/models", timeout=30).json()["data"]
    return next(
        {
            k: m.get(k)
            for k in (
                "id",
                "canonical_slug",
                "created",
                "hugging_face_id",
                "context_length",
                "architecture",
            )
        }
        for m in registry
        if m["id"] == model
    )


def clean(obj):
    if isinstance(obj, dict):
        return {
            k: clean(v)
            for k, v in obj.items()
            if not _FINANCIAL.search(k)
            and k
            not in {
                "reasoning",
                "reasoning_details",
                "reasoning_content",
                "authorization",
                "api_key",
                "headers",
            }
        }
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, str) and obj.startswith("data:image/"):
        _, _, payload = obj.partition(",")
        return {"image_bytes_sha256": hashlib.sha256(base64.b64decode(payload, validate=True)).hexdigest()}
    return obj


def picture(page: Path | Image.Image) -> dict:
    if isinstance(page, Image.Image):
        buf = io.BytesIO()
        page.convert("RGB").save(buf, "PNG")
        data = buf.getvalue()
        mime = "image/png"
    else:
        data = page.read_bytes()
        mime = {".webp": "image/webp", ".png": "image/png", ".jpeg": "image/jpeg", ".jpg": "image/jpeg"}[
            page.suffix.lower()
        ]
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode()},
    }


def text(s):
    return {"type": "text", "text": s}


def obj(s):
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"\A```(?:json)?\s*|\s*```\Z", "", s, flags=re.I)
    result = json.loads(s)
    if not isinstance(result, dict):
        raise ValueError("expected one object")
    return result


class TransportError(RuntimeError):
    pass


class Client:
    """Bounded retries and circuit breaker. Records raw public assistant output without secret headers."""

    def __init__(self, model, endpoint=BASE, timeout=240):
        if endpoint != BASE and not _LOCAL.fullmatch(endpoint):
            raise ValueError("unapproved endpoint")
        self.model, self.endpoint, self.timeout = model, endpoint, timeout
        self.local = endpoint != BASE
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.streak = 0
        self.sessions = threading.local()
        self.headers = {} if self.local else {"Authorization": "Bearer " + key()}

    def call(
        self, folder: Path, name: str, messages, *, max_tokens=4096, tools=None, force_json=True, extra=None
    ):
        if not hasattr(self.sessions, "http"):
            self.sessions.http = requests.Session()
            self.sessions.http.trust_env = False
        folder.mkdir(parents=True, exist_ok=True)
        body = dict(model=self.model, temperature=0, seed=SEED, messages=messages, max_tokens=max_tokens)
        if not self.local:
            body["provider"] = {"data_collection": "deny"}
            body["reasoning"] = (
                {"effort": "none", "exclude": True} if self.model.startswith("qwen/") else {"exclude": True}
            )
        else:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if tools:
            body.update(tools=tools, tool_choice="auto")
        if force_json:
            body["response_format"] = {"type": "json_object"}
        if extra:
            body.update(extra)
        record = clean(body)
        for arg in ("reasoning", "chat_template_kwargs"):
            if arg in body:
                record[arg] = body[arg]
        write(folder / (name + "-request.json"), dict(sha256=digest(body), request=record))
        for attempt in range(1, 5):
            if self.stop.is_set():
                raise TransportError("service paused")
            start = now()
            t = time.monotonic()
            reply = {}
            status = 0
            error = None
            try:
                r = self.sessions.http.post(
                    self.endpoint + "/chat/completions",
                    headers=self.headers,
                    json=body,
                    allow_redirects=False,
                    timeout=(12, self.timeout),
                )
                status = r.status_code
                response = r.json()
                if status == 200 and "choices" in response:
                    reply = clean(
                        {
                            k: response.get(k)
                            for k in [
                                "id",
                                "provider",
                                "model",
                                "created",
                                "system_fingerprint",
                                "choices",
                                "usage",
                            ]
                        }
                    )
                else:
                    err = response.get("error", {})
                    status = err.get("code", status) if isinstance(err.get("code"), int) else status
                    error = "provider"
                    if status not in (401, 402, 403):
                        msg = str(err.get("message", ""))[:300]
                        if not _FINANCIAL.search(msg) and not re.search(
                            r"sk-|bearer|auth|token=|https?://", msg, re.I
                        ):
                            error = msg
            except (requests.RequestException, ValueError, TypeError, AttributeError) as e:
                error = type(e).__name__
            write(
                folder / (name + f"-response-{attempt}.json"),
                dict(
                    start=start,
                    seconds=round(time.monotonic() - t, 3),
                    status=status,
                    response=reply,
                    error=error,
                ),
            )
            ok = bool(reply.get("choices") and reply["choices"][0].get("message"))
            with self.lock:
                self.streak = 0 if ok else self.streak + 1
                if status in (401, 402, 403) or self.streak >= 32:
                    self.stop.set()
            if ok:
                return reply["choices"][0]
            if status in (400, 401, 402, 403, 404, 413, 422) or attempt == 4:
                break
            self.stop.wait(2**attempt)
        raise TransportError(f"request failed ({status})")
