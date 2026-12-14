"""One bounded GPU lease, loopback-only model, synthetic probe and one child command."""

from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import shutil
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import requests

from agent.harness import config
from eval.core import SEED, require
from infra import record, vast
from infra.lfm import probe, server
from infra.lfm import worker as support
from infra.refine.qwen import worker
from infra.refine.qwen.session import LOCATOR
from infra.retrieval_gpu.transport import upload

HERE = Path(__file__).parent


def files():
    return {
        "worker.py": HERE / "worker.py",
        "support.py": Path(support.__file__),
        "checkpoint.json": HERE / "checkpoint.json",
        "requirements.lock": HERE / "requirements.lock",
        "uv": Path(shutil.which("uv")).resolve(),
    }


def wait_for_model(proc, log, url, deadline):
    with requests.Session() as session:
        session.trust_env = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("Qwen failed before readiness")
            info = server._events(log, worker.META)
            if info:
                require(
                    len(info) == 1 and info[0]["snapshot"] == worker.snapshot(), "Wrong worker revision"
                )
                try:
                    r = session.get(url + "/models", timeout=5, allow_redirects=False)
                except requests.RequestException:
                    pass
                else:
                    if r.status_code == 200:
                        [model] = r.json()["data"]
                        require(
                            model["id"] == worker.MODEL and model["max_model_len"] == worker.CONTEXT,
                            "Unexpected model or context",
                        )
                        return {"model": model, "server": info[0], "verified_at": record.now()}
            time.sleep(2)
    raise TimeoutError("Model did not become ready in time")


@contextmanager
def endpoint(folder, ssh, deadline):
    local, remote = server._port(), 20000 + secrets.randbelow(40000)
    private = "/workspace/cc-qwen-" + secrets.token_hex(12)
    restricted = {"PATH": os.defpath, "LANG": "C.UTF-8"}
    url = f"http://127.0.0.1:{local}/v1"
    log = folder / "worker.log"
    archive = io.BytesIO()
    upload(archive, files())
    with log.open("xb") as stream:
        cmd = f"umask 077 && mkdir {private} && cd {private} && tar -xf -"
        subprocess.run(
            server._ssh(ssh) + [cmd],
            input=archive.getvalue(),
            env=restricted,
            check=True,
            stdout=stream,
            stderr=stream,
            timeout=160,
        )
        left = int(deadline - time.monotonic())
        require(left > 60, "Lease deadline near")
        cmd = (
            f"umask 077 && cd {private} && "
            f'exec "$(command -v python3 || printf /opt/conda/bin/python3)" -u worker.py supervise '
            f"{remote} {SEED} 0 {left}"
        )
        proc = subprocess.Popen(
            server._ssh(ssh, forwarding=(local, remote)) + [cmd],
            stdin=subprocess.PIPE,
            env=restricted,
            stdout=stream,
            stderr=stream,
        )
        try:
            info = wait_for_model(proc, log, url, min(time.monotonic() + 1800, deadline))
            record.write(folder / "ready.json", {"url": url, **info})
            print("Ready", worker.MODEL, worker.CONTEXT, flush=True)
            yield url
        finally:
            result = server._stop(proc, log)
            record.write(folder / "stopped.json", result)


def check_tool(url, folder):
    request = probe._request(worker.MODEL)
    request["max_tokens"] = 2048
    record.write(folder / "probe-request.json", request)
    with requests.Session() as session:
        session.trust_env = False
        with session.post(
            url + "/chat/completions", json=request, timeout=(8, 240), stream=True, allow_redirects=False
        ) as response:
            response.raise_for_status()
            with (folder / "probe-reply.jsonl").open("x") as stream:
                call, name, args, _ = probe._stream(response, stream, worker.MODEL)
    require(
        call and name == "record_color" and json.loads(args) == {"color": "red"},
        "Image or tool probe failed",
    )
    record.write(folder / "probe.json", {"model": worker.MODEL, "tool": name, "color": "red"})
    print("Image and function call verified", flush=True)


def execute(folder, command, deadline):
    env = config.base_env()
    env[LOCATOR] = folder.name
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        require(
            proc.wait(timeout=max(1, deadline - time.monotonic() - 60)) == 0,
            "Self-hosted experiment failed",
        )
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def host(command, seconds, skip):
    require(600 <= seconds <= 10800 and command and shutil.which(command[0]), "Invalid finite command")
    params = {
        "deadline_seconds": seconds,
        "context": worker.CONTEXT,
        "excluded_hosts": skip,
        "command": command,
    }
    sources = [
        *files().values(),
        HERE / "session.py",
        HERE / "requirements.in",
        Path(__file__),
        Path(probe.__file__),
        Path(server.__file__),
        Path(vast.__file__),
    ]
    with record.run("refine-qwen", sources, params, {"qwen": worker.snapshot()}) as folder:
        deadline = time.monotonic() + seconds
        with (
            vast.lease(folder, "qwen4", seconds=seconds, disk=165, mem=80000, skip=skip) as ssh,
            endpoint(folder, ssh, deadline) as url,
        ):
            check_tool(url, folder)
            execute(folder, command, deadline)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--skip", type=int, nargs="*", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    require(args.command[:1] == ["--"], "Pass a command after --")
    host(args.command[1:], args.seconds, args.skip)
