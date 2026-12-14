"""Authenticated, loopback-only P5 endpoint. The token exists only during a live lease."""

import io
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

import requests

from infra import record, vast
from infra.lfm import server as shared

from . import diagnostics, worker
from .diagnostics import capture as _capture

HERE = Path(__file__).parent
PAYLOAD = {
    "worker.py": HERE / "worker.py",
    "checkpoint.json": worker.LOCK,
    "base_worker.py": shared.HERE / "worker.py",
    "requirements.lock": shared.HERE / "requirements.lock",
}


class Server:
    """Pass env only to the trusted evaluation process. The API key is never a CLI parameter."""

    __slots__ = ("_token", "port", "run_dir", "seed")
    model_id = worker.SERVED

    def __init__(self, port, run_dir, seed):
        self.port = port
        self.run_dir = run_dir
        self.seed = seed
        self._token = secrets.token_hex(32)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def env(self):
        if not self._token:
            raise RuntimeError("The judge endpoint has closed")
        return {"CARDIOCITE_JUDGE_PORT": str(self.port), "CARDIOCITE_JUDGE_API_KEY": self._token}

    def _headers(self):
        return {"Authorization": "Bearer " + self.env["CARDIOCITE_JUDGE_API_KEY"]}

    def probe(self, *, timeout=180):
        from .probe import probe

        return probe(self, timeout=timeout)


def _archive(uv):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, path in {**PAYLOAD, "uv": uv}.items():
            if not path.is_file():
                raise FileNotFoundError(name)
            with path.open("rb") as stream:
                info = tarfile.TarInfo(name)
                info.size = path.stat().st_size
                info.mode = 0o700 if name == "uv" else 0o600
                archive.addfile(info, stream)
    return buf.getvalue()


def _wait(proc, server, deadline, remote):
    log = server.run_dir / "worker.events"
    with requests.Session() as session:
        session.trust_env = False
        while time.monotonic() < deadline:
            diagnostics_seen = shared._events(log, worker.DIAGNOSTIC)
            if any(d.get("category") == "invalid_worker_metadata" for d in diagnostics_seen):
                raise RuntimeError("Unexpected worker metadata")

            if proc.poll() is not None:
                raise RuntimeError(f"Judge exited before readiness. See {log}")
            events = shared._events(log, worker.META)
            if events:
                if (
                    len(events) != 1
                    or events[0]["snapshot"] != worker.checkpoint()
                    or events[0]["command"] != worker.options(remote, server.seed)
                ):
                    raise RuntimeError("Worker identity or launch options did not match")
                try:
                    url = server.url + "/models"
                    anonymous = session.get(url, timeout=3, allow_redirects=False)
                    if anonymous.status_code != 401:
                        raise RuntimeError("Judge failed the unauthenticated rejection check")
                    result = session.get(url, headers=server._headers(), timeout=3, allow_redirects=False)
                except requests.RequestException:
                    pass
                else:
                    if result.status_code != 200:
                        raise RuntimeError("Judge authentication failed")
                    cards = result.json()["data"]
                    if (
                        len(cards) != 1
                        or cards[0].get("id") != worker.SERVED
                        or cards[0].get("max_model_len") != worker.CONTEXT
                    ):
                        raise RuntimeError("Judge identity or context length mismatch")
                    return {
                        **events[0],
                        "verified_at": record.now(),
                        "anonymous_status": 401,
                        "authorized_status": 200,
                        "served_model": worker.SERVED,
                        "max_model_len": worker.CONTEXT,
                    }
            time.sleep(1)
    raise TimeoutError(f"Judge startup deadline reached. See {log}")


def _stop(proc, reader, folder):
    proc.stdin.close()
    try:
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    reader.join(timeout=10)
    events = shared._events(folder / "worker.events", worker.DIAGNOSTIC)
    record.write(folder / "diagnostics.json", diagnostics.summary(events))
    stopped = shared._events(folder / "worker.events", worker.STOPPED)
    if reader.is_alive() or len(stopped) != 1:
        raise RuntimeError("Remote judge shutdown was not acknowledged")
    record.write(folder / "stopped.json", stopped[0])
    if proc.returncode or stopped[0].get("reason") != "stop":
        raise RuntimeError("Remote judge did not stop normally")


@contextmanager
def _tunnel(folder, ssh, uv, deadline, startup_seconds, seed):
    remote = 20000 + secrets.randbelow(40000)
    local = shared._port()
    root = "/workspace/cc-gemma-" + secrets.token_hex(12)
    restricted = {"PATH": os.defpath, "LANG": "C.UTF-8"}
    upload = f"umask 077; mkdir -p /workspace && mkdir {root} && cd {root} && tar -xf -"
    subprocess.run(
        shared._ssh(ssh) + [upload],
        input=_archive(uv),
        env=restricted,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=max(1, min(180, deadline - time.monotonic())),
    )
    left = int(deadline - time.monotonic())
    if left <= 0:
        raise TimeoutError("Judge session deadline reached")
    command = (
        f"umask 077; cd {root} || exit 1; "
        "python=$(command -v python3 || printf /opt/conda/bin/python3); "
        f'exec "$python" -u worker.py supervise {remote} {seed} {left}'
    )
    log = folder / "worker.events"
    log.touch(mode=0o600, exist_ok=False)
    endpoint = Server(local, folder, seed)
    proc = subprocess.Popen(
        shared._ssh(ssh, forwarding=(local, remote)) + [command],
        env=restricted,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    ready_signal = Event()
    reader = Thread(
        target=_capture,
        args=(proc.stdout, log, endpoint._token.encode(), remote, seed, ready_signal),
        daemon=True,
    )
    reader.start()
    try:
        proc.stdin.write(endpoint._token.encode() + b"\n")
        proc.stdin.flush()
        ready = _wait(proc, endpoint, min(deadline, time.monotonic() + startup_seconds), remote)
        ready_signal.set()
        proc.stdin.write(b"R")
        proc.stdin.flush()
        record.write(folder / "ready.json", ready)
        yield endpoint
        if proc.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError("Judge session ended prematurely")
    finally:
        endpoint._token = None
        primary = sys.exception()
        try:
            _stop(proc, reader, folder)
        except Exception as teardown:
            if primary is None:
                raise
            primary.add_note(f"Judge shutdown reported {type(teardown).__name__}. See {log}")


@contextmanager
def serve(folder, *, seconds=10800, startup_seconds=1800, seed=20261213, skip=()):
    """Lease a dedicated GPU, check both authentication paths and yield one P5 endpoint."""
    if (
        any(type(x) is not int for x in (seconds, startup_seconds, seed))
        or not 60 <= seconds <= 21600
        or not 1 <= startup_seconds <= 21600
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Invalid judge deadline or seed")
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("The Linux uv executable is required")
    uv = Path(uv).resolve()
    folder = Path(folder) / "gemma"
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    started = time.monotonic()
    files = [
        *PAYLOAD.values(),
        HERE / "__init__.py",
        HERE / "server.py",
        HERE / "diagnostics.py",
        HERE / "probe.py",
        Path(shared.__file__),
        Path(record.__file__),
        Path(vast.__file__),
    ]
    details = {
        "version": "cc-gemma4-3",
        "minimum_offer_mib": worker.OFFER_MIB,
        "started": record.now(),
        "commit": record.git("rev-parse", "HEAD"),
        "inputs_sha256": record.hashes(files),
        "snapshot": worker.checkpoint(),
        "seed": seed,
        "uv": {
            "version": subprocess.check_output([uv, "--version"], text=True).strip(),
            "sha256": record.sha(uv),
        },
        "limit_seconds": seconds,
        "startup_seconds": startup_seconds,
        "abort": None,
    }
    record.write(folder / "start.json", details)
    try:
        with (
            vast.lease(folder, "gemma4", seconds=seconds, disk=125, mem=worker.OFFER_MIB, skip=skip) as ssh,
            _tunnel(folder, ssh, uv, started + seconds, startup_seconds, seed) as server,
        ):
            yield server
    except BaseException as exc:
        details["abort"] = type(exc).__name__
        raise
    finally:
        details.update(
            finished=record.now(),
            seconds=time.monotonic() - started,
            outputs_sha256={
                str(file.relative_to(folder)): record.sha(file)
                for file in sorted(folder.rglob("*"))
                if file.is_file() and not file.is_symlink()
            },
        )
        record.write(folder / "manifest.json", details)
