"""Start one finite remote LFM3-VL endpoint and expose it only on local loopback."""

import io
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import requests

from infra import record, vast

from . import worker

HERE = Path(__file__).parent
PAYLOAD = ("worker.py", "requirements.lock", "checkpoint.json")


@dataclass(frozen=True)
class Server:
    url: str
    run_dir: Path
    model_id: str = worker.MODEL

    @property
    def env(self):
        return {"CARDIOCITE_LFM3_BASE_URL": self.url, "CARDIOCITE_LFM3_MODEL_ID": self.model_id}

    def probe(self, *, timeout=120):
        """Run an explicit synthetic CUDA check. Never called by serve()."""
        from .probe import probe

        return probe(self, timeout=timeout)


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _ssh(ssh, *, forwarding=None):
    """Preserve the host key learnt in vast.connect; allow only one explicit local forward."""
    args = list(ssh)
    if not args or args[0] != "ssh" or not args[-1].startswith("root@"):
        raise ValueError("Expected the SSH command returned by infra.vast.connect")
    args = ["StrictHostKeyChecking=yes" if s == "StrictHostKeyChecking=accept-new" else s for s in args]
    if forwarding:
        local, remote = forwarding
        args = ["ClearAllForwardings=no" if s == "ClearAllForwardings=yes" else s for s in args]
        args[-1:-1] = [
            "-o",
            "ExitOnForwardFailure=yes",
            "-L",
            f"127.0.0.1:{local}:127.0.0.1:{remote}",
        ]
    return args


def _payload(uv):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, file in [(name, HERE / name) for name in PAYLOAD] + [("uv", uv)]:
            if not file.is_file():
                raise FileNotFoundError(name)
            with file.open("rb") as stream:
                info = tarfile.TarInfo(name)
                info.size = file.stat().st_size
                info.mode = 0o700 if name == "uv" else 0o600
                archive.addfile(info, stream)
    return buf.getvalue()


def _events(log, prefix):
    with log.open("rt", encoding="utf-8", errors="replace") as stream:
        return [
            json.loads(line[len(prefix) :])
            for line in stream
            if line.startswith(prefix) and line.endswith("\n")
        ]


def _wait(proc, server, deadline):
    log = server.run_dir / "worker.log"
    with requests.Session() as session:
        session.trust_env = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"LFM worker exited before readiness. See {log}")
            metadata = _events(log, worker.META)
            if metadata:
                if len(metadata) != 1 or metadata[0]["snapshot"] != worker.checkpoint():
                    raise RuntimeError("The remote LFM snapshot did not match the local lock")
                try:
                    r = session.get(server.url + "/models", timeout=3, allow_redirects=False)
                except requests.RequestException:
                    pass
                else:
                    if r.status_code == 200:
                        cards = r.json()["data"]
                        if (
                            len(cards) != 1
                            or cards[0]["id"] != server.model_id
                            or cards[0].get("max_model_len") != worker.CONTEXT
                        ):
                            raise RuntimeError("Wrong served model or context")
                        return {"ready": record.now(), "models": cards, **metadata[0]}
            time.sleep(1)
    raise TimeoutError(f"LFM startup deadline reached. See {log}")


def _stop(proc, log):
    """Closing SSH stdin stops the supervisor, which kills its private process group."""
    if proc.stdin:
        proc.stdin.close()
    try:
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    events = _events(log, worker.STOPPED)
    if not events:
        raise RuntimeError(f"Worker teardown unconfirmed. See {log}")
    return events[-1]


@contextmanager
def _tunnel(folder, ssh, uv, deadline, startup_seconds, shared, seed):
    local = _port()
    remote = 20000 + secrets.randbelow(40000)
    root = "/workspace/cc-lfm-" + secrets.token_hex(12)
    restricted = {"PATH": os.defpath, "LANG": "C.UTF-8"}
    server = Server(f"http://127.0.0.1:{local}/v1", folder)
    log = folder / "worker.log"
    upload = f"umask 077; mkdir -p /workspace && mkdir {root} && cd {root} && tar -xf -"
    data = _payload(uv)
    with log.open("xb") as stream:
        subprocess.run(
            _ssh(ssh) + [upload],
            input=data,
            check=True,
            stdout=stream,
            stderr=stream,
            env=restricted,
            timeout=max(1, min(180, deadline - time.monotonic())),
        )
        del data
        left = int(deadline - time.monotonic())
        if left <= 0:
            raise TimeoutError("No LFM session time left after upload")
        command = (
            f"umask 077; cd {root} || exit 1; "
            "python=$(command -v python3 || printf /opt/conda/bin/python3); "
            f'exec "$python" -u worker.py supervise {remote} {seed} {int(shared)} {left}'
        )
        proc = subprocess.Popen(
            _ssh(ssh, forwarding=(local, remote)) + [command],
            env=restricted,
            stdin=subprocess.PIPE,
            stdout=stream,
            stderr=stream,
        )
        try:
            ready = _wait(proc, server, min(deadline, time.monotonic() + startup_seconds))
            record.write(folder / "ready.json", ready)
            yield server
            if proc.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("LFM session ended prematurely")
        finally:
            primary = sys.exception()
            try:
                stop = _stop(proc, log)
                record.write(folder / "stopped.json", stop)
                if proc.returncode or stop["reason"] != "stop":
                    raise RuntimeError(f"LFM exited with {stop['reason']}. See {log}")
            except Exception as teardown:
                if primary is None:
                    raise
                primary.add_note(f"Worker teardown reported {teardown}. See {log}")


@contextmanager
def serve(folder, *, ssh=None, seconds=10800, startup_seconds=1200, seed=20261213, skip=()):
    """Yield a private Pi endpoint. A caller-supplied SSH lease stays caller-owned.

    Use a fresh outer run directory. This context creates its own immutable
    subdirectory and never changes the Python process's environment.
    """
    if any(type(n) is not int for n in (seconds, startup_seconds, seed)):
        raise ValueError("Deadline and seed must be integers")
    if not 60 <= seconds <= 21600 or not 1 <= startup_seconds <= 21600 or not 0 <= seed < 2**32:
        raise ValueError("Invalid LFM deployment options")
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Missing Linux uv executable")
    uv = Path(uv).resolve()
    shared = ssh is not None
    if shared:
        _ssh(ssh)
    folder = Path(folder) / "lfm"
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    started = time.monotonic()
    files = [HERE / name for name in (*PAYLOAD, "__init__.py", "server.py", "probe.py", "requirements.in")]
    files += [Path(record.__file__), Path(vast.__file__)]
    meta = {
        "version": "cc-lfm-1",
        "started": record.now(),
        "commit": record.git("rev-parse", "HEAD"),
        "inputs_sha256": record.hashes(files),
        "snapshot": worker.checkpoint(),
        "uv": {
            "version": subprocess.check_output([uv, "--version"], text=True).strip(),
            "sha256": record.sha(uv),
        },
        "seed": seed,
        "shared": shared,
        "limit_seconds": seconds,
        "startup_seconds": startup_seconds,
        "abort": None,
    }
    record.write(folder / "start.json", meta)
    try:
        lease = (
            nullcontext(ssh)
            if shared
            else vast.lease(folder, "lfm3", seconds=seconds, disk=60, mem=22500, skip=skip)
        )
        with (
            lease as connection,
            _tunnel(folder, connection, uv, started + seconds, startup_seconds, shared, seed) as server,
        ):
            yield server
    except BaseException as exc:
        meta["abort"] = type(exc).__name__
        raise
    finally:
        meta.update(
            finished=record.now(),
            seconds=time.monotonic() - started,
            outputs_sha256={
                str(file.relative_to(folder)): record.sha(file)
                for file in sorted(folder.rglob("*"))
                if file.is_file() and not file.is_symlink()
            },
        )
        record.write(folder / "manifest.json", meta)
