"""Strict, explicit SSH uploads and framed downloads. No archive extraction on the host."""

import hashlib
import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import tarfile
import threading
from contextlib import contextmanager
from pathlib import Path

from retrieval.records import require

HERE = Path(__file__).resolve().parent
LIMIT = 48 * 1024**3
HEADER_LIMIT = 4096


def regular(path: Path, parent: Path):
    require(
        not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(parent.resolve()),
        "Unsafe source file",
    )


def safe_name(name):
    require(
        isinstance(name, str)
        and re.fullmatch(r"[a-zA-Z0-9_.\-/]+", name)
        and not name.startswith("/")
        and all(x and not x.startswith(".") for x in name.split("/")),
        "Invalid relative transfer path",
    )


def upload(stream, sources: dict[str, Path]):
    """Never recurse, preserve links, or copy local tar metadata."""
    with tarfile.open(fileobj=stream, mode="w|") as archive:
        for name, path in sorted(sources.items()):
            safe_name(name)
            require(path.is_file() and not path.is_symlink(), "Non-regular upload")
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            info.mode = 0o700 if name == "uv" else 0o600
            with path.open("rb") as data:
                archive.addfile(info, data)


def receive(source, destination: Path, expected: dict[str, int], on_file):
    """Admit only exact expected regular names. A fresh private directory contains all writes."""
    remaining = dict(expected)
    target = destination.resolve(strict=True)
    require(not destination.is_symlink(), "Invalid download directory")
    while True:
        line = source.readline(HEADER_LIMIT + 1)
        require(0 < len(line) <= HEADER_LIMIT and line.endswith(b"\n"), "Missing or invalid frame header")
        header = json.loads(line)
        if header == {"finished": True}:
            require(not remaining, "Incomplete output set")
            return
        require(
            isinstance(header, dict) and set(header) == {"name", "size", "sha256"},
            "Unexpected output header",
        )
        name, size, checksum = header["name"], header["size"], header["sha256"]
        safe_name(name)
        require(name in remaining, "Unrequested or duplicate output")
        require(type(size) is int and 0 < size <= min(LIMIT, remaining.pop(name)), "Invalid output size")
        require(
            isinstance(checksum, str) and re.fullmatch(r"[0-9a-f]{64}", checksum), "Invalid output digest"
        )
        path = target / name
        require(path.resolve() == path, "Indirect download path")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        measured = hashlib.sha256()
        with path.open("xb") as out:
            try:
                count = size
                while count:
                    chunk = source.read(min(1024**2, count))
                    require(chunk, "Truncated file transfer")
                    out.write(chunk)
                    measured.update(chunk)
                    count -= len(chunk)
                require(measured.hexdigest() == checksum, "Transfer digest mismatch")
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        on_file(name, checksum, size)


def terminate(proc):
    """Terminate only a process group started by this controller."""
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)


def _events(stream, path):
    """Limit remote diagnostics to known package, stage and exception identifiers."""
    with path.open("x", encoding="utf-8") as log:
        while buf := stream.readline(8192):
            line = buf.decode("utf-8", "replace").strip()
            if re.fullmatch(
                r"(?:CC_STAGE [a-z]+|[a-zA-Z0-9._-]+==[a-zA-Z0-9.+_-]+|uv [0-9.]+(?: \([0-9a-f -]+\))?)",
                line,
            ):
                print(line.split(" (")[0], file=log, flush=True)
            elif re.fullmatch(r"NVIDIA [A-Za-z0-9 ._-]+, [0-9.]+, [0-9]+ MiB", line):
                print(line, file=log, flush=True)
            elif match := re.match(r"^([a-zA-Z_.]+(?:Error|Exception|Failure)):", line):
                print(match[1], file=log, flush=True)


@contextmanager
def process(args, log, *, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE):
    # No host tokens, agent forwarding settings, or provider environment.
    proc = subprocess.Popen(
        args,
        stdin=stdin,
        stdout=stdout,
        stderr=subprocess.PIPE,
        start_new_session=True,
        env={"PATH": os.environ["PATH"], "LANG": "C.UTF-8"},
    )
    drain = threading.Thread(target=_events, args=(proc.stderr, log), daemon=True)
    try:
        drain.start()
        yield proc
    finally:
        terminate(proc)
        if drain.ident is not None:
            drain.join(timeout=3)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream:
                stream.close()


class Remote:
    def __init__(self, ssh, run):
        self.ssh, self.run = list(ssh), run
        self.workspace = "/workspace/cc-retrieval-" + secrets.token_hex(8)

    def args(self, mode, *job):
        # The persistent SSH connection uses stdio only. No public socket is exposed.
        call = shlex.join(
            ["env", "-i", "PATH=/usr/bin:/bin", "/bin/bash", "infra/retrieval_gpu/worker.sh", mode, *job]
        )
        return self.ssh + ["cd " + self.workspace + " && printf '\\nCC_STREAM_READY\\n' && exec " + call]

    def bootstrap(self, files):
        command = f"umask 077 && mkdir -m 700 {self.workspace} && cd {self.workspace} && tar -xf -"
        with process(
            self.ssh + [command], self.run / "upload.log", stdin=subprocess.PIPE, stdout=subprocess.DEVNULL
        ) as proc:
            upload(proc.stdin, files)
            proc.stdin.close()
            require(proc.wait() == 0, "SSH upload failed")
        with process(self.args("setup"), self.run / "setup.log", stdout=subprocess.DEVNULL) as proc:
            require(proc.wait() == 0, "CUDA environment setup failed")


def synchronize(source):
    for _ in range(64):
        line = source.readline(HEADER_LIMIT + 1)
        require(0 < len(line) <= HEADER_LIMIT, "Worker failed before protocol handshake")
        if line == b"CC_STREAM_READY\n":
            return
    raise RuntimeError("No worker protocol handshake")
