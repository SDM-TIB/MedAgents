"""A loopback service scoped to a finite local command and one SSH search process."""

import hashlib
import hmac
import json
import math
import os
import secrets
import select
import shlex
import shutil
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from infra import record, vast
from retrieval import FrozenSearch, translation_for
from retrieval.live import query_language
from retrieval.records import ROOT, encode, require, stamp

from .bundle import live_files, worker_files
from .client import COMMAND, CONNECTION, LIMIT, LOOPBACK
from .run import provenance_files
from .transport import Remote, process, synchronize, terminate


def _exchange(proc, request, timeout):
    payload = (encode(request) + "\n").encode()
    require(len(payload) <= LIMIT, "Request exceeds SSH transport limit")
    deadline = time.monotonic() + timeout
    pending = memoryview(payload)
    while pending:
        _, writable, _ = select.select([], [proc.stdin], [], max(0, deadline - time.monotonic()))
        if not writable:
            raise TimeoutError("Search worker input timed out")
        sent = os.write(proc.stdin.fileno(), pending[:4096])
        require(sent > 0, "Search worker input closed")
        pending = pending[sent:]
    line = bytearray()
    while not line.endswith(b"\n"):
        readable, _, _ = select.select([proc.stdout], [], [], max(0, deadline - time.monotonic()))
        if not readable:
            raise TimeoutError("Search worker output timed out")
        part = os.read(proc.stdout.fileno(), 4096)
        require(part and len(line) + len(part) <= LIMIT, "Invalid worker reply")
        line.extend(part)
    return json.loads(line)


def _validated(hits, pages, k):
    require(isinstance(hits, list) and len(hits) <= k, "Invalid search response")
    seen = set()
    for rank, hit in enumerate(hits, 1):
        require(
            isinstance(hit, dict) and set(hit) == {"rank", "page_id", "score", "image_sha256"},
            "Invalid hit",
        )
        image = hit["image_sha256"]
        require(
            type(hit["rank"]) is int
            and hit["rank"] == rank
            and hit["page_id"] in pages
            and image == pages[hit["page_id"]]
            and image not in seen,
            "Invalid rank or image identity",
        )
        require(type(hit["score"]) in (int, float) and math.isfinite(hit["score"]), "Invalid score")
        seen.add(image)
    return hits


class Service:
    def __init__(self, plan, folder, backend, alive, local_port, root=ROOT):
        self.root = root
        self.plan, self.folder, self.backend, self.alive = plan, folder, backend, alive
        self.local_port = local_port
        self.token = secrets.token_hex(32)
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.failed = threading.Event()
        self.count = 0

    def request(self, request):
        require(
            isinstance(request, dict) and set(request) == {"query", "k", "language", "token"},
            "Unexpected request",
        )
        require(
            isinstance(request["token"], str) and hmac.compare_digest(request["token"], self.token),
            "Unknown session",
        )
        query, k, language = request["query"], request["k"], request["language"]
        require(
            isinstance(query, str)
            and query.strip()
            and type(k) is int
            and 1 <= k <= 10
            and language in ("en", "de", None),
            "Invalid query",
        )
        with self.lock:
            require(not self.failed.is_set() and not self.stopped.is_set(), "Service is stopping")
            payload = {"query": query, "k": k, "language": language}
            started = time.monotonic()
            self.count += 1
            event = {
                "ordinal": self.count,
                "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                "k": k,
            }
            try:
                if query_language(query, language) == "de" and any(
                    c.startswith("bm25_en_") for c in self.plan.frozen["channels"]
                ):
                    payload["translation"] = translation_for(
                        query, language, root=self.root, local_port=self.local_port
                    )
                result = _validated(self.backend(payload, 110), self.plan.pages, k)
                event["results"] = result
                return result
            except (ValueError, TypeError, KeyError, RuntimeError, OSError, ArithmeticError) as exc:
                # A timed-out SSH stream must never answer a subsequent question.
                self.failed.set()
                event["abort"] = type(exc).__name__
                raise
            finally:
                event["elapsed_s"] = time.monotonic() - started
                if not self.stopped.is_set():
                    with (self.folder / "searches.jsonl").open("a", encoding="utf-8") as log:
                        log.write(encode(event) + "\n")


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(4)
        try:
            line = self.rfile.readline(LIMIT + 1)
            require(len(line) <= LIMIT and line.endswith(b"\n"), "Invalid request frame")
            response = self.server.service.request(json.loads(line))
        except (ValueError, TypeError, KeyError, RuntimeError, OSError, ArithmeticError):
            response = {"error": "search_failed"}
        try:
            self.wfile.write((encode(response) + "\n").encode())
        except OSError:
            pass


@contextmanager
def endpoint(service, root):
    with tempfile.TemporaryDirectory(dir=root / "build", prefix="retrieval-socket-") as tmp:
        path = Path(tmp) / "endpoint.json"
        with socketserver.ThreadingTCPServer((LOOPBACK, 0), _Handler) as server:
            server.daemon_threads = True
            server.service = service
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
                file.write(encode({"port": server.server_address[1], "token": service.token}))
            thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
            thread.start()
            try:
                yield path
            finally:
                service.stopped.set()
                server.shutdown()
                thread.join(timeout=2)


@contextmanager
def _signals():
    def stop(signum, _):
        raise InterruptedError(f"Interrupted by signal {signum}")

    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def _harness(command, path, service, deadline):
    client = shlex.join(
        [
            sys.executable,
            "-m",
            "infra.retrieval_gpu",
            "search",
            "--connection",
            str(path),
            "--query={query}",
            "--k={k}",
        ]
    )
    env = {**os.environ, COMMAND: client, CONNECTION: str(path)}
    args = [
        arg.replace("{retrieval_cmd}", client)
        if arg in ("{retrieval_cmd}", "--retrieval-cmd={retrieval_cmd}")
        else arg
        for arg in command
    ]
    stages = {"agent.stages.s1_text_rag", "agent.stages.s2_mm_rag", "agent.stages.s3_agent"}
    if stages.intersection(args) and not any(
        s == "--retrieval-cmd" or s.startswith("--retrieval-cmd=") for s in args
    ):
        args.extend(["--retrieval-cmd", client])
    child = subprocess.Popen(args, env=env, start_new_session=True)
    try:
        while child.poll() is None:
            if service.failed.is_set() or not service.alive():
                raise RuntimeError("Private worker unavailable")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Harness deadline reached")
            try:
                child.wait(timeout=min(0.5, remaining))
            except subprocess.TimeoutExpired:
                continue
        if service.failed.is_set():
            raise RuntimeError("Private search failed")
        if child.returncode:
            raise RuntimeError(f"Harness exited with status {child.returncode}")
    finally:
        terminate(child)


def live(command, *, seconds=10800, disk=140, mem=None, skip=(), local_port=None, root=ROOT):
    require(
        command and command[0] and 60 <= seconds <= 21600, "Specify a finite harness command and lifetime"
    )
    require(shutil.which(command[0]), "Harness executable unavailable")
    require(disk > 0 and (mem is None or mem > 0), "Invalid resource limits")
    require(local_port is None or 1 <= local_port <= 65535, "Invalid local translation port")
    plan = live_files(root)
    models = {name: plan.frozen["parameters"]["models"][name] for name in sorted(plan.models)}
    files = dict(plan.files)
    if models:
        files.update(worker_files(root))
    mem = mem if mem is not None else (75000 if len(models) > 1 else 45000)
    params = {
        "seconds": seconds,
        "disk_gb": disk,
        "memory_mb": mem,
        "skipped_hosts": list(skip),
        "command_sha256": stamp(command),
        "channels": plan.frozen["channels"],
        "local_port": local_port,
    }
    with record.run("retrieval-live", [*provenance_files(), *files.values()], params, models) as folder:
        deadline = time.monotonic() + seconds
        with _signals(), ExitStack() as stack:
            if models:
                ssh = stack.enter_context(
                    vast.lease(folder, "retrieval-live", seconds=seconds, disk=disk, mem=mem, skip=skip)
                )
                remote = Remote(ssh, folder)
                remote.bootstrap(files)
                proc = stack.enter_context(
                    process(remote.args("live"), folder / "worker.log", stdin=subprocess.PIPE)
                )
                synchronize(proc.stdout)

                def backend(payload, timeout):
                    return _exchange(proc, payload, timeout)

                def alive():
                    return proc.poll() is None
            else:
                engine = stack.enter_context(FrozenSearch(root=root, worker=True))

                def backend(payload, timeout):
                    return engine(**payload)

                def alive():
                    return True

            service = Service(plan, folder, backend, alive, local_port, root)
            if models:
                # Fixed, non-study warmup loads both selected encoders before the harness clock starts.
                before = time.monotonic()
                _validated(
                    backend({"query": "retrieval initialization", "k": 1, "language": "en"}, 900),
                    plan.pages,
                    1,
                )
                record.write(folder / "warmup.json", {"seconds": time.monotonic() - before})
            with endpoint(service, root) as path:
                _harness(command, path, service, deadline)
        record.write(folder / "work.json", {"requests": service.count, "models": sorted(models)})
        return folder
