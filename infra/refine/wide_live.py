"""P6 follow-up search: the frozen late-image ranking with up to 100 pages per query.

A finite local command gets the same private loopback endpoint, client and environment
variables as ``infra.retrieval_gpu live``. The P2 service, its ten-page limit and the frozen
sources stay untouched. This module only starts ``wide_worker`` in the sealed worker
environment and admits ``k`` from 1 to 100. Any other frozen channel selection is refused.

    python -m infra.refine.wide_live --seconds 3600 -- <command ...>
"""

import argparse
import hashlib
import hmac
import itertools
import shlex
import shutil
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

from infra import record, vast
from infra.retrieval_gpu.bundle import live_files, worker_files
from infra.retrieval_gpu.live import Service, _exchange, _harness, _signals, _validated, endpoint
from infra.retrieval_gpu.run import provenance_files
from infra.retrieval_gpu.transport import Remote, process, regular, synchronize
from retrieval.records import ROOT, digest, encode, require, stamp

from .wide_worker import CHANNEL, FREEZE, LIMIT

WORKER = Path(__file__).with_name("wide_worker.py")
REMOTE_WORKER = "infra/refine/wide_worker.py"
REPLY_SECONDS = 110
WARMUP_SECONDS = 900


def wide_plan(root=ROOT):
    """The verified frozen plan, or an error if it is not late-image retrieval alone."""
    plan = live_files(root)
    frozen = plan.frozen
    require(
        frozen["channels"] == [CHANNEL] and frozen["selected"] == CHANNEL and plan.models == {"late"},
        "Wide search is defined only for the frozen late-image channel",
    )
    return plan


def checked_hits(reply, freeze_sha256, pages, k):
    """Accept only hits computed under this freeze, with known page and image identities."""
    require(
        isinstance(reply, dict)
        and set(reply) == {"channel", "freeze_sha256", "hits"}
        and reply["channel"] == CHANNEL
        and reply["freeze_sha256"] == freeze_sha256,
        "Worker reply does not match the frozen search",
    )
    hits = _validated(reply["hits"], pages, k)
    require(
        all(first["score"] >= second["score"] for first, second in itertools.pairwise(hits)),
        "Unsorted scores",
    )
    return hits


class WideService(Service):
    """The P2 loopback service with a wider page budget and no translation path."""

    def __init__(self, plan, folder, backend, alive, root=ROOT):
        super().__init__(plan, folder, backend, alive, None, root)
        self.freeze_sha256 = digest(root / FREEZE)

    def search(self, query, k, timeout=REPLY_SECONDS):
        reply = self.backend({"query": query, "k": k}, timeout)
        return checked_hits(reply, self.freeze_sha256, self.plan.pages, k)

    def request(self, request):
        require(
            isinstance(request, dict) and set(request) == {"query", "k", "language", "token"},
            "Unexpected request",
        )
        require(
            isinstance(request["token"], str) and hmac.compare_digest(request["token"], self.token),
            "Unknown session",
        )
        query, k = request["query"], request["k"]
        # The late-image channel never translates. The language field only keeps the client contract.
        require(
            isinstance(query, str)
            and query.strip()
            and type(k) is int
            and 1 <= k <= LIMIT
            and request["language"] in ("en", "de", None),
            "Invalid query",
        )
        with self.lock:
            require(not self.failed.is_set() and not self.stopped.is_set(), "Service is stopping")
            started = time.monotonic()
            self.count += 1
            event = {
                "ordinal": self.count,
                "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                "k": k,
            }
            try:
                event["results"] = self.search(query, k)
                return event["results"]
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


def worker_environment():
    script = (ROOT / "infra/retrieval_gpu/worker.sh").read_text()
    preamble, separator, _ = script.partition('mode="$1"')
    require(separator and preamble.startswith("#!/bin/bash"), "Unexpected worker preamble")
    return preamble


def worker_args(remote):
    """Start the wide entry point under the environment lines of the sealed worker script."""
    script = worker_environment() + "\nexec python3 -m infra.refine.wide_worker"
    call = shlex.join(["env", "-i", "PATH=/usr/bin:/bin", "/bin/bash", "-c", script])
    return remote.ssh + ["cd " + remote.workspace + " && printf '\\nCC_STREAM_READY\\n' && exec " + call]


def live(command, *, seconds=3600, disk=140, mem=45000, skip=(), root=ROOT):
    require(
        command and command[0] and 60 <= seconds <= 21600, "Specify a finite harness command and lifetime"
    )
    require(shutil.which(command[0]), "Harness executable unavailable")
    require(disk > 0 and mem > 0, "Invalid resource limits")
    plan = wide_plan(root)
    regular(WORKER, WORKER.parent)
    models = {"late": plan.frozen["parameters"]["models"]["late"]}
    files = {**plan.files, **worker_files(root), REMOTE_WORKER: WORKER}
    params = {
        "seconds": seconds,
        "disk_gb": disk,
        "memory_mb": mem,
        "skipped_hosts": list(skip),
        "command_sha256": stamp(command),
        "channels": plan.frozen["channels"],
        "page_limit": LIMIT,
        "reply_seconds": REPLY_SECONDS,
    }
    inputs = [*provenance_files(), Path(__file__).resolve(), *files.values()]
    with record.run("retrieval-wide-live", inputs, params, models) as folder:
        deadline = time.monotonic() + seconds
        with _signals(), ExitStack() as stack:
            ssh = stack.enter_context(
                vast.lease(folder, "retrieval-wide-live", seconds=seconds, disk=disk, mem=mem, skip=skip)
            )
            remote = Remote(ssh, folder)
            remote.bootstrap(files)
            proc = stack.enter_context(
                process(worker_args(remote), folder / "worker.log", stdin=subprocess.PIPE)
            )
            synchronize(proc.stdout)
            service = WideService(
                plan,
                folder,
                lambda payload, timeout: _exchange(proc, payload, timeout),
                lambda: proc.poll() is None,
                root,
            )
            # Fixed, non-study warmup loads the encoder before the harness starts searching.
            before = time.monotonic()
            service.search("retrieval initialization", 1, WARMUP_SECONDS)
            record.write(folder / "warmup.json", {"seconds": time.monotonic() - before})
            with endpoint(service, root) as path:
                _harness(command, path, service, deadline)
        record.write(
            folder / "work.json",
            {"requests": service.count, "models": sorted(models), "channel": CHANNEL, "page_limit": LIMIT},
        )
        return folder


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m infra.refine.wide_live", description=__doc__)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--disk", type=int, default=140)
    parser.add_argument("--mem", type=int, default=45000)
    parser.add_argument("--skip", type=int, nargs="*", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = vars(parser.parse_args(argv))
    if args["command"][:1] == ["--"]:
        args["command"] = args["command"][1:]
    if not args["command"]:
        parser.error("wide_live requires -- followed by a finite command")
    live(**args)


if __name__ == "__main__":
    main()
