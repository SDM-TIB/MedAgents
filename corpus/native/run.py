"""Finite batch of isolated CLI research jobs. No automatic fallback or duplicate accepted records."""

import argparse
import fcntl
import json
import os
import signal
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue

from corpus.native.editor import EFFORT, MODEL, edit
from corpus.native.prepare import AREA, check
from infra.record import ROOT, now, run, sha, write
from infra.terra import identity
from infra.vision import TransportError

LOCK = ROOT / "protocols/P1-native.sha256"


def load(p):
    return json.loads(p.read_bytes())


def prior(work, ident):
    index = {}
    sources = []
    for f in sorted(AREA.glob("batch-*")):
        path = f.resolve()
        m = load(path / "manifest.json")
        check(
            not m["abort"]
            and m["models"] == ident
            and m["parameters"]["inventory"] == sha(work / "inventory.json")
            and m["parameters"]["specification"] == sha(LOCK),
            "incompatible batch",
        )
        check(sha(path / "outcomes.jsonl") == m["outputs_sha256"]["outcomes.jsonl"], "outcome identity")
        sources.append(path / "manifest.json")
        for line in (path / "outcomes.jsonl").read_text().splitlines():
            item = json.loads(line)
            if item["state"] != "ok":
                continue
            k = item["image_sha256"]
            check(
                k not in index and sha(path / "pages" / (k + ".json")) == item["sha256"],
                "duplicate or changed",
            )
            index[k] = path
    return sources, index


def available():
    with open("/proc/meminfo") as f:
        return next(int(s.split()[1]) for s in f if s.startswith("MemAvailable:")) // 1024


def execute(workers):
    check(1 <= workers <= 100, "concurrency cap")
    work = (AREA / "sources").resolve()
    for line in LOCK.read_text().splitlines():
        h, f = line.split(maxsplit=1)
        check(sha(ROOT / f) == h, "input changed " + f)
    meta = load(work / "manifest.json")
    for f in ("schema.txt", "inventory.json", "coverage.json"):
        check(sha(work / f) == meta["outputs_sha256"][f] and not meta["abort"], "input inventory")
    ident = {**identity(), "id": MODEL, "effort": EFFORT}
    prior_runs, index = prior(work, ident)
    rows = load(work / "inventory.json")
    keys = {r["image_sha256"] for r in rows}
    check(len(rows) == len(keys) == 2392 and set(index) <= keys, "inventory")
    pending = Queue()
    for r in sorted(rows, key=lambda a: a["image_sha256"]):
        if r["image_sha256"] not in index:
            pending.put(r)
    check(not pending.empty(), "all pages already done")
    stop = threading.Event()
    lock = threading.Lock()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    inputs = [work / f for f in ("manifest.json", "inventory.json", "schema.txt")] + [LOCK, *prior_runs]
    params = {
        "inventory": sha(work / "inventory.json"),
        "specification": sha(LOCK),
        "workers": workers,
        "prior_completed": len(index),
        "pending": pending.qsize(),
        "sort": "image SHA-256",
    }
    counts = Counter()
    active = peak = 0
    with run("astra-native", inputs, params, ident) as folder:
        (AREA / ("batch-" + folder.name)).symlink_to(
            os.path.relpath(folder, AREA), target_is_directory=True
        )

        def worker(n):
            nonlocal active, peak
            if stop.wait((n - 1) * 0.065):
                return
            while not stop.is_set():
                if pending.empty():
                    return
                if available() < 1450:
                    if stop.wait(2):
                        return
                    continue
                try:
                    r = pending.get_nowait()
                except Empty:
                    return
                k = r["image_sha256"]
                start = time.monotonic()
                with lock:
                    active += 1
                    peak = max(peak, active)
                    row = {
                        "worker": n,
                        "page_id": r["page_id"],
                        "started": now(),
                        "image_sha256": k,
                        "word_count": r["word_count"],
                        "concurrent": active,
                    }
                    print(json.dumps(row), file=starts, flush=True)
                try:
                    row.update(edit(r, work, folder, n), state="ok")
                except TransportError as exc:
                    row.update(state="transport", reason=str(exc)[:65])
                    if str(exc) in ("CLI temporary rate limit", "CLI capacity reached", "CLI model access"):
                        stop.set()
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    row.update(state="invalid_output", reason=type(exc).__name__, detail=str(exc)[:120])
                except Exception as exc:  # noqa: BLE001 - stop and seal on unexpected worker errors
                    row.update(state="failure", reason=type(exc).__name__)
                    stop.set()
                with lock:
                    active -= 1
                    row.update(seconds=time.monotonic() - start, finished=now())
                    counts[row["state"]] += 1
                    if counts["transport"] >= 10 or (counts["ok"] == 0 and counts["invalid_output"] >= 5):
                        stop.set()
                    print(json.dumps(row, ensure_ascii=False), file=outcomes, flush=True)
                    if counts.total() % 25 == 0 or row["state"] != "ok" or counts.total() == 1:
                        print(
                            now(),
                            dict(counts),
                            "active",
                            active,
                            "peak",
                            peak,
                            "available_mib",
                            available(),
                            row.get("reason", ""),
                            flush=True,
                        )

        with (
            (folder / "outcomes.jsonl").open("x") as outcomes,
            (folder / "starts.jsonl").open("x") as starts,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            list(pool.map(worker, range(1, workers + 1)))
        summary = {
            "counts": dict(counts),
            "unserved": pending.qsize(),
            "peak_sessions": peak,
            "stop": stop.is_set(),
            "accepted_total": len(index) + counts["ok"],
        }
        write(folder / "summary.json", summary)
        print(summary)
    return 0 if summary["accepted_total"] == len(rows) else 2


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=100)
    args = parser.parse_args()
    with (AREA / "controller.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(execute(args.workers))
