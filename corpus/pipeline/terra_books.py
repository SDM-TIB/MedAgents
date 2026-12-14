"""Assign an entire document to each local Terra worker until its last page."""

import argparse
import csv
import json
import signal
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from corpus.pipeline.vlm_merge import edit, inventory, HERE, OUTPUT, OCR, CHANNELS
from infra.record import ROOT, run, write, now
from infra.terra import Terra, identity
from infra.vision import TransportError


def assign(rows, pending, count):
    docs = defaultdict(list)
    todo = set(pending)
    for row in sorted(rows, key=lambda x: (x["doc_id"], int(x["page_num"]))):
        key = row["image_sha256"]
        if key in todo:
            docs[row["doc_id"]].append(key)
            todo.remove(key)
    if todo:
        raise ValueError("unplaced image")
    books = [{} for _ in range(count)]
    loads = [0] * count
    for doc, pages in sorted(docs.items(), key=lambda p: (-len(p[1]), p[0])):
        w = min(range(count), key=lambda i: loads[i])
        books[w][doc] = pages
        loads[w] += len(pages)
    return books


def ready(key):
    return all((OCR / x / (key + ".json")).is_file() for x in CHANNELS.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=20, choices=range(1, 21))
    parser.add_argument("--wait-ocr", type=int, default=1800)
    parser.add_argument(
        "--proof",
        action="store_true",
        help="Reopen every draft with a fresh Terra session and four PDF tiles",
    )
    parser.add_argument("--image", action="append", help="Restricted technical pilot, by image hash")
    args = parser.parse_args()
    registry = identity()
    files = inventory()
    target = OUTPUT / "verified" if args.proof else OUTPUT
    tasks = [k for k in (args.image or files) if not (target / (k + ".json")).exists()]
    if args.proof:
        from corpus.pipeline.proof import Proof

        if any(not (OUTPUT / (key + ".json")).is_file() for key in tasks):
            parser.error("Complete the draft stage before proofing")
    pages = ROOT / "corpus/pages.tsv"
    with pages.open() as handle:
        books = assign(csv.DictReader(handle, delimiter="\t"), tasks, args.workers)
    stop, lock, stats = threading.Event(), threading.Lock(), Counter()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    inputs = [
        __file__,
        pages,
        *[HERE / x for x in ("ocr3.py", "editor.txt", "blocks.py", "otsl.py", "vlm_merge.py")],
        *[
            ROOT / x
            for x in (
                "agent/harness/sandbox.py",
                "agent/harness/config.py",
                "agent/harness/adapters/codex.py",
                "agent/harness/adapters/base.py",
                "protocols/P1-merge.md",
                "infra/vision.py",
                "infra/terra.py",
                "uv.lock",
            )
        ],
    ]
    if args.proof:
        inputs.extend([HERE / "proof.py", HERE / "proof.txt", ROOT / "protocols/P1-proof.md"])
    deadline = time.monotonic() + args.wait_ocr
    with run("proof" if args.proof else "reconcile", inputs, vars(args), registry) as folder:
        write(folder / "assignments.json", {str(i): b for i, b in enumerate(books, 1)})
        print("pending", len(tasks), "loads", [sum(map(len, b.values())) for b in books], flush=True)

        def worker(n):
            client = Terra(registry, n, stop)
            burst = 0
            for doc, images in books[n - 1].items():
                client.document = doc
                remaining = list(images)
                while remaining and not stop.is_set():
                    available = [k for k in remaining if ready(k)]
                    if not available:
                        if time.monotonic() < deadline:
                            stop.wait(5)
                            continue
                        available = list(remaining)
                    for key in available:
                        if stop.is_set():
                            return
                        remaining.remove(key)
                        if (target / (key + ".json")).exists():
                            continue
                        try:
                            if not ready(key):
                                raise ValueError("missing OCR")
                            data = edit(
                                client, folder, files[key], key, Proof(key, doc) if args.proof else None
                            )
                            burst = 0
                        except Exception as exc:
                            data = dict(image_sha256=key, error=type(exc).__name__, reason=str(exc)[:180])
                            burst = (
                                burst + 1
                                if isinstance(
                                    exc,
                                    (
                                        TransportError,
                                        OSError,
                                        ImportError,
                                        AttributeError,
                                        KeyError,
                                        TypeError,
                                    ),
                                )
                                else 0
                            )
                            if burst >= 3:
                                stop.set()
                        with lock:
                            status = data.get("error", "ok")
                            stats[status] += 1
                            print(
                                json.dumps(dict(worker=n, document=doc, finished=now(), **data)),
                                file=stream,
                                flush=True,
                            )
                            if stats.total() % 10 == 0 or status != "ok":
                                print(now(), n, status, dict(stats), flush=True)

        with (folder / "outcomes.jsonl").open("x") as stream, ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(worker, range(1, len(books) + 1)))
        write(
            folder / "summary.json",
            dict(
                counts=dict(stats),
                requested=len(tasks),
                stopped=stop.is_set(),
                not_attempted=len(tasks) - stats.total(),
            ),
        )
        if stop.is_set():
            raise InterruptedError("worker halted, inspect sealed run")


if __name__ == "__main__":
    main()
