"""One isolated low-effort pass over the fixed paired sample. The comparator never runs here."""

import argparse
import json
import os
import signal
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from corpus.compare.sample import HERE, LOCK, STRATA
from corpus.pipeline import vlm_merge as pipeline
from infra.record import ROOT, now, run, sha, write
from infra.terra import Terra, identity
from infra.vision import TransportError


class PageEditor(Terra):
    model = "gpt-6.3-astra"
    profile = "astra"

    def __init__(self, registry, worker, stop, supplement):
        super().__init__(registry, worker, stop)
        self.supplement = supplement

    def call(self, folder, name, messages, **kwargs):
        instruction = dict(messages[0], content=messages[0]["content"] + self.supplement)
        return super().call(folder, name, [instruction, *messages[1:]], **kwargs)


def validate_inputs(draw, rows):
    meta = json.loads((draw / "manifest.json").read_bytes())
    for name in ("sample.json", "excerpt.txt"):
        if sha(draw / name) != meta["outputs_sha256"][name]:
            raise ValueError(name)
    if sha(LOCK) != meta["inputs_sha256"][str(LOCK.relative_to(ROOT))]:
        raise ValueError("input definition changed")
    for line in LOCK.read_text().splitlines():
        checksum, file = line.split("  ", 1)
        if sha(ROOT / file) != checksum:
            raise ValueError("locked file changed " + file)
    if len(rows) != 200 or len({r["image_sha256"] for r in rows}) != 200:
        raise ValueError("sample size")
    for r in rows:
        k = r["image_sha256"]
        if (
            sha(ROOT / r["image_relpath"]) != k
            or sha(pipeline.OUTPUT / (k + ".json")) != r["baseline_sha256"]
        ):
            raise ValueError("source image or baseline changed")
        if any(sha(pipeline.OCR / o / (k + ".json")) != v for o, v in r["inputs"].items()):
            raise ValueError("changed OCR stream")


def execute(draw, prior=()):
    draw = draw.resolve()
    rows = json.loads((draw / "sample.json").read_bytes())
    validate_inputs(draw, rows)
    roles = {i: [r for r in rows if r["worker"] == i] for i in range(1, 51)}
    assert all([r["stratum"] for r in jobs] == list(STRATA) for jobs in roles.values())
    registry = {**identity(), "id": PageEditor.model, "effort": "low"}
    supplemental = "\n\n" + (HERE / "directive.txt").read_text() + "\n" + (draw / "excerpt.txt").read_text()
    inputs = [Path(__file__), draw / "sample.json", draw / "excerpt.txt", draw / "manifest.json", LOCK]
    prev = []
    for src in prior:
        m = json.loads((src / "manifest.json").read_bytes())
        if (
            m["inputs_sha256"].get(str((draw / "sample.json").relative_to(ROOT)))
            != sha(draw / "sample.json")
            or m["models"] != registry
        ):
            raise ValueError("prior run is not part of this comparison")
        if sha(src / "outcomes.jsonl") != m["outputs_sha256"]["outcomes.jsonl"]:
            raise ValueError("damaged prior results")
        inputs.append(src / "manifest.json")
        prev.extend(
            json.loads(l)["image_sha256"]
            for l in (src / "outcomes.jsonl").read_text().splitlines()
            if json.loads(l)["state"] != "transport"
        )
    if len(prev) != len(set(prev)):
        raise ValueError("overlapping completed results")
    if len(prev) == len(rows):
        raise ValueError("all items completed")
    stop = threading.Event()
    lock = threading.Lock()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    stats = Counter()
    with run(
        "astra-low",
        inputs,
        {
            "workers": len(roles),
            "items": len(rows) - len(prev),
            "draw": draw.name,
            "previous": [p.name for p in prior],
        },
        registry,
    ) as folder:

        def work(i):
            client = PageEditor(registry, i, stop, supplemental)
            for r in roles[i]:
                if stop.is_set():
                    break
                k = r["image_sha256"]
                if k in prev:
                    continue
                client.document = r["doc_id"]
                start = time.monotonic()
                row = {
                    "worker": i,
                    "started": now(),
                    "page_id": r["page_id"],
                    "stratum": r["stratum"],
                    "image_sha256": k,
                }
                try:
                    output = pipeline.edit(
                        client, folder, ROOT / r["image_relpath"], k, destination=folder / "pages"
                    )
                    row.update(output, state="ok")
                except TransportError as exc:
                    row.update(state="transport", error=str(exc)[:96])
                    if "temporary rate limit" in str(exc):
                        stop.set()
                except (KeyError, AttributeError, ValueError, TypeError) as exc:
                    row.update(state="invalid_output", error=type(exc).__name__, reason=str(exc)[:128])
                except Exception as exc:
                    row.update(state="failure", error=type(exc).__name__)
                    stop.set()
                with lock:
                    row.update(finished=now(), seconds=time.monotonic() - start)
                    stats[row["state"]] += 1
                    print(json.dumps(row), file=outcomes, flush=True)
                    if sum(stats.values()) % 10 == 0 or row["state"] != "ok":
                        print(now(), dict(stats), row.get("error", ""), flush=True)

        with (folder / "outcomes.jsonl").open("x") as outcomes, ThreadPoolExecutor(max_workers=50) as pool:
            list(pool.map(work, roles))
        write(
            folder / "summary.json",
            {
                "counts": dict(stats),
                "unattempted": len(rows) - len(prev) - stats.total(),
                "stopped": stop.is_set(),
            },
        )
        if stop.is_set():
            raise InterruptedError("See sealed comparison outcomes")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("draw", type=Path)
    parser.add_argument("--previous", action="append", type=Path, default=[])
    args = parser.parse_args()
    execute(args.draw, args.previous)
