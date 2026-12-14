"""Private research adapter for one authenticated visual session per distinct PNG."""

import argparse
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event

from corpus.native.editor import MODEL, EFFORT, submission
from corpus.native.prepare import check
from corpus.native.caption_run import inventory as placements
from corpus.pipeline.figure_ocr import inspect_crop
from corpus.pipeline.materialize import CATALOG, manifest, provenance, load
from infra.record import ROOT, run, sha, write, now
from infra.terra import identity
from infra.vision import TransportError

AREA = ROOT / "build/figure-ocr-v1"
PIN = ROOT / "protocols/figure-ocr.sha256"
SOURCES = (ROOT / "build/astra-native-v1/sources").resolve()
INPUT = (ROOT / "build/caption-edition/initial").resolve()


def inventory(db):
    result = {}
    packets = {r["image_sha256"]: r for r in load(provenance(SOURCES, manifest(SOURCES), "inventory.json"))}
    for ref, row in placements(db).items():
        src = row["packet"]
        im = src["image_sha256"]
        key = src["crop_sha256"]
        info = packets[im]
        packet = dict(
            image_sha256=im,
            crop_sha256=key,
            box_px=src["box_px"],
            page_size_px=[int(info["width_px"]), int(info["height_px"])],
            page_pdf_sha256=info["page_pdf_sha256"],
        )
        path = SOURCES / "packets" / im / "page.pdf"
        base = dict(
            packet=packet, figure=row["figure"], page=info["image_relpath"], pdf=str(path.relative_to(ROOT))
        )
        selected = result.setdefault(key, dict(**base, placements=[]))
        check(all(selected[k] == v for k, v in base.items()), "inconsistent duplicate")
        selected["placements"].append(ref)
    check(
        len(result) == 625 and sum(len(r["placements"]) for r in result.values()) == 631, "figure coverage"
    )
    return result


def perform(folder, key, row):
    work = folder / key
    work.mkdir()
    with tempfile.TemporaryDirectory(dir=AREA) as tmp:
        ws = Path(tmp)

        def send(turn, q, images):
            return submission(ws, work, turn, q, images)

        result = inspect_crop(
            row["packet"], ROOT / row["pdf"], ROOT / row["page"], ROOT / row["figure"], work, send
        )
    write(work / "result.json", result)
    return dict(
        key=key,
        status="ok",
        action=result["status"],
        regions=len(result["regions"]),
        sha256=sha(work / "result.json"),
        finished=now(),
    )


def settings():
    return {**identity(), "id": MODEL, "effort": EFFORT}


def source():
    parent = INPUT
    pm = manifest(parent)
    db = provenance(parent, pm, "corpus.sqlite")
    check(
        sha(db)
        == sha(CATALOG / "corpus.sqlite")
        == load(ROOT / "build/caption-edition/installed.json")["active_sha256"],
        "edition identity",
    )
    for line in PIN.read_text().splitlines():
        h, f = line.split(maxsplit=1)
        check(sha(ROOT / f) == h, "program changed " + f)
    return db, inventory(db)


def prior(rows):
    index = {}
    inputs = []
    ident = settings()
    for link in sorted(AREA.glob("batch-*")):
        folder = link.resolve(strict=True)
        meta = manifest(folder)
        check(
            not meta["abort"]
            and meta["models"] == ident
            and meta["parameters"]["protocol"] == sha(PIN)
            and load(provenance(folder, meta, "inventory.json")) == rows,
            "batch integrity or changed client",
        )
        inputs.append(folder / "manifest.json")
        for r in map(json.loads, provenance(folder, meta, "outcomes.jsonl").read_text().splitlines()):
            if r["status"] != "ok":
                continue
            k = r["key"]
            check(
                k in rows
                and k not in index
                and sha(provenance(folder, meta, k + "/result.json")) == r["sha256"],
                "duplicate or stale",
            )
            index[k] = folder
    return inputs, index


def execute(workers, limit):
    check(1 <= workers <= 100 and (limit is None or limit > 0), "limits")
    AREA.mkdir(exist_ok=True, mode=0o700)
    db, rows = source()
    prior_files, index = prior(rows)
    pending = sorted((k for k in rows if k not in index), key=lambda k: k)
    pending = pending[:limit]
    check(pending, "all figures completed")
    params = dict(workers=workers, pending=len(pending), completed=len(index), protocol=sha(PIN))
    counts, stop = Counter(), Event()
    with run(
        "figure-labels",
        [db.parent / "manifest.json", db, SOURCES / "manifest.json", PIN, Path(__file__), *prior_files],
        params,
        settings(),
    ) as out:
        (AREA / ("batch-" + out.name)).symlink_to(os.path.relpath(out, AREA), target_is_directory=True)
        write(out / "inventory.json", rows)

        def process(key):
            if stop.is_set():
                return dict(key=key, status="unserved")
            try:
                return perform(out, key, rows[key])
            except TransportError as exc:
                if str(exc) != "CLI transport failure":
                    stop.set()
                return dict(key=key, status="transport", reason=str(exc))
            except Exception as exc:
                return dict(key=key, status="invalid", exception=type(exc).__name__, reason=str(exc)[:180])

        with ThreadPoolExecutor(max_workers=workers) as pool, (out / "outcomes.jsonl").open("x") as f:
            jobs = [pool.submit(process, k) for k in pending]
            for job in as_completed(jobs):
                r = job.result()
                counts[r["status"]] += 1
                if counts["invalid"] >= 10 or counts["transport"] >= 10:
                    stop.set()
                print(json.dumps(r), file=f, flush=True)
                if counts.total() % 25 == 0 or r["status"] not in ("ok", "unserved"):
                    print(now(), dict(counts), r.get("reason", ""), flush=True)
        write(out / "summary.json", dict(counts=counts, total=len(rows), previous=len(index)))
        print(dict(counts))
    return 0 if counts["ok"] == len(pending) else 2


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=80)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    raise SystemExit(execute(args.workers, args.limit))
