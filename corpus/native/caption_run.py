"""Run the caption module on each physical placement with the authenticated research CLI."""

import argparse
import json
import os
import sqlite3
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from threading import Event

from corpus.native.editor import MODEL, EFFORT, submission
from corpus.native.prepare import check
from corpus.native.retain import FINAL
from corpus.pipeline.captions import caption
from corpus.pipeline.materialize import CATALOG, manifest, provenance, load
from infra.record import ROOT, run, sha, write, now
from infra.terra import identity
from infra.vision import TransportError

AREA = ROOT / "build/caption-edition"
PIN = ROOT / "protocols/captions.sha256"


def inventory(db):
    result = {}
    with closing(
        sqlite3.connect(db.resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as conn:
        for pid, num, did, n, pr, im, k, vals in conn.execute(
            "SELECT page_id,page_num,doc_id,page_count,pdf_relpath,image_relpath,image_sha256,figures "
            "FROM pages JOIN documents USING(doc_id) JOIN page_ocr USING(page_id) ORDER BY page_id"
        ):
            for i, fig in enumerate(json.loads(vals), 1):
                key = f"{pid}_f{i:03d}"
                packet = dict(
                    document="document.pdf",
                    document_sha256=did,
                    pages=n,
                    page=num,
                    page_id=pid,
                    image_sha256=k,
                    box_px=fig["box"],
                    crop_sha256=fig["sha256"],
                    caption=fig["caption"],
                    figure_on_page=i,
                )
                result[key] = dict(
                    packet=packet, pdf=str((CATALOG / pr).relative_to(ROOT)), page=im, figure=fig["file"]
                )
    return result


def perform(folder, key, row):
    work = folder / key
    work.mkdir()
    with tempfile.TemporaryDirectory(dir=AREA) as tmp:
        ws = Path(tmp)

        def send(turn, q, images):
            return submission(ws, work, turn, q, images)

        result = caption(
            row["packet"], ROOT / row["pdf"], ROOT / row["page"], ROOT / row["figure"], work, send
        )
    write(work / "result.json", result)
    return dict(
        key=key,
        status="ok",
        action=result["action"],
        crop_status=result["crop_status"],
        sha256=sha(work / "result.json"),
        finished=now(),
    )


def settings():
    return {**identity(), "id": MODEL, "effort": EFFORT}


def source():
    parent = FINAL.resolve(strict=True)
    pm = manifest(parent)
    db = provenance(parent, pm, "corpus.sqlite")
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
    pending = sorted(
        (k for k in rows if k not in index), key=lambda k: (bool(rows[k]["packet"]["caption"]), k)
    )
    pending = pending[:limit]
    check(pending, "all captions completed")
    params = dict(workers=workers, pending=len(pending), completed=len(index), protocol=sha(PIN))
    counts, stop = Counter(), Event()
    with run(
        "figure-review",
        [db.parent / "manifest.json", db, PIN, Path(__file__), *prior_files],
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
