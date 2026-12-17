"""S5 · Step 4 · Keep, recover or write the caption of every figure placement.

Input:  build/astra-native-v1/publication-v1.1 (step 2), the catalogued PDFs, page images and figure crops
Output: runs/<id>-figure-review-*/<placement>/ with every request, response, PDF detail and result.json,
        plus inventory.json and outcomes.jsonl; linked as build/caption-edition/batch-<id>
Run:    python -m step1.s5_corpus_structure.step4_run_captions [--limit N]

Model and reasoning effort come from step1/models.json (captions). One session per placement
(631 in the study). The session sees the page image, the crop and the source packet, and may open
other pages of the same PDF read-only (generate_captions.caption). Placements without a printed
caption are served first. Finished placements of earlier batches are not repeated.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from core.llm import ChatClient, TransportError, load_step1_models
from core.record import ROOT, now, run, sha, write
from step1.s5_corpus_structure.generate_captions import caption
from step1.s5_corpus_structure.lib.records import CATALOG, MODELS, check, load, manifest, provenance
from step1.s5_corpus_structure.lib.session import compatible, pinned, submit
from step1.s5_corpus_structure.step2_add_figure_text import FINAL

HERE = Path(__file__).resolve().parent
CONFIG = load_step1_models(MODELS)["captions"]
MODEL = CONFIG["model"]
EFFORT = CONFIG.get("reasoning_effort")
AREA = ROOT / "build/caption-edition"
PIN = ROOT / "protocols/captions.sha256"          # study protocol lock; its digest is recorded in every batch
PROMPT = HERE / "caption_prompt.txt"


def inventory(db):
    """One entry per figure placement: the source packet and the three files the session reads."""
    result = {}
    with closing(sqlite3.connect(db.resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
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
                result[key] = dict(packet=packet, pdf=str((CATALOG / pr).relative_to(ROOT)), page=im, figure=fig["file"])
    return result


def perform(client, folder, key, row):
    work = folder / key
    work.mkdir()

    def send(turn, q, images):
        return submit(client, work, turn, q, images)

    result = caption(row["packet"], ROOT / row["pdf"], ROOT / row["page"], ROOT / row["figure"], work, send)
    write(work / "result.json", result)
    return dict(
        key=key,
        status="ok",
        action=result["action"],
        crop_status=result["crop_status"],
        sha256=sha(work / "result.json"),
        finished=now(),
    )


def source():
    """The parent edition (v1.1) and its figure placements. The prompt must be the study prompt."""
    parent = FINAL.resolve(strict=True)
    db = provenance(parent, manifest(parent), "corpus.sqlite")
    pinned(PIN, "corpus/pipeline/caption.txt", PROMPT)
    return db, inventory(db)


def prior(rows):
    """Finished placements of all earlier batches: placement -> batch folder."""
    index, inputs = {}, []
    for link in sorted(AREA.glob("batch-*")):
        folder = link.resolve(strict=True)
        meta = manifest(folder)
        compatible(meta, MODEL, EFFORT, PIN, rows, load(provenance(folder, meta, "inventory.json")))
        inputs.append(folder / "manifest.json")
        for r in map(json.loads, provenance(folder, meta, "outcomes.jsonl").read_text().splitlines()):
            if r["status"] != "ok":
                continue
            k = r["key"]
            check(
                k in rows and k not in index and sha(provenance(folder, meta, k + "/result.json")) == r["sha256"],
                "duplicate or stale",
            )
            index[k] = folder
    return inputs, index


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL (or LLM_BASE_URL)")
    parser.add_argument("--limit", type=int, default=None, help="Caption at most N pending placements")
    args = parser.parse_args()
    check(args.limit is None or args.limit > 0, "limit")
    AREA.mkdir(exist_ok=True, mode=0o700)
    db, rows = source()
    prior_files, index = prior(rows)
    pending = sorted((k for k in rows if k not in index), key=lambda k: (bool(rows[k]["packet"]["caption"]), k))
    pending = pending[: args.limit]
    check(pending, "all captions completed")
    client = ChatClient(MODEL, endpoint=args.endpoint, effort=EFFORT)
    params = dict(pending=len(pending), completed=len(index), protocol=sha(PIN))
    counts = Counter()
    inputs = [db.parent / "manifest.json", db, PIN, PROMPT, Path(__file__), *prior_files]
    with run("figure-review", inputs, params, client.identity()) as out:
        (AREA / ("batch-" + out.name)).symlink_to(os.path.relpath(out, AREA), target_is_directory=True)
        write(out / "inventory.json", rows)
        with (out / "outcomes.jsonl").open("x") as f:
            for key in pending:
                try:
                    r = perform(client, out, key, rows[key])
                except TransportError as exc:
                    r = dict(key=key, status="transport", reason=str(exc)[:65])
                except Exception as exc:
                    r = dict(key=key, status="invalid", exception=type(exc).__name__, reason=str(exc)[:180])
                counts[r["status"]] += 1
                print(json.dumps(r), file=f, flush=True)
                # Stop early on a broken endpoint or a systematically invalid output format.
                if counts["invalid"] >= 10 or counts["transport"] >= 10:
                    break
        write(out / "summary.json", dict(counts=counts, total=len(rows), previous=len(index)))
        print(dict(counts))
    return 0 if counts["ok"] == len(pending) else 2


if __name__ == "__main__":
    raise SystemExit(main())
