"""S5 · Step 5 · Replay every caption decision and write the caption edition (CC-astra-native-v1.1/captions-1).

Input:  build/astra-native-v1/publication-v1.1 (step 2), build/caption-edition/batch-* (step 4)
Output: runs/<id>-caption-publication-*/corpus.sqlite, page_ocr.jsonl, lineage.jsonl, summary.json;
        linked as build/caption-edition/initial
Run:    python -m step1.s5_corpus_structure.step5_publish_captions

No model is called. A placement is accepted only if its stored session replays exactly: same prompt,
same images, same PDF details, same decision. Only `page_ocr.figures` changes (caption, caption_origin,
kind and the caption history). Page text, order, layout and sections stay byte-identical, and every
crop is compared with its box on the page image pixel by pixel.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from PIL import Image

from core.record import ROOT, run, sha, write
from core.vision import digest
from step1.s5_corpus_structure.generate_captions import caption, enriched
from step1.s5_corpus_structure.lib.records import (
    PLACEMENTS,
    check,
    check_db,
    encoded,
    load,
    manifest,
    provenance,
)
from step1.s5_corpus_structure.step4_run_captions import AREA, EFFORT, MODEL, PIN, PROMPT, prior, source

FIGURES = 631                                     # figure placements in the study edition


def replay(key, row, source, tmp):
    """Re-run the caption logic against the stored turns of one placement."""
    registry = manifest(source)

    def artifact(name):
        return provenance(source, registry, key + "/" + name)

    yielded = []

    def play(turn, prompt, images):
        request = load(artifact(f"turn-{turn}-request.json"))
        check(
            request["prompt"] == prompt
            and request["images"] == [sha(p) for p in images]
            and request["model"] == MODEL
            and request["effort"] == EFFORT,
            "caption request identity",
        )
        for img in images[2:]:
            check(sha(img) == sha(artifact(img.name)), "PDF tool image")
        response = artifact(f"turn-{turn}-response.json")
        yielded.append(sha(response))
        return load(response)["text"]

    with tempfile.TemporaryDirectory(dir=tmp) as t:
        decision = caption(row["packet"], ROOT / row["pdf"], ROOT / row["page"], ROOT / row["figure"], Path(t), play)
    check(load(artifact("result.json")) == decision, "caption replay")
    return decision, yielded


def main():
    os.umask(0o077)
    db, rows = source()
    receipts, index = prior(rows)
    check(set(rows) == set(index) and not (AREA / "initial").exists(), "pending or already sealed")
    base = db.parent
    original = provenance(base, manifest(base), "page_ocr.jsonl")
    orig = load(provenance(base, manifest(base), "publication.json"))
    check(sha(db) == orig["database_sha256"], "parent")
    inputs = [db, original, base / "manifest.json", PIN, PROMPT, *receipts, Path(__file__)]
    stats, origins, status = Counter(), Counter(), Counter()
    touched = set()
    models = {"id": MODEL, "effort": EFFORT}
    with run("caption-publication", inputs, {"scope": "all PDF placements", "parent": base.name}, models) as out:
        path = out / "corpus.sqlite"
        shutil.copyfile(db, path)
        with (
            closing(sqlite3.connect(path)) as conn,
            (out / "page_ocr.jsonl").open("x") as pages,
            (out / "lineage.jsonl").open("x") as ledger,
            original.open() as first,
            conn,
        ):
            check_db(conn, PLACEMENTS)
            conn.row_factory = sqlite3.Row
            for line in first:
                item = json.loads(line)
                pid = item["page_id"]
                parent_row = dict(
                    conn.execute(
                        "SELECT page_id,section_path,content_md,layout_json,figures FROM page_ocr WHERE page_id=?",
                        (pid,),
                    ).fetchone()
                )
                for field in ("section_path", "layout_json", "figures"):
                    parent_row[field] = json.loads(parent_row[field])
                check(item == parent_row, "database export")
                for i, fig in enumerate(item["figures"], 1):
                    k = f"{pid}_f{i:03d}"
                    p = rows[k]
                    with Image.open(ROOT / p["page"]) as page, Image.open(ROOT / p["figure"]) as crop:
                        source_image = page.convert("RGB").crop(fig["box"])
                        check(
                            crop.size == source_image.size and crop.convert("RGB").tobytes() == source_image.tobytes(),
                            "crop pixels",
                        )
                    result, turns = replay(k, p, index[k], out)
                    f = enriched(fig, result, p["packet"], MODEL)
                    item["figures"][i - 1] = f
                    item_origin = f["caption_origin"]
                    origins[item_origin] += 1
                    status[result["crop_status"]] += 1
                    stats.update(
                        placements=1,
                        missing_before=int(not fig["caption"].strip()),
                        pdf_requests=len(turns) - 1,
                    )
                    print(
                        encoded(
                            dict(
                                item=k,
                                run=index[k].name,
                                packet=p,
                                origin=item_origin,
                                caption_sha256=digest(f["caption"]),
                                response_sha256=turns,
                                decision=result,
                            )
                        ),
                        file=ledger,
                    )
                    touched.add(k)
                conn.execute("UPDATE page_ocr SET figures=? WHERE page_id=?", (encoded(item["figures"]), pid))
                check(
                    json.loads(conn.execute("SELECT figures FROM page_ocr WHERE page_id=?", (pid,)).fetchone()[0])
                    == item["figures"],
                    "readback",
                )
                stats.update(pages=1)
                print(encoded(item), file=pages)
            conn.row_factory = None
            check_db(conn, PLACEMENTS)
            check(set(rows) == touched and len(rows) == stats["placements"] == FIGURES, "missing caption")
        path.chmod(0o400)
        summary = dict(counts=dict(stats), origins=dict(origins), status=dict(status))
        print(summary)
        write(out / "summary.json", summary)
        write(
            out / "publication.json",
            dict(
                parent=base.name,
                edition="CC-astra-native-v1.1/captions-1",
                database_sha256=sha(path),
                jsonl_sha256=sha(out / "page_ocr.jsonl"),
            ),
        )
    (AREA / "initial").symlink_to(os.path.relpath(out, AREA), target_is_directory=True)


if __name__ == "__main__":
    main()
