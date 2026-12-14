"""Replay the caption decisions without calling a model or changing page evidence."""

import json
import os
import shutil
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from PIL import Image

from corpus.native.caption_run import AREA, PIN, MODEL, EFFORT, source, prior, settings
from corpus.native.prepare import check
from corpus.pipeline.captions import caption, enriched
from corpus.pipeline.materialize import manifest, provenance, encoded, load, check_db
from infra.record import ROOT, sha, write, run
from infra.vision import digest


def replay(key, row, source, tmp):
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
        decision = caption(
            row["packet"], ROOT / row["pdf"], ROOT / row["page"], ROOT / row["figure"], Path(t), play
        )
    check(load(artifact("result.json")) == decision, "caption replay")
    return decision, yielded


def assemble():
    db, rows = source()
    receipts, index = prior(rows)
    check(set(rows) == set(index) and not (AREA / "initial").exists(), "pending or already sealed")
    base = db.parent
    original = provenance(base, manifest(base), "page_ocr.jsonl")
    orig = load(provenance(base, manifest(base), "publication.json"))
    check(sha(db) == orig["database_sha256"], "parent")
    inputs = [db, original, base / "manifest.json", PIN, *receipts, Path(__file__)]
    stats, origins, status = Counter(), Counter(), Counter()
    touched = set()
    with run(
        "caption-publication", inputs, {"scope": "all PDF placements", "parent": base.name}, settings()
    ) as out:
        path = out / "corpus.sqlite"
        shutil.copyfile(db, path)
        with (
            closing(sqlite3.connect(path)) as conn,
            (out / "page_ocr.jsonl").open("x") as pages,
            (out / "lineage.jsonl").open("x") as ledger,
            original.open() as first,
            conn,
        ):
            check_db(conn, 2415)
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
                            crop.size == source_image.size
                            and crop.convert("RGB").tobytes() == source_image.tobytes(),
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
                conn.execute(
                    "UPDATE page_ocr SET figures=? WHERE page_id=?", (encoded(item["figures"]), pid)
                )
                check(
                    json.loads(
                        conn.execute("SELECT figures FROM page_ocr WHERE page_id=?", (pid,)).fetchone()[0]
                    )
                    == item["figures"],
                    "readback",
                )
                stats.update(pages=1)
                print(encoded(item), file=pages)
            conn.row_factory = None
            check_db(conn, 2415)
            check(set(rows) == touched and len(rows) == stats["placements"] == 631, "missing caption")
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
    os.umask(0o077)
    assemble()
