"""S5 · Step 2 of 3 · Add the text the model transcribed inside figures (edition CC-astra-native-v1.1).

Input:  build/astra-native-v1/publication (step 1) and the sealed S4 edit programs
Output: runs/<id>-astra-retain-*/corpus.sqlite, page_ocr.jsonl, placements.jsonl, retained.jsonl;
        linked as build/astra-native-v1/publication-v1.1
Run:    python -m step1.s5_corpus_structure.step2_add_figure_text

No model is called. In some edit programs the model wrote text into a figure block (labels,
arrows, legend entries). Step 1 keeps figures as image links only. This step inserts each such
model-written figure text as a separate `figure_text` block at its original position in
layout_json and content_md. Every other block stays byte-identical: removing the new blocks
must give back the step 1 row exactly.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from collections import Counter
from contextlib import closing

from core.record import ROOT, run, sha, write
from core.vision import digest
from step1.s3_ocr_three_readers.lib.blocks import FIGURE
from step1.s4_vlm_merge.prepare_packets import AREA
from step1.s5_corpus_structure.lib.records import (
    PLACEMENTS,
    UNIQUE_IMAGES,
    check,
    check_db,
    encoded,
    load,
    manifest,
    provenance,
    run_path,
    table_counts,
    validate_page,
)
from step1.s5_corpus_structure.step1_build_database import VERSION

EDITION = VERSION + ".1"
FINAL = AREA / "publication-v1.1"
LINK = re.compile(r"!\[[^\]\n]*\]\([^)\n]+\)")


def project(before, index, blocks, changes):
    """Add model-written figure text at its original slot, preserving each prior block."""
    edits = {e["id"] for e in changes if isinstance(e.get("text"), str)}
    slots = {b["id"]: i for i, b in enumerate(blocks)}
    refs = {r["index"]: r["slot"] for r in index["placements"]}
    extra, placeholders = {}, []
    for i, b in enumerate(blocks):
        if b["type"] not in FIGURE or b["id"] not in edits or not b["text"].strip():
            continue
        check(b["edited"], "graphic without program")
        if LINK.fullmatch(b["text"].strip()):
            check(i in refs.values(), "orphan reference")
            placeholders.append(b["id"])
            continue
        extra[i] = {**b, "type": "figure_text", "origin": "editor"}
    if not extra:
        return before, [], placeholders
    layout = before["layout_json"]
    check(not any(b["type"] == "figure_text" for b in layout), "input already projected")
    ordered = []
    for b in layout:
        slot = refs[b["figure_index"]] if "figure_index" in b else slots[b["id"]]
        ordered.append((slot, b))
    check([k for k, _ in ordered] == sorted(k for k, _ in ordered), "parent order")
    ordered.extend(extra.items())
    output = [b for _, b in sorted(ordered, key=lambda x: x[0])]

    def text(seq):
        return "\n\n".join(b["text"] for b in seq if b["text"]).strip()

    stripped = [b for b in output if b["type"] != "figure_text"]
    check(stripped == layout and text(stripped) == before["content_md"], "parent round trip")
    check([b for b in output if b["type"] == "figure_text"] == list(extra.values()), "lost figure text")
    return {**before, "layout_json": output, "content_md": text(output)}, list(extra.values()), placeholders


def main():
    os.umask(0o077)
    parent = (AREA / "publication").resolve(strict=True)
    pm = manifest(parent)
    check(not pm["abort"] and not FINAL.exists(), "unavailable parent or existing final")

    def src(name):
        return provenance(parent, pm, name)

    pub = load(src("publication.json"))
    check(pub["edition"] == VERSION and sha(src("corpus.sqlite")) == pub["database_sha256"], "parent")
    lineage = {r["image_sha256"]: r for r in map(json.loads, src("lineage.jsonl").read_text().splitlines())}
    check(len(lineage) == UNIQUE_IMAGES, "incomplete parent")
    inputs = [__file__, parent / "manifest.json", src("publication.json"), src("corpus.sqlite"),
              src("placements.jsonl"), src("page_ocr.jsonl"), src("lineage.jsonl")]
    stats, visited, families = Counter(), set(), {}
    with run("astra-retain", inputs, {"edition": EDITION, "parent": parent.name}, pm["models"]) as dst:
        target = dst / "corpus.sqlite"
        shutil.copyfile(parent / "corpus.sqlite", target)
        with (
            closing(sqlite3.connect(target)) as db,
            (parent / "page_ocr.jsonl").open() as records,
            (parent / "placements.jsonl").open() as indices,
            (dst / "page_ocr.jsonl").open("x") as pages,
            (dst / "placements.jsonl").open("x") as ledger,
            (dst / "retained.jsonl").open("x") as changes,
            db,
        ):
            check_db(db, PLACEMENTS)
            db.row_factory = sqlite3.Row
            for line, idx in zip(records, indices, strict=True):
                before, index = json.loads(line), json.loads(idx)
                pid = before["page_id"]
                check(index["page_id"] == pid and digest(before) == index["export_sha256"], "parent row")
                meta = dict(db.execute(
                    "SELECT p.*,d.lang,d.family_id FROM pages p JOIN documents d USING(doc_id) WHERE p.page_id=?",
                    (pid,)).fetchone())
                key = meta["image_sha256"]
                check(index["source_image"] == key, "image binding")
                proof = lineage[key]
                editor = run_path(proof["editor_run"])
                f = editor / "pages" / (key + ".json")
                g = editor / key / "decision.json"
                check(sha(f) == proof["derived_sha256"] and sha(g) == proof["program_sha256"], "decision digest")
                draft, program = load(f), load(g)
                check(digest(program) == draft["raw_sha256"] and draft["image_sha256"] == key, "decision")
                after, added, refs = project(before, index, draft["layout_json"], program["changes"])
                for fig in after["figures"]:
                    check(sha(ROOT / fig["file"]) == fig["sha256"], "crop")
                validate_page({**meta, **after}, families)
                db.execute(
                    "UPDATE page_ocr SET content_md=?,layout_json=?,ocr_version=? WHERE page_id=? AND ocr_version=?",
                    (after["content_md"], encoded(after["layout_json"]), EDITION, pid, VERSION),
                )
                check(db.execute("SELECT changes()").fetchone()[0] == 1, "placement missing or duplicate")
                readback = dict(db.execute(
                    "SELECT page_id,section_path,content_md,layout_json,figures FROM page_ocr WHERE page_id=?",
                    (pid,)).fetchone())
                for field in ("section_path", "layout_json", "figures"):
                    readback[field] = json.loads(readback[field])
                check(after == readback, "database round trip")
                print(encoded(after), file=pages)
                print(encoded({**index, "export_sha256": digest(after), "parent_sha256": index["export_sha256"]}), file=ledger)
                if added or refs:
                    print(encoded(dict(
                        page_id=pid, image_sha256=key, program_sha256=proof["program_sha256"], references=refs,
                        added=[dict(id=b["id"], text_digest=digest(b["text"]), box=b["box"]) for b in added],
                    )), file=changes)
                stats.update(placements=1, touched_placements=int(bool(added)))
                if key not in visited:
                    tables, bad = table_counts(after["content_md"])
                    stats.update(images=1, touched_images=int(bool(added)), explicit_blocks=len(added),
                                 links=len(refs), figures=len(after["figures"]), tables=tables,
                                 irregular_table_markup=int(bad))
                    visited.add(key)
            check(set(lineage) == visited and stats["placements"] == PLACEMENTS, "incomplete coverage")
            db.row_factory = None
            check_db(db, PLACEMENTS)
        target.chmod(0o400)
        write(dst / "summary.json", dict(counts=dict(stats), parent=parent.name))
        write(dst / "publication.json", {**pub, "edition": EDITION, "database_sha256": sha(target),
                                         "jsonl_sha256": sha(dst / "page_ocr.jsonl"), "parent": parent.name})
        print(dict(stats))
    FINAL.symlink_to(os.path.relpath(dst, AREA), target_is_directory=True)


if __name__ == "__main__":
    main()
