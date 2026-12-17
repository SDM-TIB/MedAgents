"""S5 · Step 1 of 3 · Replay every merged page and build the corpus database (edition CC-astra-native-v1).

Input:  build/astra-native-v1/sources (S4 step 1), build/astra-native-v1/batch-* (S4 step 2),
        build/corpus/catalog.sqlite (families, documents, pages from S1/S2)
Output: runs/<id>-astra-publication-*/corpus.sqlite with page_ocr for all 2,415 placements,
        page_ocr.jsonl, placements.jsonl, lineage.jsonl, summary.json;
        linked as build/astra-native-v1/publication
Run:    python -m step1.s5_corpus_structure.step1_build_database

No model is called. Each of the 2,392 page images is accepted only if its stored S4 session
replays exactly:

  - the packet files (one-page PDF, words, page image, three OCR readings) have the recorded digests,
  - every request sent the same prompt and the same images, and every tool image matches,
  - applying the final edit program to the OCR blocks gives the stored page record,
  - every figure crop has exactly the pixels of its box on the page image.

The page record is then exported per placement (a page image used by two documents appears twice).
`section_path` is the list of printed headings the model read on that page. It is passed through
unchanged; no heading is inherited from another page.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import sqlite3
import tempfile
import warnings
from collections import Counter
from contextlib import closing
from pathlib import Path

from bs4 import MarkupResemblesLocatorWarning
from PIL import Image

from core.paths import catalog
from core.record import ROOT, run, sha, write
from core.vision import digest, obj
from step1.s3_ocr_three_readers.lib.blocks import reconcile
from step1.s4_vlm_merge.merge_pages import EFFORT, MODEL, SPECIFICATION, bindings, workspace
from step1.s4_vlm_merge.prepare_packets import AREA, CAT
from step1.s5_corpus_structure.export_markdown import export_page
from step1.s5_corpus_structure.lib.records import (
    BACKUP,
    CATALOG,
    DB,
    MODELS,
    PLACEMENTS,
    UNIQUE_IMAGES,
    check,
    check_db,
    encoded,
    load,
    manifest,
    ocr_digests,
    provenance,
    rectangular,
    run_path,
    table_counts,
    validate_page,
)

VERSION = "CC-astra-native-v1"
CROPS = ROOT / "build/figures/astra-native-v1"


class ExactHeading:
    """Pass through the model's own heading path. Never infer a section from another page."""

    @staticmethod
    def path(page, draft):
        return list(draft["section_path"]), []


def merged_pages(base):
    """All accepted S4 pages: image SHA-256 -> batch folder. All batches must share one model identity."""
    index, sources, identities = {}, [], set()
    for f in sorted(AREA.glob("batch-*")):
        path = f.resolve()
        m = load(path / "manifest.json")
        identities.add(encoded(m["models"]))
        check(
            not m["abort"]
            and m["models"]["id"] == MODEL
            and m["models"]["effort"] == EFFORT
            and m["parameters"]["inventory"] == sha(base / "inventory.json"),
            "incompatible batch " + path.name,
        )
        check(sha(path / "outcomes.jsonl") == m["outputs_sha256"]["outcomes.jsonl"], "outcome identity")
        sources.append(path / "manifest.json")
        for line in (path / "outcomes.jsonl").read_text().splitlines():
            item = obj(line)
            if item["state"] != "ok":
                continue
            k = item["image_sha256"]
            check(k not in index and sha(path / "pages" / (k + ".json")) == item["sha256"], "duplicate or changed")
            index[k] = path
    check(len(identities) == 1, "batches use different model identities")
    return sources, index


def replay(row, base, source, *, locked=True):
    """Re-check one S4 page session from its receipts. Returns the page record and its lineage."""
    k = row["image_sha256"]
    root = source / k

    def receipt(path):
        if locked:
            provenance(source, manifest(source), str(path.relative_to(source)))
        return load(path)

    output = source / "pages" / (k + ".json")
    data = receipt(output)
    decision = receipt(root / "decision.json")
    runtime = receipt(root / "runtime.json")
    result = receipt(root / "derived.json")
    check(result["sha256"] == sha(output), "derived bytes")
    check(
        data["raw_sha256"] == digest(decision)
        and data["run_id"] == source.name
        and data["image_sha256"] == k
        and data["model"] == runtime["model"] == MODEL
        and data["effort"] == runtime["effort"] == EFFORT,
        "decision binding",
    )
    check(
        data["pdf_sha256"] == row["page_pdf_sha256"]
        and data["words_sha256"] == row["words_sha256"]
        and data["word_count"] == row["word_count"],
        "native identity",
    )
    files = bindings(row, base)
    check(runtime["input_digests"] == {n: s for n, (_, s) in files.items()}, "runtime files")
    check(row["inputs"] == data["inputs"] and data["source_ocr_sha256"] == digest(row["inputs"]), "OCR hashes")
    revisions = load(MODELS)["ocr_readers"]
    raw_runs = {}
    with tempfile.TemporaryDirectory(dir=AREA) as t:
        ws = Path(t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MarkupResemblesLocatorWarning)
            size, choices, alerts, initial = workspace(row, base, ws)
        check(runtime["blocks_sha256"] == sha(ws / "blocks.json") and data["source_warnings"] == alerts, "OCR input blocks")
        for ch in row["inputs"]:
            original = load(ws / (ch + ".json"))
            check(original["revision"] == revisions[ch]["revision"], "unregistered OCR revision")
            raw_runs[ch] = original["run_id"]
            if locked:
                f = run_path(original["run_id"])
                raw = {s: v for s, v in original.items() if s not in ("revision", "run_id")}
                check(ocr_digests(f)[k] == digest(raw), "raw OCR result")
    calls = Counter()
    images = [k]
    for step in range(result["step"] + 1):
        wire = receipt(root / f"turn-{step}-request.json")
        answer = receipt(root / f"turn-{step}-response.json")
        check(
            wire["model"] == MODEL
            and wire["effort"] == EFFORT
            and wire["prompt_sha256"] == hashlib.sha256(wire["prompt"].encode()).hexdigest()
            and (wire["prompt"] == initial if step == 0 else wire["prompt"].startswith(initial))
            and wire["images"] == images,
            "submitted page",
        )
        if (root / f"tool-{step}.json").exists():
            tool = receipt(root / f"tool-{step}.json")
            check(obj(answer["text"]) == tool["request"], "tool request binding")
            calls[tool["request"]["tool"]] += 1
            if tool["image_sha256"]:
                check(sha(root / f"detail-{step}.png") == tool["image_sha256"], "tool image")
                images.append(tool["image_sha256"])
    check(
        sum(calls.values()) == data["tool_calls"] == result["calls"] and obj(answer["text"]) == decision,
        "final response binding",
    )
    expected = reconcile(decision, choices, size)
    for key in ["layout_json", "section_path", "printed_page", "flags", "base", "changes"]:
        check(expected[key] == data[key], "program replay " + key)
    for part in data["layout_json"]:
        rectangular(part["box"], size)
    links = []
    if data["figures"]:
        with Image.open(ROOT / row["image_relpath"]) as img:
            page = img.convert("RGB")
            for n, fig in enumerate(data["figures"], 1):
                rectangular(fig["box"], size)
                original = source / "figures" / f"{k}-{n:03}.png"
                check(str(original.relative_to(ROOT)) == fig["file"] and sha(original) == fig["sha256"], "crop hash")
                with Image.open(original) as im:
                    ref = page.crop(fig["box"])
                    check(im.size == ref.size and im.convert("RGB").tobytes() == ref.tobytes(), "crop pixels")
                links.append(f"![Figure {n}]({fig['file']})")
    check(
        [{t: f[t] for t in ("caption", "box")} for f in data["figures"]] == expected["figures"],
        "graphic instructions",
    )
    text = (expected["content_md"] + "\n\n" + "\n".join(links)).strip()
    check(text == data["content_md"], "rendered text")
    tables, bad = table_counts(text)
    trace = {
        "image_sha256": k,
        "editor_run": source.name,
        "derived_sha256": sha(output),
        "program_sha256": sha(root / "decision.json"),
        "ocr_runs": raw_runs,
        "pdf_page": row["source_page_num"],
        "source_sha256": row["source_sha256"],
        "word_count": row["word_count"],
        "inputs": runtime["input_digests"],
        "tools": dict(calls),
        "repairs": result["repairs"],
        "uncertainties": decision["uncertainties"],
        "flags": data["flags"],
        "tables": tables,
        "irregular_table_markup": bad,
        "n_figures": len(links),
        "blank": decision["blank"],
    }
    return data, trace


def copy_crop(fig):
    """Copy a figure crop into the published figure folder and point the record to it."""
    old = ROOT / fig["file"]
    new = CROPS / old.name
    if not new.exists():
        with new.open("xb") as f:
            f.write(old.read_bytes())
        new.chmod(0o400)
    check(not new.is_symlink() and sha(new) == fig["sha256"], "published crop digest")
    fig["file"] = str(new.relative_to(ROOT))


def pack(archive, db, inventory, by_key, base):
    """Replay all page images, then write one page_ocr row per placement."""
    CROPS.mkdir(mode=0o700, parents=True, exist_ok=True)
    stats, tools, sources, bases = Counter(), Counter(), set(), Counter()
    with (archive / "lineage.jsonl").open("x") as ledger:
        for i, r in enumerate(inventory):
            data, trace = replay(r, base, by_key[r["image_sha256"]])
            print(encoded(trace), file=ledger)
            for fig in data["figures"]:
                copy_crop(fig)
            sources.update(trace["ocr_runs"].values())
            tools.update(trace["tools"])
            bases[data["base"]] += 1
            stats.update(
                images=1,
                figures=trace["n_figures"],
                tables=trace["tables"],
                irregular_table_markup=int(trace["irregular_table_markup"]),
                blank=int(trace["blank"]),
                extra_tools=bool(data["tool_calls"]),
                with_flags=bool(data["flags"]),
                with_edits=bool(data["changes"]),
                declared_uncertain=bool(trace["uncertainties"]),
                repaired=int(data["repaired"]),
            )
            if i % 400 == 399:
                print("replayed", i + 1, flush=True)
    with CAT.open() as f:
        placements = list(csv.DictReader(f, delimiter="\t"))
    check(
        len(placements) == PLACEMENTS
        and len({r["doc_id"] for r in placements}) == 230
        and set(by_key) == {r["image_sha256"] for r in placements},
        "placement coverage",
    )
    families = {}
    document_map = {d[0]: d[1:] for d in db.execute("SELECT doc_id, lang, family_id FROM documents")}
    with (archive / "page_ocr.jsonl").open("x") as records, (archive / "placements.jsonl").open("x") as traces:
        for page in placements:
            key = page["image_sha256"]
            data = load(by_key[key] / "pages" / (key + ".json"))
            for f in data["figures"]:
                copy_crop(f)
            out, index = export_page(page, data, ExactHeading())
            check(out["section_path"] == data["section_path"] and not index["inherited"], "heading decision")
            for k in ("width_px", "height_px", "page_num"):
                page[k] = int(page[k])
            page["lang"], page["family_id"] = document_map[page["doc_id"]]
            validate_page({**page, **out}, families)
            if page["printed_page"] and data["printed_page"]:
                stats["label_agree" if page["printed_page"] == data["printed_page"] else "label_differ"] += 1
            index.update(
                printed_catalog=page["printed_page"],
                printed_editor=data["printed_page"],
                editor_run=data["run_id"],
                relative_image=page["image_relpath"],
            )
            print(encoded(out), file=records)
            print(encoded(index), file=traces)
            stats["placements"] += 1
            db.execute(
                "INSERT INTO page_ocr VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    page["page_id"],
                    encoded(out["section_path"]),
                    out["content_md"],
                    encoded(out["layout_json"]),
                    encoded(out["figures"]),
                    VERSION,
                    MODEL,
                    data["source_ocr_sha256"],
                    data["updated_at"],
                ),
            )
    summary = {
        "counts": dict(stats),
        "base": dict(bases),
        "tool_calls": dict(tools),
        "ocr_manifests": {i: sha(run_path(i) / "manifest.json") for i in sorted(sources)},
    }
    print(summary["counts"], summary["tool_calls"])
    write(archive / "summary.json", summary)


def main():
    os.umask(0o077)
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    base = (AREA / "sources").resolve()
    files, index = merged_pages(base)
    inventory = load(provenance(base, manifest(base), "inventory.json"))
    check(len(index) == len(inventory) == UNIQUE_IMAGES, "pages still missing from S4")
    check(not (AREA / "publication").exists(), "publication already sealed")
    for line in SPECIFICATION.read_text().splitlines():
        h, f = line.split(maxsplit=1)
        check(sha(ROOT / f) == h, "method file changed: " + f)
    for name in ("documents.tsv", "pages.tsv", "families.tsv"):
        check(sha(catalog(name)) == load(CATALOG / "manifest.json")["outputs"]["build/corpus/" + name]["sha256"], "catalog " + name)
    src = BACKUP if BACKUP.exists() else DB
    check(sha(src) == load(CATALOG / "manifest.json")["outputs"]["build/corpus/corpus.sqlite"]["sha256"], "database")
    inputs = [*files, SPECIFICATION, Path(__file__), CAT, CATALOG / "manifest.json", src, base / "manifest.json",
              ROOT / "step1/s5_corpus_structure/export_markdown.py", ROOT / "step1/s5_corpus_structure/lib/records.py", MODELS]
    with run("astra-publication", inputs, {"edition": VERSION, "placements": PLACEMENTS}, {"id": MODEL, "effort": EFFORT}) as archive:
        path = archive / "corpus.sqlite"
        shutil.copyfile(src, path)
        with closing(sqlite3.connect(path)) as db:
            check_db(db, 0)
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                pack(archive, db, inventory, index, base)
                check_db(db, PLACEMENTS)
        path.chmod(0o400)
        write(
            archive / "publication.json",
            {
                "catalog_sha256": sha(src),
                "database_sha256": sha(path),
                "jsonl_sha256": sha(archive / "page_ocr.jsonl"),
                "edition": VERSION,
            },
        )
    (AREA / "publication").symlink_to(os.path.relpath(archive, AREA), target_is_directory=True)


if __name__ == "__main__":
    main()
