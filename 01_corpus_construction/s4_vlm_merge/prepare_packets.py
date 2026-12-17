"""S4 · Step 1 of 2 · Prepare one evidence packet per unique page image.

Input:  step1/s1_split_dedup/pages.tsv, data/original-pdfs/<sha256>.pdf, data/images, build/ocr/<reader>/
Output: runs/<id>-astra-sources-*/ with packets/<image_sha256>/page.pdf and words.json,
        inventory.json (2,392 rows), coverage.json, schema.txt; linked as build/astra-native-v1/sources
Run:    python -m step1.s4_vlm_merge.prepare_packets

For every unique page image the packet holds:

  page.pdf    the original PDF page as a one-page PDF. It must render to the same pixels as the
              catalogued page and yield the same words, otherwise a stricter split method is tried.
  words.json  the embedded PDF words in their original stream order, with boxes in display
              coordinates scaled to 0..1000 (the page rotation is applied).

The inventory also records the SHA-256 of the three OCR readings of S3. No model is called here.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pymupdf as fitz

from core.paths import catalog
from core.record import ROOT, run, sha, write
from step1.s1_split_dedup.lib.reconstruct import deterministic_split_pdf_bytes, render_page_rgb_hash
from step1.s3_ocr_three_readers.lib.blocks import CHANNELS

HERE = Path(__file__).resolve().parent
AREA = ROOT / "build/astra-native-v1"
CAT = catalog("pages.tsv")
ORIGINALS = ROOT / "data/original-pdfs"
SCHEMA_EXAMPLE = HERE / "schema_example.txt"
UNIQUE_IMAGES = 2392


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def extract_words(page):
    """Keep the input stream order. Display coordinates use the actual PDF page rotation."""
    rect = page.rect
    rotation = page.rotation_matrix
    size = [rect.width, rect.height] * 2
    records = []
    for w in page.get_text("words", sort=False):
        box = fitz.Rect(*w[:4]) * rotation
        norm = [round(x * 1000 / u, 2) for x, u in zip(tuple(box), size, strict=True)]
        records.append([*norm, w[4], *w[5:]])
    return records


def verify_pdf(payload, row, words):
    """A one-page PDF is accepted only if it renders to the catalogued pixels and yields the same words."""
    with fitz.open(stream=payload, filetype="pdf") as out:
        return (
            len(out) == 1
            and render_page_rgb_hash(out[0])[0] == row["rendered_sha256"]
            and extract_words(out[0]) == words
        )


def prune_tree(original, page):
    """Last resort: keep inherited resources on pages whose display changes under object rewriting."""
    with fitz.open(original) as doc:
        current = doc[page].xref
        root = doc.pdf_catalog()
        top = int(doc.xref_get_key(root, "Pages")[1].split()[0])
        for k in doc.xref_get_keys(root):
            if k not in ("Type", "Pages", "OCProperties", "OutputIntents", "Version"):
                doc.xref_set_key(root, k, "null")
        seen = set()
        while current != top:
            check(current not in seen, "cyclic page tree")
            seen.add(current)
            parent = int(doc.xref_get_key(current, "Parent")[1].split()[0])
            doc.xref_set_key(parent, "Kids", f"[{current} 0 R]")
            doc.xref_set_key(parent, "Count", "1")
            current = parent
        result = doc.tobytes(garbage=1, clean=False, no_new_id=True)
    with fitz.open(stream=result, filetype="pdf") as out:
        check(
            sum(out.xref_get_key(n, "Type")[1] == "/Page" for n in range(1, out.xref_length())) == 1,
            "unreachable extra page",
        )
    return result


def split(args):
    """Write the packets of all unique pages of one source PDF."""
    folder, source, rows = args
    original = ORIGINALS / (source + ".pdf")
    check(sha(original) == source, "source PDF digest")
    result = []
    with fitz.open(original) as doc:
        for r in rows:
            key = r["image_sha256"]
            check(sha(ROOT / r["image_relpath"]) == key, "original page image")
            i = int(r["source_page_num"]) - 1
            page = doc[i]
            words = extract_words(page)
            dest = folder / key
            dest.mkdir()
            # Three split methods, from the simplest to the most conservative.
            method = "insert_pdf"
            with fitz.open() as one:
                one.insert_pdf(doc, from_page=i, to_page=i, links=False, annots=True)
                payload = one.tobytes(garbage=3, clean=False, no_new_id=True)
            if not verify_pdf(payload, r, words):
                method = "select"
                payload = deterministic_split_pdf_bytes(original, i + 1, i + 1)
                if not verify_pdf(payload, r, words):
                    method = "prune_tree"
                    payload = prune_tree(original, i)
                check(verify_pdf(payload, r, words), "one-page PDF differs from source " + key)
            (dest / "page.pdf").write_bytes(payload)
            write(dest / "words.json", words)
            ocr = {ch: sha(ROOT / "build/ocr" / ch / (key + ".json")) for ch in CHANNELS.values()}
            result.append(
                {
                    **r,
                    "inputs": ocr,
                    "page_pdf_sha256": sha(dest / "page.pdf"),
                    "words_sha256": sha(dest / "words.json"),
                    "word_count": len(words),
                    "rotation": page.rotation,
                    "method": method,
                    "bad_encoding_words": sum(
                        any(c == "�" or 0xE000 <= ord(c) <= 0xF8FF for c in w[4]) for w in words
                    ),
                }
            )
    return result


def main():
    os.umask(0o077)
    AREA.mkdir(exist_ok=True, parents=True)
    check(not (AREA / "sources").exists(), "existing inventory; choose a new area")
    by_pdf = defaultdict(list)
    unique = {}
    with CAT.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = row["image_sha256"]
            if key in unique:
                check(unique[key]["rendered_sha256"] == row["rendered_sha256"], "different rendered images")
            else:
                unique[key] = row
                by_pdf[row["source_sha256"]].append(row)
    check(len(unique) == UNIQUE_IMAGES, "wrong corpus")
    inputs = [
        CAT,
        Path(__file__),
        SCHEMA_EXAMPLE,
        ROOT / "step1/s1_split_dedup/lib/reconstruct.py",
        ROOT / "step1/s3_ocr_three_readers/lib/blocks.py",
        ROOT / "uv.lock",
    ]
    params = {
        "scope": "all unique page images",
        "pymupdf": fitz.VersionBind,
        "display_scale": 1000,
        "text_order": "original",
        "pixel_check_width": 1100,
    }
    with run("astra-sources", inputs, params) as folder:
        (folder / "schema.txt").write_text(SCHEMA_EXAMPLE.read_text())
        output = folder / "packets"
        output.mkdir()
        catalog_rows, failures = [], []
        with ProcessPoolExecutor() as pool, (folder / "done.jsonl").open("x") as stream:
            tasks = {pool.submit(split, (output, k, v)): k for k, v in sorted(by_pdf.items())}
            for f in as_completed(tasks):
                try:
                    rows = f.result()
                    catalog_rows.extend(rows)
                    print(json.dumps({"document": tasks[f], "pages": len(rows)}), file=stream, flush=True)
                except Exception as exc:  # recorded, then the run fails below
                    failures.append([tasks[f], repr(exc)])
        write(folder / "errors.json", failures)
        check(not failures and len(catalog_rows) == len(unique), "source packet failure")
        catalog_rows.sort(key=lambda r: r["page_id"])
        write(folder / "inventory.json", catalog_rows)
        stats = {
            "images": len(catalog_rows),
            "placements": sum(1 for _ in CAT.open()) - 1,
            "pdf_files": len(by_pdf),
            "with_words": sum(r["word_count"] > 0 for r in catalog_rows),
            "total_words": sum(r["word_count"] for r in catalog_rows),
            "contains_replacement_or_pua": sum(r["bad_encoding_words"] > 0 for r in catalog_rows),
            "rotation": dict(Counter(r["rotation"] for r in catalog_rows)),
            "method": dict(Counter(r["method"] for r in catalog_rows)),
        }
        write(folder / "coverage.json", stats)
        print(stats)
    (AREA / "sources").symlink_to(os.path.relpath(folder, AREA), target_is_directory=True)


if __name__ == "__main__":
    main()
