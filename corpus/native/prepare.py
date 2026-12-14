"""Bind single-page PDF objects, word coordinates, page images and three existing OCRs."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv, json, os

import pymupdf as fitz
from corpus.compare.sample import SLIDE, example
from corpus.pipeline.split_dedup import deterministic_split_pdf_bytes, render_page_rgb_hash
from corpus.pipeline.blocks import CHANNELS
from infra.record import ROOT, run, sha, write

AREA = ROOT / "build/astra-native-v1"
CAT = ROOT / "corpus/pages.tsv"
ORIGINALS = ROOT / "data/original-pdfs"


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def extract_words(page):
    """Keep input stream order. Display coordinates use the actual PDF page rotation."""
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
    with fitz.open(stream=payload, filetype="pdf") as out:
        return (
            len(out) == 1
            and render_page_rgb_hash(out[0])[0] == row["rendered_sha256"]
            and extract_words(out[0]) == words
        )


def prune_tree(original, page):
    """Preserve inherited resources on pages whose display changes under object rewriting."""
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
                        any(c == "\ufffd" or 0xE000 <= ord(c) <= 0xF8FF for c in w[4]) for w in words
                    ),
                }
            )
    return result


def main():
    os.umask(0o077)
    AREA.mkdir(exist_ok=True, parents=True)
    check(not (AREA / "sources").exists(), "Existing inventory")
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
    check(len(unique) == 2392, "wrong corpus")
    inputs = [
        CAT,
        Path(__file__),
        ROOT / "corpus/compare/sample.py",
        SLIDE,
        ROOT / "corpus/pipeline/split_dedup.py",
        ROOT / "corpus/pipeline/blocks.py",
        ROOT / "protocols/P1.sha256",
        ROOT / "uv.lock",
    ]
    with run(
        "astra-sources",
        inputs,
        {
            "scope": "all unique page images",
            "pymupdf": fitz.VersionBind,
            "display_scale": 1000,
            "text_order": "original",
            "pixel_check_width": 1100,
        },
    ) as folder:
        (folder / "schema.txt").write_text(example())
        output = folder / "packets"
        output.mkdir()
        catalog = []
        # Per-process PDF handles. Retrieval and model inference do not run in this step.
        from concurrent.futures import as_completed

        failures = []
        with ProcessPoolExecutor(5) as pool, (folder / "done.jsonl").open("x") as stream:
            tasks = {
                pool.submit(split, (output, k, v)): k
                for k, v in sorted(by_pdf.items(), key=lambda kv: -len(kv[1]))
            }
            for f in as_completed(tasks):
                try:
                    rows = f.result()
                    catalog.extend(rows)
                    print(
                        json.dumps({"document": tasks[f], "pages": len(rows), "completed": len(catalog)}),
                        file=stream,
                        flush=True,
                    )
                except Exception as exc:
                    failures.append([tasks[f], repr(exc)])
                    print(tasks[f][:10], repr(exc), flush=True)
        write(folder / "errors.json", failures)
        check(not failures and len(catalog) == len(unique), "source packet failure")
        catalog.sort(key=lambda r: r["page_id"])
        write(folder / "inventory.json", catalog)
        stats = {
            "images": len(catalog),
            "placements": sum(1 for _ in CAT.open()) - 1,
            "pdf_files": len(by_pdf),
            "with_words": sum(r["word_count"] > 0 for r in catalog),
            "at_least_100_words": sum(r["word_count"] >= 100 for r in catalog),
            "total_words": sum(r["word_count"] for r in catalog),
            "max_words": max(r["word_count"] for r in catalog),
            "contains_replacement_or_pua": sum(r["bad_encoding_words"] > 0 for r in catalog),
            "rotation": dict(Counter(r["rotation"] for r in catalog)),
            "method": dict(Counter(r["method"] for r in catalog)),
        }
        write(folder / "coverage.json", stats)
        print(stats)
    (AREA / "sources").symlink_to(os.path.relpath(folder, AREA), target_is_directory=True)


if __name__ == "__main__":
    main()
