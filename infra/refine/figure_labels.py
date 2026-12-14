"""Index selectable text inside existing figure boxes without interpreting the image."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import groupby
from pathlib import Path

from agent.harness import config
from eval.core import ROOT, require, sha, write, write_rows
from infra.record import run

METHOD = ROOT / "protocols/P6-figures.md"
PDFS = ROOT / "build/corpus/pdfs"


def boxes(path):
    sql = """SELECT page_id, doc_id, page_num, image_sha256, width_px, height_px, figures
             FROM pages JOIN page_ocr USING(page_id) ORDER BY doc_id, page_num"""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(sql):
            figures = json.loads(row["figures"] or "[]")
            if figures:
                yield {**row, "figures": figures}


def region_text(page, box, width, height):
    import pymupdf

    x, y, right, bottom = box
    require(0 <= x < right <= width and 0 <= y < bottom <= height, "Invalid source rectangle")
    rect = page.rect
    scale_x, scale_y = rect.width / width, rect.height / height
    require(abs(scale_x / scale_y - 1) < 0.01, "Inconsistent image and PDF page dimensions")
    displayed = pymupdf.Rect(x * scale_x, y * scale_y, right * scale_x, bottom * scale_y)
    clip = displayed * page.derotation_matrix
    return page.get_text("text", clip=clip, sort=False).strip()


def source(doc_id):
    require(re.fullmatch(r"[a-f0-9]{64}", doc_id), "Invalid document ID")
    path = PDFS / (doc_id + ".pdf")
    require(not path.is_symlink() and sha(path) == doc_id, "Changed PDF")
    return path


def extract(records, pdfs):
    import pymupdf

    for doc_id, pages in groupby(records, lambda r: r["doc_id"]):
        with pymupdf.open(pdfs[doc_id]) as document:
            for row in pages:
                sheet = row["page_num"]
                require(1 <= sheet <= len(document), "Unexpected sheet index")
                page = document[sheet - 1]
                for i, figure in enumerate(row["figures"], 1):
                    box = figure["box"]
                    yield {
                        "page_id": row["page_id"],
                        "image_sha256": row["image_sha256"],
                        "figure": i,
                        "box": box,
                        "crop_status": figure["crop_status"],
                        "text": region_text(page, box, row["width_px"], row["height_px"]),
                    }


def main():
    import pymupdf

    records = list(boxes(config.DEFAULT_CORPUS))
    pdfs = {doc: source(doc) for doc in sorted({r["doc_id"] for r in records})}
    files = [Path(__file__), METHOD, config.DEFAULT_CORPUS, *pdfs.values()]
    params = {"engine": pymupdf.version, "pages": len(records), "pdfs": len(pdfs), "scope": "corpus"}
    with run("refine-figure-labels", files, params) as folder:
        result = list(extract(records, pdfs))
        require(len(result) == sum(len(r["figures"]) for r in records), "Incomplete extraction")
        counts = Counter(("with_text" if r["text"] else "empty") for r in result)
        counts["partial_boxes"] = sum(r["crop_status"] == "partial" for r in result)
        write_rows(folder / "labels.jsonl", result)
        write(folder / "counts.json", counts)
        print(params, counts)


if __name__ == "__main__":
    os.umask(0o077)
    main()
