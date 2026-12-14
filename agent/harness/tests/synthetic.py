"""Synthetic, benign test corpus. Entirely invented; contains no guideline content.

The corpus describes a fictional condition ("Lumen syndrome") of a fictional
society. It exists to exercise the harness: text search, page reading,
neighbours, native page images and zoom crops. Two facts are deliberately
present only in a page image and not in its OCR text, so a test can tell
whether an image really reached the model:

* page 3, table: the review interval for tier "Amber" (the cell shows 47 days)
* page 3, small print at the bottom: the registry code word (KESTREL-7)

    python -m agent.harness.tests.synthetic build/harness-fixture
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from agent.harness import config

SCHEMA = config.REPO_ROOT / "corpus" / "schema.sql"
FALLBACK_SCHEMA = """
CREATE TABLE families (family_id TEXT PRIMARY KEY, label TEXT NOT NULL, basis TEXT NOT NULL,
  doc_count INTEGER NOT NULL, page_count INTEGER NOT NULL, rationale TEXT NOT NULL);
CREATE TABLE documents (doc_id TEXT PRIMARY KEY, family_id TEXT NOT NULL, type TEXT NOT NULL, doc_role TEXT NOT NULL,
  lang TEXT NOT NULL, year INTEGER, title TEXT, issuer TEXT, doi TEXT, page_count INTEGER NOT NULL,
  source_sha256 TEXT NOT NULL, source_page_start INTEGER NOT NULL, source_page_end INTEGER NOT NULL,
  is_split INTEGER NOT NULL, pdf_relpath TEXT NOT NULL, duplicate_source_count INTEGER NOT NULL DEFAULT 0);
CREATE TABLE pages (page_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, page_num INTEGER NOT NULL, printed_page TEXT,
  image_sha256 TEXT NOT NULL, rendered_sha256 TEXT NOT NULL, width_px INTEGER NOT NULL, height_px INTEGER NOT NULL,
  image_relpath TEXT NOT NULL, source_sha256 TEXT NOT NULL, source_page_num INTEGER NOT NULL,
  source_page_id TEXT NOT NULL UNIQUE, source_aliases_json TEXT NOT NULL DEFAULT '[]');
CREATE TABLE page_ocr (page_id TEXT PRIMARY KEY, section_path TEXT NOT NULL DEFAULT '[]', content_md TEXT NOT NULL,
  layout_json TEXT NOT NULL DEFAULT '[]', figures TEXT NOT NULL DEFAULT '[]', ocr_version TEXT, vlm_model TEXT,
  source_ocr_sha256 TEXT, updated_at TEXT);
"""

W, H = 1240, 1754
TABLE_BOX = [120, 420, 1120, 760]
FOOTNOTE_BOX = [120, 1640, 1120, 1700]

DOC_A = [
    (["1 Scope"], "# Synthetic test guideline on Lumen syndrome\n\nIssued by the fictional Zephyr Society for "
     "harness testing. Lumen syndrome is an invented condition. This document applies to adults with "
     "confirmed Lumen syndrome and has no medical meaning."),
    (["2 Assessment", "2.1 First visit"], "## 2.1 First visit\n\nAt the first visit the Zephyr score is recorded. "
     "A Zephyr score of 12 or more defines the high tier. Patients in the high tier receive the blue "
     "wristband. The grading of review intervals by tier is shown in Table 2 on the next page."),
    (["2 Assessment", "2.2 Review intervals"], "## 2.2 Review intervals\n\nTable 2 lists the review interval for "
     "each tier. [Table 2: the cell values are legible only in the page image.]\n\nSee the note at the bottom "
     "of the page for the registry code word."),
    (["3 Follow-up"], "## 3 Follow-up\n\nFollow-up visits take place in the Zephyr clinic. The recommended drink "
     "at follow-up is peppermint tea (Class I, Level C in the invented Zephyr grading)."),
]
DOC_B = [
    (["Information for patients"], "# Lumen syndrome: information for patients (synthetic)\n\nLumen syndrome is "
     "an invented condition used for software tests. People with Lumen syndrome wear a wristband so that "
     "clinic staff can recognise their tier."),
    (["Information for patients", "Questions"], "## Questions\n\nIf you lose your wristband, ask the Zephyr "
     "clinic desk for a new one. This leaflet has no medical meaning."),
]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _render(text: str, with_table: bool) -> Image.Image:
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    y = 120
    for line in text.replace("#", "").split("\n"):
        words, row = line.split(), ""
        for word in words:
            if draw.textlength(row + " " + word, font=_font(30)) > W - 240:
                draw.text((120, y), row, fill="black", font=_font(30))
                y += 42
                row = word
            else:
                row = (row + " " + word).strip()
        draw.text((120, y), row, fill="black", font=_font(30))
        y += 56
    if with_table:
        x0, y0, x1, y1 = TABLE_BOX
        rows = [("Tier", "Colour", "Review interval"), ("Low", "Green", "90 days"),
                ("Amber", "Amber", "47 days"), ("High", "Blue", "14 days")]
        fills = [None, (120, 190, 120), (255, 190, 60), (110, 150, 230)]
        row_h = (y1 - y0) // len(rows)
        cols = [x0, x0 + 300, x0 + 600, x1]
        draw.text((x0, y0 - 50), "Table 2. Review interval by tier", fill="black", font=_font(30))
        for r, row in enumerate(rows):
            top = y0 + r * row_h
            for c, cell in enumerate(row):
                box = [cols[c], top, cols[c + 1], top + row_h]
                draw.rectangle(box, outline="black", width=2, fill=fills[r] if c == 1 and fills[r] else None)
                draw.text((cols[c] + 16, top + 24), cell, fill="black", font=_font(30))
        draw.text((FOOTNOTE_BOX[0], FOOTNOTE_BOX[1] + 14), "Note: registry code word KESTREL-7.",
                  fill=(60, 60, 60), font=_font(15))
    return image


def build(target: str | Path) -> dict:
    """Create ``<target>/corpus.sqlite`` and page images. Returns paths and the page ids."""
    target = Path(target).resolve()
    images_dir = target / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    db = target / "corpus.sqlite"
    if db.exists():
        db.unlink()
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA.read_text() if SCHEMA.is_file() else FALLBACK_SCHEMA)
    conn.execute("INSERT INTO families VALUES (?,?,?,?,?,?)",
                 ("fam-synthetic-lumen", "Zephyr Society: Lumen syndrome (synthetic)", "manual", 2, 6,
                  "synthetic harness fixture"))
    page_ids: dict[str, list[str]] = {}
    for key, pages, doc_type, title in (("guideline", DOC_A, "guideline", "Synthetic test guideline on Lumen syndrome"),
                                        ("patient", DOC_B, "patient", "Lumen syndrome: information for patients")):
        doc_id = hashlib.sha256(f"synthetic-{key}".encode()).hexdigest()
        conn.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (doc_id, "fam-synthetic-lumen", doc_type, "main", "en", 2026, title, "Zephyr Society (fictional)",
                      None, len(pages), doc_id, 1, len(pages), 0, f"synthetic/{key}.pdf", 0))
        page_ids[key] = []
        for num, (section, text) in enumerate(pages, 1):
            with_table = key == "guideline" and num == 3
            image = _render(text, with_table)
            tmp = images_dir / "tmp.webp"
            image.save(tmp, format="WEBP", lossless=True)
            sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
            final = images_dir / f"{sha}.webp"
            os.replace(tmp, final)
            page_id = f"{doc_id}:{num:04d}"
            page_ids[key].append(page_id)
            relpath = os.path.relpath(final, config.REPO_ROOT)
            conn.execute("INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (page_id, doc_id, num, str(num + 10), sha, sha, W, H, relpath, doc_id, num,
                          f"{doc_id}:src:{num:04d}", "[]"))
            layout = [{"type": "text", "box": [120, 120, 1120, 400]}]
            figures = []
            if with_table:
                layout += [{"type": "table", "box": TABLE_BOX}, {"type": "footnote", "box": FOOTNOTE_BOX}]
            conn.execute("INSERT INTO page_ocr (page_id, section_path, content_md, layout_json, figures, ocr_version) "
                         "VALUES (?,?,?,?,?,?)", (page_id, json.dumps(section), text, json.dumps(layout),
                                                  json.dumps(figures), "synthetic"))
    conn.commit()
    conn.close()
    questions = [
        {"question_id": "syn-text-1", "question": "Which Zephyr score defines the high tier in Lumen syndrome?",
         "audience": "expert", "language": "en", "reference_answer": "MUST-NOT-LEAK-12"},
        {"question_id": "syn-image-1", "question": "According to Table 2 of the Lumen syndrome test guideline, what "
         "is the review interval for the Amber tier, and what is the registry code word printed in the note "
         "at the bottom of that page?", "audience": "expert", "language": "en",
         "reference_answer": "MUST-NOT-LEAK-47-KESTREL"},
        {"question_id": "syn-gap-1", "question": "What dose of the invented drug Quorvex does the Lumen syndrome "
         "test guideline recommend?", "audience": "patient", "language": "en", "reference_answer": "MUST-NOT-LEAK-none"},
    ]
    bench = target / "dev_synthetic.jsonl"
    bench.write_text("".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8")
    retrieval = f"{sys.executable} {Path(__file__).with_name('fake_retrieval.py')} search --query {{query}} --k {{k}} --db {db}"
    return {"db": db, "benchmark": bench, "page_ids": page_ids, "retrieval_cmd": retrieval, "questions": questions}


if __name__ == "__main__":
    out = build(sys.argv[1] if len(sys.argv) > 1 else config.REPO_ROOT / "build" / "harness-fixture")
    print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in out.items() if k != "questions"}, indent=1))
