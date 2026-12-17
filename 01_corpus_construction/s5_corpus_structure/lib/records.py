"""S5 · Shared helpers: locations, sealed run artifacts, database checks and page validation.

Every product of S4 and S5 is a sealed run folder under runs/. A later step reads an artifact
only through its manifest digest, so a changed file stops the build instead of entering the corpus.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path

from core.record import ROOT, sha
from core.vision import digest

CATALOG = ROOT / "build/corpus"
DB = CATALOG / "corpus.sqlite"          # the active edition that search and questions read
BACKUP = CATALOG / "catalog.sqlite"     # the empty catalog database from S1/S2 (pages without OCR)
MODELS = ROOT / "step1/models.json"
PLACEMENTS = 2415                       # page placements in 230 documents
UNIQUE_IMAGES = 2392                    # distinct page images


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def load(path):
    return json.loads(Path(path).read_bytes())


def encoded(value):
    """Canonical JSON for database cells and ledgers."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def run_path(identity):
    check(re.fullmatch(r"[a-zA-Z0-9._-]{8,100}", identity), "invalid run id")
    return ROOT / "runs" / identity


@lru_cache(maxsize=128)
def manifest(folder):
    record = load(folder / "manifest.json")
    check(record["run_id"] == folder.name, "run identity")
    return record


def provenance(folder, record, name):
    """Return an artifact path only if its bytes match the run manifest."""
    file = folder / name
    check(sha(file) == record["outputs_sha256"][name], f"changed run artifact {name}")
    return file


@lru_cache(maxsize=64)
def ocr_digests(folder):
    """Digest of every raw OCR record of one S3 reader run, by page image."""
    path = provenance(folder, manifest(folder), "raw.jsonl")
    records = {}
    with path.open() as f:
        for line in f:
            src = json.loads(line)
            key = src["image_sha256"]
            check(key not in records, "duplicate OCR row")
            records[key] = digest(src)
    return records


def rectangular(box, size):
    check(isinstance(box, list) and len(box) == 4 and all(type(v) is int for v in box), "non-integer box")
    check(0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1], "out-of-bounds box")


def check_db(conn, expected):
    """Integrity, foreign keys, the four tables and the expected number of page_ocr rows."""
    check(conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "integrity check")
    check(not conn.execute("PRAGMA foreign_key_check").fetchall(), "foreign keys")
    check(
        {x[0] for x in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        == {"families", "documents", "pages", "page_ocr"},
        "four tables",
    )
    check(conn.execute("SELECT COUNT(*) FROM pages JOIN page_ocr USING(page_id)").fetchone()[0] == expected, "join")
    check(conn.execute("SELECT COUNT(*) FROM page_ocr").fetchone()[0] == expected, "placements")


class _Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.complete = 0
        self.malformed = False

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "table":
            if self.depth:
                self.malformed = True
            self.depth += 1

    def handle_endtag(self, tag):
        if tag.lower() == "table":
            if self.depth == 1:
                self.complete += 1
            elif not self.depth:
                self.malformed = True
            self.depth = max(0, self.depth - 1)


def table_counts(content):
    """Number of complete HTML tables in a page text and whether the markup is irregular."""
    parser = _Tables()
    parser.feed(content)
    parser.close()
    return parser.complete, parser.malformed or parser.depth != 0


def _asset(name):
    path = Path(name)
    check(path.parts and not path.is_absolute() and ".." not in path.parts, "unsafe image path")
    absolute = (ROOT / path).resolve()
    allowed = ("data/images", "build/figures", "build/corpus")
    check(any(absolute.is_relative_to((ROOT / p).resolve()) for p in allowed), "image outside corpus")
    check(absolute.suffix.lower() in (".webp", ".png", ".jpg", ".jpeg"), "unsupported image extension")
    return sha(absolute)


def validate_page(page, family_for_image):
    """Checks every published page row must pass before it enters the database."""
    check(page["lang"] in {"de", "mixed", "en"}, "unsupported catalog language")
    check(page["content_md"] is not None, "page text missing")
    for key in ("section_path", "figures", "layout_json"):
        value = json.loads(page[key]) if isinstance(page[key], str) else page[key]
        check(isinstance(value, list), f"invalid {key}")
        page = {**page, key: value}
    check(all(isinstance(part, str) for part in page["section_path"]), "invalid section path")
    check(_asset(page["image_relpath"]) == page["image_sha256"], "page image SHA-256")
    check(family_for_image.setdefault(page["image_sha256"], page["family_id"]) == page["family_id"],
          "an image appears in different families")
    for item in page["layout_json"] + page["figures"]:
        box = item["box"]
        check(isinstance(box, list) and len(box) == 4 and all(type(x) is int for x in box), "invalid box")
        check(0 <= box[0] < box[2] <= int(page["width_px"]) and 0 <= box[1] < box[3] <= int(page["height_px"]),
              "box outside image")
    for fig in page["figures"]:
        check(fig.get("sha256", _asset(fig["file"])) == _asset(fig["file"]), "crop SHA-256")
