"""Read-only access to the corpus database ``build/corpus/corpus.sqlite``.

Schema (presentation slide 5), four tables linked 1:n, 1:n, 1:1::

    families (family_id PK, label, basis)
    documents(doc_id PK = SHA-256 of the PDF, family_id FK, type, lang, year)
    pages    (page_id PK, doc_id FK, page_num, printed_page, image_sha256, size_px)
    page_ocr (page_id PK/FK, section_path JSON, content_md, layout_json JSON, figures JSON)

The slide fixes the logical fields but not how ``size_px`` (width and height)
and the image location are physically stored. This module therefore inspects
the columns that exist and accepts the following spellings:

* size: ``width_px`` + ``height_px`` | ``size_w`` + ``size_h`` | ``width`` + ``height``
  | one ``size_px`` column holding ``[w, h]``, ``"w,h"`` or ``"wxh"``
* image file: ``image_relpath`` (``step1/s5_corpus_structure/schema.sql``; relative to the repository
  root) | ``image_path`` (absolute, or relative to the repository root or the
  corpus directory) | otherwise ``image_path_template`` formatted with
  ``image_sha256``, ``page_id``, ``doc_id`` and ``page_num``.

``step1/s5_corpus_structure/schema.sql`` is the authoritative physical schema; the alternatives
above only keep synthetic test corpora small.

Page images are never modified. Identity of a delivered image is always
reported through ``image_sha256`` of the original file.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_IMAGE_TEMPLATES = (
    "images/{image_sha256}.webp",
    "images/{image_sha256}.png",
    "images/{image_sha256}.jpg",
    "images/{page_id}.webp",
    "images/{page_id}.png",
)

REQUIRED = {
    "families": {"family_id", "label"},
    "documents": {"doc_id", "family_id"},
    "pages": {"page_id", "doc_id", "page_num", "image_sha256"},
    "page_ocr": {"page_id", "content_md"},
}


class CorpusError(RuntimeError):
    pass


@dataclass
class Page:
    page_id: str
    doc_id: str
    page_num: int
    printed_page: str | None
    image_sha256: str | None
    width: int | None
    height: int | None
    family_id: str | None
    family_label: str | None
    doc_type: str | None
    lang: str | None
    year: int | None
    title: str | None = None
    issuer: str | None = None
    section_path: list = field(default_factory=list)
    content_md: str = ""
    layout: list = field(default_factory=list)
    figures: list = field(default_factory=list)
    image_path: Path | None = None

    def label(self) -> str:
        """Human-readable document label: title or family, with issuer, type, language and year."""
        name = self.title or self.family_label or self.family_id or self.doc_id[:12]
        meta = ", ".join(str(x) for x in (self.issuer, self.doc_type, self.lang, self.year) if x not in (None, ""))
        return name + (f" ({meta})" if meta else "")

    def header(self) -> str:
        parts = [f"page_id: {self.page_id}"]
        parts.append(f"document: {self.label()}")
        parts.append(f"doc_id: {self.doc_id}")
        sheet = f"sheet index in PDF: {self.page_num}"
        if self.printed_page not in (None, ""):
            sheet += f" | printed page number: {self.printed_page}"
        parts.append(sheet)
        if self.section_path:
            parts.append("section: " + " > ".join(str(s) for s in self.section_path))
        return "\n".join(parts)


DOCUMENT_COLUMNS = ("family_id", "type", "lang", "year", "title", "issuer")


def _json(value, default):
    if value in (None, ""):
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _parse_size(value) -> tuple[int | None, int | None]:
    if value in (None, ""):
        return None, None
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", "replace")
    numbers = re.findall(r"\d+", str(value))
    if len(numbers) >= 2:
        return int(numbers[0]), int(numbers[1])
    return None, None


class Corpus:
    def __init__(self, db_path: str | Path, image_path_template: str | None = None,
                 figures_dir: str | Path | None = None, repo_root: str | Path | None = None):
        self.db_path = Path(db_path).resolve()
        if not self.db_path.is_file():
            raise CorpusError(f"corpus database not found: {self.db_path}")
        self.corpus_dir = self.db_path.parent
        # build/corpus/corpus.sqlite -> repository root is two levels above the corpus directory.
        self.repo_root = Path(repo_root).resolve() if repo_root else self.corpus_dir.parent.parent
        self.image_path_template = image_path_template
        self.figures_dir = Path(figures_dir).resolve() if figures_dir else self.corpus_dir / "figures"
        self._conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._columns = {t: self._table_columns(t) for t in REQUIRED}
        for table, needed in REQUIRED.items():
            missing = needed - self._columns[table]
            if missing:
                raise CorpusError(f"table {table} lacks required columns {sorted(missing)}")

    def _table_columns(self, table: str) -> set[str]:
        rows = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        if not rows:
            raise CorpusError(f"corpus database lacks table {table}")
        return {row["name"] for row in rows}

    def close(self) -> None:
        self._conn.close()

    # -- lookups -----------------------------------------------------------
    def has_page(self, page_id: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM pages WHERE page_id = ?", (page_id,)).fetchone()
        return row is not None

    def page_count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]

    def get_page(self, page_id: str) -> Page | None:
        doc_cols = ", ".join(f"d.{c} AS d_{c}" for c in DOCUMENT_COLUMNS if c in self._columns["documents"])
        ocr_cols = ", ".join(f"o.{c} AS o_{c}" for c in ("section_path", "content_md", "layout_json", "figures")
                             if c in self._columns["page_ocr"])
        row = self._conn.execute(
            f"""SELECT p.*, {doc_cols}, f.label AS f_label, {ocr_cols}
               FROM pages p
               LEFT JOIN documents d ON d.doc_id = p.doc_id
               LEFT JOIN families f ON f.family_id = d.family_id
               LEFT JOIN page_ocr o ON o.page_id = p.page_id
               WHERE p.page_id = ?""",
            (page_id,),
        ).fetchone()
        if row is None:
            return None
        keys = set(row.keys())
        get = lambda k: row[k] if k in keys else None  # noqa: E731
        width = height = None
        for w_key, h_key in (("width_px", "height_px"), ("size_w", "size_h"), ("width", "height")):
            if w_key in keys and h_key in keys and row[w_key] is not None:
                width, height = int(row[w_key]), int(row[h_key])
                break
        if width is None and "size_px" in keys:
            width, height = _parse_size(row["size_px"])
        page = Page(
            page_id=row["page_id"],
            doc_id=row["doc_id"],
            page_num=int(row["page_num"]),
            printed_page=None if get("printed_page") is None else str(get("printed_page")),
            image_sha256=get("image_sha256"),
            width=width,
            height=height,
            family_id=get("d_family_id"),
            family_label=get("f_label"),
            doc_type=get("d_type"),
            lang=get("d_lang"),
            year=get("d_year"),
            title=get("d_title"),
            issuer=get("d_issuer"),
            section_path=_json(get("o_section_path"), []),
            content_md=get("o_content_md") or "",
            layout=_json(get("o_layout_json"), []),
            figures=_json(get("o_figures"), []),
        )
        page.image_path = self._image_path(page, get("image_relpath") or get("image_path"))
        return page

    def neighbors(self, page: Page, distance: int = 1) -> dict[str, list[str]]:
        """Page ids of the same document before and after ``page`` (nearest first)."""
        before = self._conn.execute(
            "SELECT page_id FROM pages WHERE doc_id = ? AND page_num < ? ORDER BY page_num DESC LIMIT ?",
            (page.doc_id, page.page_num, distance),
        ).fetchall()
        after = self._conn.execute(
            "SELECT page_id FROM pages WHERE doc_id = ? AND page_num > ? ORDER BY page_num ASC LIMIT ?",
            (page.doc_id, page.page_num, distance),
        ).fetchall()
        return {"before": [r[0] for r in before], "after": [r[0] for r in after]}

    def document_page_count(self, doc_id: str) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM pages WHERE doc_id = ?", (doc_id,)).fetchone()[0]

    # -- files ---------------------------------------------------------------
    def _image_path(self, page: Page, column_value) -> Path | None:
        candidates: list[Path] = []
        if column_value:
            p = Path(str(column_value))
            candidates += [p] if p.is_absolute() else [self.repo_root / p, self.corpus_dir / p]
        templates = [self.image_path_template] if self.image_path_template else list(DEFAULT_IMAGE_TEMPLATES)
        for template in templates:
            try:
                rel = template.format(image_sha256=page.image_sha256, page_id=page.page_id,
                                      doc_id=page.doc_id, page_num=page.page_num)
            except (KeyError, IndexError):
                continue
            p = Path(rel)
            candidates.append(p if p.is_absolute() else self.corpus_dir / p)
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        return None

    def figure_path(self, file_name: str) -> Path | None:
        """Resolve a ``figures[].file`` entry; refuses paths outside the figure directory."""
        base = self.figures_dir
        candidate = (base / file_name).resolve()
        if base in candidate.parents and candidate.is_file():
            return candidate
        return None
