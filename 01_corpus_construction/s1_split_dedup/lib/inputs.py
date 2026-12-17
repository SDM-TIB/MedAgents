"""Build a relocatable four-table catalog from local PDFs or an existing catalog."""

from __future__ import annotations

import hashlib
import io
import re
import shutil
import sqlite3
import struct
from collections import defaultdict
from collections.abc import Mapping
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf as pdf
from PIL import Image

SCHEMA = Path(__file__).resolve().parents[1] / "s5_corpus_structure/schema.sql"
WIDTH = 1100


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def words(page):
    """Native stream order, with displayed page rotation and coordinates scaled to 1000."""
    size = [page.rect.width, page.rect.height] * 2
    rotation = page.rotation_matrix
    result = []
    for token in page.get_text("words", sort=False):
        box = pdf.Rect(*token[:4]) * rotation
        norm = [round(x * 1000 / u, 2) for x, u in zip(box, size, strict=True)]
        result.append([*norm, *token[4:]])
    return result


@contextmanager
def read_only(path: Path):
    """Read a stationary SQLite snapshot without creating journal files at the source."""
    path = path.resolve(strict=True)
    for suffix in ("-wal", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("Provide a closed, checkpointed SQLite catalog")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        yield db


def _check(db):
    if (
        db.execute("PRAGMA foreign_key_check").fetchone()
        or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
    ):
        raise ValueError("Broken catalog integrity")
    if not db.execute("SELECT 1 FROM documents LIMIT 1").fetchone():
        raise ValueError("No PDF documents")
    for query in (
        """SELECT 1 FROM families f LEFT JOIN documents d USING(family_id)
           GROUP BY f.family_id HAVING f.doc_count != count(d.doc_id) OR f.page_count != sum(d.page_count)""",
        """SELECT 1 FROM documents d LEFT JOIN pages p USING(doc_id)
           GROUP BY d.doc_id HAVING d.page_count != count(p.page_id) OR d.page_count != max(p.page_num)
           OR d.page_count != d.source_page_end - d.source_page_start + 1""",
        """SELECT 1 FROM pages p JOIN documents d USING(doc_id)
           WHERE p.source_sha256 != d.source_sha256 OR p.source_page_num != d.source_page_start+p.page_num-1""",
    ):
        if db.execute(query).fetchone():
            raise ValueError("Inconsistent family, document or source page counts")


@contextmanager
def _build(work: Path):
    """Stage privately beside the destination. Never overwrite an existing workspace."""
    if work.is_symlink() or (work.exists() and (not work.is_dir() or any(work.iterdir()))):
        raise FileExistsError("Use a new or empty workspace")
    work.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work.parent, prefix=".catalog-") as name:
        stage = Path(name)
        (stage / "pdfs").mkdir()
        (stage / "images").mkdir()
        with closing(sqlite3.connect(stage / "catalog.sqlite")) as db, db:
            db.executescript(SCHEMA.read_text(encoding="utf-8"))
            yield stage, db
            _check(db)
        stage.rename(work)


def _copy(source: Path, target: Path, digest: str):
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid SHA-256")
    if not target.exists():
        shutil.copyfile(source, target)
    if sha(target) != digest or sha(source) != digest:
        raise ValueError(f"File checksum mismatch for {target.name}")


def _render(stage, page):
    # WebP caps either dimension at 16,383 pixels, including very tall foldouts.
    scale = min(WIDTH / page.rect.width, 16_383 / page.rect.height)
    pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), colorspace=pdf.csRGB, alpha=False, annots=True)
    samples = pix.samples
    size = (pix.width, pix.height)
    rgb = hashlib.sha256(struct.pack(">II", *size))
    rgb.update(samples)
    data = io.BytesIO()
    with Image.frombytes("RGB", size, samples) as image:
        image.save(data, format="WEBP", lossless=True, method=4)
    key = hashlib.sha256(data.getbuffer()).hexdigest()
    filename = f"images/{key}.webp"
    if not (stage / filename).exists():
        with (stage / filename).open("xb") as f:
            f.write(data.getbuffer())
    return key, rgb.hexdigest(), *size, filename


def prepare(pdfs: Path, work: Path, family_map: Mapping[str, str] | None = None) -> Path:
    """Recursively ingest local PDFs. Assign families by relative POSIX path or PDF SHA-256.

    Byte-identical files share one document. By default each distinct PDF starts a family.
    The schema uses 'mixed' as a placeholder for unclassified language. No printed page
    labels, titles or publication dates are inferred from filenames or PDF metadata.
    """
    if not pdfs.is_dir():
        raise NotADirectoryError(pdfs)
    mapping = family_map or {}
    files = defaultdict(list)
    for p in sorted(pdfs.rglob("*")):
        if p.suffix.lower() == ".pdf" and p.is_file():
            files[sha(p)].append(p)
    names = {p.relative_to(pdfs).as_posix() for group in files.values() for p in group}
    if set(mapping).difference(names, files):
        raise ValueError("Family map contains unknown PDFs")
    with _build(work) as (stage, db):
        families = defaultdict(list)
        for key, group in sorted(files.items()):
            keys = [key, *(p.relative_to(pdfs).as_posix() for p in group)]
            supplied = {mapping[name] for name in keys if name in mapping}
            if len(supplied) > 1 or any(not isinstance(s, str) or not s.strip() for s in supplied):
                raise ValueError("Invalid or conflicting family IDs for the same PDF")
            family = next(iter(supplied), key)
            dest = stage / f"pdfs/{key}.pdf"
            _copy(group[0], dest, key)
            with pdf.open(dest) as doc:
                if not doc.is_pdf or doc.needs_pass or not len(doc):
                    raise ValueError("Expected a readable PDF with at least one page")
                families[family].append((key, len(doc)))
        for family, members in sorted(families.items()):
            supplied = family in mapping.values()
            db.execute(
                "INSERT INTO families VALUES(?,?,?,?,?,?)",
                (
                    family,
                    family,
                    "map" if supplied else "document",
                    len(members),
                    sum(n for _, n in members),
                    "User-supplied grouping" if supplied else "One distinct PDF, no related works inferred",
                ),
            )
            for key, count in members:
                path = f"pdfs/{key}.pdf"
                db.execute(
                    """INSERT INTO documents(doc_id,family_id,type,doc_role,lang,page_count,
                            source_sha256,source_page_start,source_page_end,is_split,pdf_relpath,duplicate_source_count)
                            VALUES(?,?,'other','main','mixed',?,?,1,?,0,?,?)""",
                    (key, family, count, key, count, path, len(files[key]) - 1),
                )
                with pdf.open(stage / path) as doc:
                    for n, page in enumerate(doc, 1):
                        pid = f"{key}_p{n:04d}"
                        db.execute(
                            """INSERT INTO pages VALUES(?,?,?,NULL,?,?,?,?,?,?,?,?,'[]')""",
                            (pid, key, n, *_render(stage, page), key, n, pid),
                        )
    return work / "catalog.sqlite"


def _asset(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Expected a relative asset path without traversal")
    return root / path


def from_catalog(db: Path, source_root: Path, work: Path) -> Path:
    """Preserve catalog identities and lineage, copying only source assets and no OCR.

    PDF paths start beside the source database. Image paths start at source_root.
    In the new catalog, both start at work. Source PDFs may be canonical split files.
    """
    with read_only(db) as src, _build(work) as (stage, dst):
        tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"families", "documents", "pages", "page_ocr"}.issubset(tables):
            raise ValueError("Expected a four-table corpus catalog")
        for table in ("families", "documents", "pages"):
            columns = [r[1] for r in dst.execute(f"PRAGMA table_info({table})")]
            insert = f"INSERT INTO {table} VALUES({','.join(':' + k for k in columns)})"
            for record in src.execute(f"SELECT {','.join(columns)} FROM {table} ORDER BY 1"):
                r = dict(record)
                if table == "documents":
                    path = _asset(db.parent, r["pdf_relpath"])
                    key = r["doc_id"]
                    r["pdf_relpath"] = f"pdfs/{key}.pdf"
                    final = stage / r["pdf_relpath"]
                    _copy(path, final, key)
                    with pdf.open(final) as doc:
                        if not doc.is_pdf or doc.needs_pass or len(doc) != r["page_count"]:
                            raise ValueError("Unexpected PDF page count or encrypted PDF")
                elif table == "pages":
                    path = _asset(source_root, r["image_relpath"])
                    key = r["image_sha256"]
                    r["image_relpath"] = f"images/{key}.webp"
                    final = stage / r["image_relpath"]
                    _copy(path, final, key)
                    with Image.open(final) as image:
                        if image.format != "WEBP" or image.size != (r["width_px"], r["height_px"]):
                            raise ValueError("Unexpected page format or dimensions")
                dst.execute(insert, r)
    return work / "catalog.sqlite"
