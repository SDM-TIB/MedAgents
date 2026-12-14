"""Shared helpers of the portable pipeline: digests, exclusive writes and sealed run folders."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import secrets
import struct
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pymupdf as pdf

from .inputs import WIDTH, sha

HERE = Path(__file__).resolve().parent
KEY = re.compile(r"[0-9a-f]{64}")


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(value) -> str:
    """Canonical JSON digest used for every recorded binding."""
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def encoded(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    """Create one record. An existing file is an error, never a silent overwrite."""
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")


def atomic(path: Path, content: bytes):
    """Publish complete bytes under a content-stable name. Differing existing bytes are an error."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
    try:
        os.link(f.name, path)
    except FileExistsError:
        if path.read_bytes() != content:
            raise
    finally:
        os.unlink(f.name)


def obj(text):
    """Parse one JSON object, tolerating a single Markdown fence around it."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"\A```(?:json)?\s*|\s*```\Z", "", text, flags=re.I)
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("expected one object")
    return result


def rectangular(box, size):
    check(isinstance(box, list) and len(box) == 4 and all(type(v) is int for v in box), "non-integer box")
    check(0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1], "out-of-bounds box")


def rendered(page) -> str:
    """The catalog's pixel digest of a PDF page (same rendering as inputs.prepare)."""
    scale = min(WIDTH / page.rect.width, 16_383 / page.rect.height)
    pix = page.get_pixmap(matrix=pdf.Matrix(scale, scale), colorspace=pdf.csRGB, alpha=False, annots=True)
    h = hashlib.sha256(struct.pack(">II", pix.width, pix.height))
    h.update(pix.samples)
    return h.hexdigest()


def asset(work: Path, relative: str) -> Path:
    """A regular file inside the workspace, addressed by a relative path without traversal."""
    path = Path(relative)
    check(not path.is_absolute() and ".." not in path.parts, "asset path leaves the workspace")
    file = work / path
    check(file.is_file() and not file.is_symlink(), "missing workspace asset " + relative)
    return file


def check_db(db, expected):
    check(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "integrity check")
    check(not db.execute("PRAGMA foreign_key_check").fetchall(), "foreign keys")
    tables = {x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    check(tables == {"families", "documents", "pages", "page_ocr"}, "four tables")
    joined = db.execute("SELECT COUNT(*) FROM pages JOIN page_ocr USING(page_id)").fetchone()[0]
    check(joined == db.execute("SELECT COUNT(*) FROM page_ocr").fetchone()[0] == expected, "placements")


def page_row(db, page_id):
    """One exported placement exactly as stored, with its three JSON columns decoded."""
    row = db.execute(
        "SELECT page_id,section_path,content_md,layout_json,figures FROM page_ocr WHERE page_id=?",
        (page_id,),
    ).fetchone()
    check(row is not None, "missing placement " + page_id)
    record = dict(
        zip(("page_id", "section_path", "content_md", "layout_json", "figures"), row, strict=True)
    )
    for field in ("section_path", "layout_json", "figures"):
        record[field] = json.loads(record[field])
    return record


def versions():
    found = {}
    for name in ("pymupdf", "pillow", "beautifulsoup4", "markdownify"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def specification(names):
    """Digest of the prompt and program files that determine one stage."""
    return digest({name: sha(HERE / name) for name in sorted(names)})


def registry(folder: Path):
    """Output digests of a sealed run, or None for a run that never wrote its manifest."""
    path = folder / "manifest.json"
    return load(path)["outputs_sha256"] if path.exists() else None


def receipt(folder: Path, sealed, name: str) -> Path:
    file = folder / name
    check(file.is_file() and not file.is_symlink(), "missing run artifact " + name)
    if sealed is not None:
        check(sha(file) == sealed.get(name), "changed run artifact " + name)
    return file


@contextmanager
def run(root: Path, tag: str, inputs, params, identity, programs=()):
    """One immutable folder per invocation with start.json and a manifest of all outputs."""
    check(tag.replace("-", "").isalnum(), "run tag")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + tag + "-" + secrets.token_hex(5)
    folder = root / name
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    started = time.monotonic()
    meta = dict(
        version="portable-1",
        run_id=name,
        started=now(),
        platform=" ".join((platform.system(), platform.release(), platform.machine())),
        python=platform.python_version(),
        packages=versions(),
        models=identity,
        parameters=params,
        inputs_sha256={str(k): sha(v) for k, v in sorted(inputs.items())},
        programs_sha256={p: sha(HERE / p) for p in sorted(programs)},
        abort=None,
    )
    write(folder / "start.json", meta)
    try:
        yield folder
    except BaseException as exc:
        meta["abort"] = type(exc).__name__
        raise
    finally:
        meta.update(
            finished=now(),
            seconds=time.monotonic() - started,
            outputs_sha256={
                str(x.relative_to(folder)): sha(x)
                for x in sorted(folder.rglob("*"))
                if x.is_file() and not x.is_symlink()
            },
        )
        write(folder / "manifest.json", meta)


def prior(root: Path, identity, params, accepted):
    """Index accepted items of earlier compatible runs. Refuse mixed settings and duplicates.

    accepted(folder, sealed, row) returns the item key of a verified outcome row or None.
    """
    index, seals = {}, {}
    for folder in sorted(p for p in root.glob("*") if p.is_dir() and not p.name.startswith(".")):
        check((folder / "start.json").is_file(), f"run {folder.name} has no start record")
        start = load(folder / "start.json")
        check(
            start["models"] == identity and all(start["parameters"].get(k) == v for k, v in params.items()),
            f"run {folder.name} used another model, prompt, program or input set; use a new workspace",
        )
        sealed = registry(folder)
        if sealed is not None:
            seals[folder.name] = sha(folder / "manifest.json")
        outcomes = receipt(folder, sealed, "outcomes.jsonl")
        for line in outcomes.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                check(sealed is None, "damaged outcome ledger")
                continue  # the torn last line of an interrupted run
            key = accepted(folder, sealed, row)
            if key is not None:
                check(key not in index, "duplicate accepted record " + key)
                index[key] = folder
    return index, seals
