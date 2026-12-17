"""S2 · Slide 15 · Input/output validation, relative image path resolution and SHA-256 helpers.

Contract:
- Corpus JSONL (text):  {"id": "<str>", "text": "<str>"}
- Corpus JSONL (image): {"id": "<str>", "image": "<relative/path>"}
- Query-JSONL:          {"id": "<str>", "text": "<str>"}
- Rankings-JSONL:       {"query_id": ..., "model_key": ..., "hits": [{"rank": 1, "id": ..., "score": ...}]}
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Modality = Literal["text", "image"]


@dataclass(frozen=True)
class TextRecord:
    """Validated text record (document or query)."""

    id: str
    text: str


@dataclass(frozen=True)
class ImageRecord:
    """Validated image record with relative and resolved path."""

    id: str
    image_relpath: str
    image_path: Path


@dataclass(frozen=True)
class SearchHit:
    """Single hit of a ranking."""

    rank: int
    id: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {"rank": self.rank, "id": self.id, "score": float(self.score)}


@dataclass(frozen=True)
class QueryRanking:
    """Exported ranking for exactly one query."""

    query_id: str
    model_key: str
    hf_repo_id: str
    hf_revision: str
    modality: Modality
    similarity_fn: str
    total_candidates: int
    top_k: int
    hits: tuple[SearchHit, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "model_key": self.model_key,
            "hf_repo_id": self.hf_repo_id,
            "hf_revision": self.hf_revision,
            "modality": self.modality,
            "similarity_fn": self.similarity_fn,
            "total_candidates": self.total_candidates,
            "top_k": self.top_k,
            "hits": [h.to_dict() for h in self.hits],
        }


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hash of a file in streaming fashion."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_records_slice(records: Sequence[TextRecord | ImageRecord]) -> str:
    """Deterministic content hash of a shard input slice.

    For text: hash over (id, text).
    For images: hash over (id, image_relpath, image_file_sha256).
    This detects both path changes and modified image files on resume.
    """
    digest = hashlib.sha256()
    for rec in records:
        if isinstance(rec, TextRecord):
            payload = {"id": rec.id, "text": rec.text}
        else:
            payload = {
                "id": rec.id,
                "image": rec.image_relpath,
                "image_sha256": sha256_file(rec.image_path),
            }
        line = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_text(path, text)


def _iter_jsonl_raw(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_no}, got: {type(obj).__name__}")
            yield line_no, obj


def _validate_id(obj: dict[str, Any], path: Path, line_no: int, seen: set[str]) -> str:
    rec_id = obj.get("id")
    if not isinstance(rec_id, str) or not rec_id.strip():
        raise ValueError(f"Field 'id' is missing or not a non-empty string in {path}:{line_no}")
    if rec_id in seen:
        raise ValueError(f"Duplicate ID '{rec_id}' in {path}:{line_no}")
    seen.add(rec_id)
    return rec_id


def resolve_relative_image_path(
    relpath: str,
    image_root: Path,
    *,
    allow_symlinks_outside_root: bool = True,
) -> Path:
    """Safely resolve a relative image path against ``image_root``.

    Rejects absolute paths and ``..`` escapes from ``image_root``.
    Symlinks inside ``image_root`` (e.g. ``repo/data -> ../data``) are allowed
    as long as the normalized logical path stays within ``image_root``.
    """
    if not isinstance(relpath, str) or not relpath.strip():
        raise ValueError("Field 'image' must be a non-empty relative path.")
    candidate_rel = Path(relpath)
    if candidate_rel.is_absolute():
        raise ValueError(f"Absolute image path not allowed (relative path expected): '{relpath}'")
    if ".." in candidate_rel.parts:
        raise ValueError(f"Path traversal ('..') in image path not allowed: '{relpath}'")

    root_abs = Path(os.path.abspath(str(image_root)))
    logical_path = Path(os.path.normpath(str(root_abs / candidate_rel)))
    try:
        logical_path.relative_to(root_abs)
    except ValueError as exc:
        raise ValueError(f"Image path '{relpath}' leaves image_root '{root_abs}'") from exc

    resolved = logical_path.resolve()
    if not allow_symlinks_outside_root:
        root_resolved = root_abs.resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"Resolved image path '{resolved}' leaves '{root_resolved}'") from exc

    if not resolved.is_file():
        raise FileNotFoundError(f"Image file not found: '{relpath}' (resolved: '{resolved}')")
    return resolved


def load_text_jsonl(path: Path, *, forbid_image_field: bool = True) -> list[TextRecord]:
    """Load and validate a text JSONL (``{id, text}``)."""
    records: list[TextRecord] = []
    seen: set[str] = set()
    for line_no, obj in _iter_jsonl_raw(path):
        rec_id = _validate_id(obj, path, line_no, seen)
        if forbid_image_field and "image" in obj and obj["image"] is not None:
            raise ValueError(
                f"Mixed modality in text JSONL not allowed ({path}:{line_no}): "
                "field 'image' found. Text and image channels must be encoded separately."
            )
        text = obj.get("text")
        if not isinstance(text, str):
            raise ValueError(f"Field 'text' is missing or not a string in {path}:{line_no}")
        if not text.strip():
            raise ValueError(f"Field 'text' is empty in {path}:{line_no} (id='{rec_id}')")
        records.append(TextRecord(id=rec_id, text=text))
    if not records:
        raise ValueError(f"JSONL file contains no records: {path}")
    return records


def load_image_jsonl(
    path: Path,
    image_root: Path,
    *,
    forbid_text_field: bool = True,
    allow_symlinks_outside_root: bool = True,
) -> list[ImageRecord]:
    """Load and validate an image JSONL (``{id, image}`` with relative path)."""
    records: list[ImageRecord] = []
    seen: set[str] = set()
    for line_no, obj in _iter_jsonl_raw(path):
        rec_id = _validate_id(obj, path, line_no, seen)
        if forbid_text_field and "text" in obj and obj["text"] is not None:
            raise ValueError(
                f"Mixed modality in image JSONL not allowed ({path}:{line_no}): "
                "field 'text' found. Text and image channels must be encoded separately."
            )
        rel = obj.get("image")
        if not isinstance(rel, str):
            raise ValueError(f"Field 'image' is missing or not a string in {path}:{line_no}")
        resolved = resolve_relative_image_path(
            rel,
            image_root,
            allow_symlinks_outside_root=allow_symlinks_outside_root,
        )
        records.append(ImageRecord(id=rec_id, image_relpath=rel, image_path=resolved))
    if not records:
        raise ValueError(f"JSONL file contains no records: {path}")
    return records


def detect_corpus_modality(path: Path) -> Modality:
    """Detect the modality of the first valid line (``text`` vs. ``image``)."""
    for line_no, obj in _iter_jsonl_raw(path):
        has_text = "text" in obj and obj["text"] is not None
        has_image = "image" in obj and obj["image"] is not None
        if has_text and has_image:
            raise ValueError(
                f"Mixed line with 'text' and 'image' in {path}:{line_no} not supported."
            )
        if has_text:
            return "text"
        if has_image:
            return "image"
        raise ValueError(f"Line {path}:{line_no} contains neither 'text' nor 'image'.")
    raise ValueError(f"JSONL file is empty: {path}")


def write_rankings_jsonl(path: Path, rankings: Iterable[QueryRanking]) -> str:
    """Write rankings atomically as JSONL and return the SHA-256 hash."""
    lines = [
        json.dumps(r.to_dict(), ensure_ascii=False, separators=(",", ":"))
        for r in rankings
    ]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    atomic_write_bytes(path, payload)
    return sha256_bytes(payload)


def read_rankings_jsonl(path: Path) -> list[QueryRanking]:
    """Read an exported ``rankings.jsonl`` into typed ``QueryRanking`` objects."""
    out: list[QueryRanking] = []
    for line_no, obj in _iter_jsonl_raw(path):
        try:
            hits = tuple(
                SearchHit(rank=int(h["rank"]), id=str(h["id"]), score=float(h["score"]))
                for h in obj["hits"]
            )
            out.append(
                QueryRanking(
                    query_id=str(obj["query_id"]),
                    model_key=str(obj["model_key"]),
                    hf_repo_id=str(obj["hf_repo_id"]),
                    hf_revision=str(obj["hf_revision"]),
                    modality=obj["modality"],
                    similarity_fn=str(obj["similarity_fn"]),
                    total_candidates=int(obj["total_candidates"]),
                    top_k=int(obj["top_k"]),
                    hits=hits,
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid ranking format in {path}:{line_no}: {exc}") from exc
    return out
