"""Eingabe-/Ausgabe-Validierung, relative Bildpfad-Auflösung und SHA-256-Hilfsfunktionen.

Vertrag:
- Korpus-JSONL (Text):  {"id": "<str>", "text": "<str>"}
- Korpus-JSONL (Bild):  {"id": "<str>", "image": "<relativer/pfad>"}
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
    """Validierter Text-Datensatz (Dokument oder Query)."""

    id: str
    text: str


@dataclass(frozen=True)
class ImageRecord:
    """Validierter Bild-Datensatz mit relativem und aufgelöstem Pfad."""

    id: str
    image_relpath: str
    image_path: Path


@dataclass(frozen=True)
class SearchHit:
    """Einzelner Treffer einer Rangliste."""

    rank: int
    id: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {"rank": self.rank, "id": self.id, "score": float(self.score)}


@dataclass(frozen=True)
class QueryRanking:
    """Exportierte Rangliste für genau eine Query."""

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
    """Berechnet den SHA-256-Hash einer Datei streambasiert."""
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
    """Deterministischer Inhalts-Hash eines Shard-Eingabeausschnitts.

    Bei Text: Hash über (id, text).
    Bei Bild: Hash über (id, image_relpath, image_file_sha256).
    Dadurch werden sowohl Pfadänderungen als auch geänderte Bilddateien beim Resume erkannt.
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
    """Schreibt Bytes atomar über eine temporäre Datei im selben Verzeichnis."""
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
        raise FileNotFoundError(f"JSONL-Datei nicht gefunden: {path}")
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Ungültiges JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Erwarte JSON-Objekt in {path}:{line_no}, erhalten: {type(obj).__name__}")
            yield line_no, obj


def _validate_id(obj: dict[str, Any], path: Path, line_no: int, seen: set[str]) -> str:
    rec_id = obj.get("id")
    if not isinstance(rec_id, str) or not rec_id.strip():
        raise ValueError(f"Feld 'id' fehlt oder ist kein nicht-leerer String in {path}:{line_no}")
    if rec_id in seen:
        raise ValueError(f"Doppelte ID '{rec_id}' in {path}:{line_no}")
    seen.add(rec_id)
    return rec_id


def resolve_relative_image_path(
    relpath: str,
    image_root: Path,
    *,
    allow_symlinks_outside_root: bool = True,
) -> Path:
    """Löst einen relativen Bildpfad sicher gegen ``image_root`` auf.

    Verweigert absolute Pfade und ``..``-Ausbrüche aus ``image_root``.
    Symlinks innerhalb von ``image_root`` (z. B. ``repo/data -> ../data``) sind erlaubt,
    sofern der normierte logische Pfad innerhalb von ``image_root`` bleibt.
    """
    if not isinstance(relpath, str) or not relpath.strip():
        raise ValueError("Feld 'image' muss ein nicht-leerer relativer Pfad sein.")
    candidate_rel = Path(relpath)
    if candidate_rel.is_absolute():
        raise ValueError(f"Absoluter Bildpfad nicht erlaubt (relativer Pfad erwartet): '{relpath}'")
    if ".." in candidate_rel.parts:
        raise ValueError(f"Pfad-Traversal ('..') im Bildpfad nicht erlaubt: '{relpath}'")

    root_abs = Path(os.path.abspath(str(image_root)))
    logical_path = Path(os.path.normpath(str(root_abs / candidate_rel)))
    try:
        logical_path.relative_to(root_abs)
    except ValueError as exc:
        raise ValueError(f"Bildpfad '{relpath}' verlässt image_root '{root_abs}'") from exc

    resolved = logical_path.resolve()
    if not allow_symlinks_outside_root:
        root_resolved = root_abs.resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"Aufgelöster Bildpfad '{resolved}' verlässt '{root_resolved}'") from exc

    if not resolved.is_file():
        raise FileNotFoundError(f"Bilddatei nicht gefunden: '{relpath}' (aufgelöst: '{resolved}')")
    return resolved


def load_text_jsonl(path: Path, *, forbid_image_field: bool = True) -> list[TextRecord]:
    """Lädt und validiert eine Text-JSONL (``{id, text}``)."""
    records: list[TextRecord] = []
    seen: set[str] = set()
    for line_no, obj in _iter_jsonl_raw(path):
        rec_id = _validate_id(obj, path, line_no, seen)
        if forbid_image_field and "image" in obj and obj["image"] is not None:
            raise ValueError(
                f"Gemischte Modalität in Text-JSONL nicht erlaubt ({path}:{line_no}): "
                "Feld 'image' gefunden. Text- und Bild-Kanäle müssen getrennt kodiert werden."
            )
        text = obj.get("text")
        if not isinstance(text, str):
            raise ValueError(f"Feld 'text' fehlt oder ist kein String in {path}:{line_no}")
        if not text.strip():
            raise ValueError(f"Feld 'text' ist leer in {path}:{line_no} (id='{rec_id}')")
        records.append(TextRecord(id=rec_id, text=text))
    if not records:
        raise ValueError(f"JSONL-Datei enthält keine Datensätze: {path}")
    return records


def load_image_jsonl(
    path: Path,
    image_root: Path,
    *,
    forbid_text_field: bool = True,
    allow_symlinks_outside_root: bool = True,
) -> list[ImageRecord]:
    """Lädt und validiert eine Bild-JSONL (``{id, image}`` mit relativem Pfad)."""
    records: list[ImageRecord] = []
    seen: set[str] = set()
    for line_no, obj in _iter_jsonl_raw(path):
        rec_id = _validate_id(obj, path, line_no, seen)
        if forbid_text_field and "text" in obj and obj["text"] is not None:
            raise ValueError(
                f"Gemischte Modalität in Bild-JSONL nicht erlaubt ({path}:{line_no}): "
                "Feld 'text' gefunden. Text- und Bild-Kanäle müssen getrennt kodiert werden."
            )
        rel = obj.get("image")
        if not isinstance(rel, str):
            raise ValueError(f"Feld 'image' fehlt oder ist kein String in {path}:{line_no}")
        resolved = resolve_relative_image_path(
            rel,
            image_root,
            allow_symlinks_outside_root=allow_symlinks_outside_root,
        )
        records.append(ImageRecord(id=rec_id, image_relpath=rel, image_path=resolved))
    if not records:
        raise ValueError(f"JSONL-Datei enthält keine Datensätze: {path}")
    return records


def detect_corpus_modality(path: Path) -> Modality:
    """Erkennt Modalität der ersten gültigen Zeile (``text`` vs. ``image``)."""
    for line_no, obj in _iter_jsonl_raw(path):
        has_text = "text" in obj and obj["text"] is not None
        has_image = "image" in obj and obj["image"] is not None
        if has_text and has_image:
            raise ValueError(
                f"Gemischte Zeile mit 'text' und 'image' in {path}:{line_no} nicht unterstützt."
            )
        if has_text:
            return "text"
        if has_image:
            return "image"
        raise ValueError(f"Zeile {path}:{line_no} enthält weder 'text' noch 'image'.")
    raise ValueError(f"JSONL-Datei ist leer: {path}")


def write_rankings_jsonl(path: Path, rankings: Iterable[QueryRanking]) -> str:
    """Schreibt Ranglisten atomar als JSONL und liefert den SHA-256-Hash zurück."""
    lines = [
        json.dumps(r.to_dict(), ensure_ascii=False, separators=(",", ":"))
        for r in rankings
    ]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    atomic_write_bytes(path, payload)
    return sha256_bytes(payload)


def read_rankings_jsonl(path: Path) -> list[QueryRanking]:
    """Liest exportierte ``rankings.jsonl`` in typisierte ``QueryRanking``-Objekte."""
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
            raise ValueError(f"Ungültiges Ranking-Format in {path}:{line_no}: {exc}") from exc
    return out
