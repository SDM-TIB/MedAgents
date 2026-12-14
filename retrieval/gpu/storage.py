"""Resumable Shard-Speicherung, Live-Retrieval-Indizes und SHA-256-Integritätsprüfung.

Formate:
1. Dense (Nemotron-3.5-Embed-8B):
   - ``embeddings.npy``: Form ``(N, 4096)``, float32 oder float16, L2-normiert
   - ``ids.jsonl``: geordnete Zeilen ``{"index": i, "id": "..."}``
   - ``shard_meta.json`` bzw. ``index_meta.json`` mit SHA-256-Prüfsummen

2. Late Interaction / Multi-Vector (pplx-embed-v2-late-9b):
   - ``tokens.npy``: gepackte 2D-Matrix ``(T_total, 128)``, float16 oder float32, je Token L2-normiert
   - ``offsets.npy``: ``(N + 1,)`` int64 (CSR-Zeiger: Eintrag ``i`` liegt in ``tokens[offsets[i]:offsets[i+1]]``)
   - ``ids.jsonl``: geordnete Zeilen ``{"index": i, "id": "..."}``
   - ``shard_meta.json`` bzw. ``index_meta.json`` mit SHA-256-Prüfsummen

Beide Formate unterstützen ``mmap_mode="r"`` für speichersparsames Live-Retrieval.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .io_schema import atomic_write_json, atomic_write_text, sha256_file
from .models import ModelSpec

StorageDtype = Literal["float16", "float32"]
IndexRole = Literal["document", "query"]


class IntegrityError(RuntimeError):
    """Wird ausgelöst, wenn Prüfsummen, Dimensionen, IDs oder Normen nicht stimmen."""


def _np_dtype(dtype_name: StorageDtype) -> np.dtype[Any]:
    if dtype_name == "float16":
        return np.dtype(np.float16)
    if dtype_name == "float32":
        return np.dtype(np.float32)
    raise ValueError(f"Unzulässiger storage_dtype '{dtype_name}' (erlaubt: float16, float32).")


def atomic_save_npy(path: Path, array: np.ndarray) -> str:
    """Speichert ein NumPy-Array atomar als ``.npy`` und gibt SHA-256 zurück."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.save(fh, np.ascontiguousarray(array), allow_pickle=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return sha256_file(path)


def write_ids_jsonl(path: Path, ids: Sequence[str]) -> str:
    lines = [
        json.dumps({"index": idx, "id": rec_id}, ensure_ascii=False, separators=(",", ":"))
        for idx, rec_id in enumerate(ids)
    ]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return sha256_file(path)


def read_ids_jsonl(path: Path) -> list[str]:
    if not path.is_file():
        raise IntegrityError(f"ids.jsonl fehlt: {path}")
    ids: list[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for expected_idx, raw in enumerate(fh):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if obj.get("index") != expected_idx:
                raise IntegrityError(
                    f"Ungültiger Index in {path}: erwartet {expected_idx}, erhalten {obj.get('index')}"
                )
            rec_id = obj.get("id")
            if not isinstance(rec_id, str) or not rec_id:
                raise IntegrityError(f"Ungültige ID an Zeile {expected_idx} in {path}")
            if rec_id in seen:
                raise IntegrityError(f"Doppelte ID '{rec_id}' in {path}")
            seen.add(rec_id)
            ids.append(rec_id)
    return ids


def validate_dense_vectors(
    embeddings: np.ndarray,
    expected_count: int,
    expected_dim: int,
    *,
    norm_tol: float = 1e-2,
) -> dict[str, float]:
    """Prüft Form, Endlichkeit und L2-Normierung von Dense-Embeddings."""
    if embeddings.ndim != 2:
        raise IntegrityError(f"Dense-Embeddings müssen 2D sein, erhalten ndim={embeddings.ndim}")
    if embeddings.shape != (expected_count, expected_dim):
        raise IntegrityError(
            f"Dense-Shape stimmt nicht: erwartet ({expected_count}, {expected_dim}), erhalten {embeddings.shape}"
        )
    arr_f32 = embeddings.astype(np.float32, copy=False)
    if not np.isfinite(arr_f32).all():
        raise IntegrityError("Dense-Embeddings enthalten NaN oder Inf.")
    norms = np.linalg.norm(arr_f32, axis=1)
    min_norm = float(norms.min()) if len(norms) else 0.0
    max_norm = float(norms.max()) if len(norms) else 0.0
    if len(norms) and (abs(min_norm - 1.0) > norm_tol or abs(max_norm - 1.0) > norm_tol):
        raise IntegrityError(
            f"Dense-Embeddings nicht L2-normiert (norm_min={min_norm:.5f}, norm_max={max_norm:.5f}, tol={norm_tol})."
        )
    return {"norm_min": min_norm, "norm_max": max_norm}


def validate_late_vectors(
    tokens: np.ndarray,
    offsets: np.ndarray,
    expected_count: int,
    expected_dim: int,
    *,
    norm_tol: float = 2e-2,
) -> dict[str, Any]:
    """Prüft Form, Offsets, Endlichkeit und L2-Normierung gepackter Multi-Vektoren."""
    if tokens.ndim != 2 or tokens.shape[1] != expected_dim:
        raise IntegrityError(
            f"Token-Matrix muss Form (T, {expected_dim}) haben, erhalten {tokens.shape}"
        )
    if offsets.ndim != 1 or offsets.shape[0] != expected_count + 1:
        raise IntegrityError(
            f"Offsets müssen Form ({expected_count + 1},) haben, erhalten {offsets.shape}"
        )
    if offsets.dtype != np.int64:
        raise IntegrityError(f"Offsets müssen int64 sein, erhalten {offsets.dtype}")
    if int(offsets[0]) != 0 or int(offsets[-1]) != tokens.shape[0]:
        raise IntegrityError(
            f"Ungültige Offset-Grenzen: start={offsets[0]}, end={offsets[-1]}, tokens={tokens.shape[0]}"
        )
    lengths = np.diff(offsets)
    if (lengths < 0).any():
        raise IntegrityError("Offsets sind nicht monoton steigend.")
    if tokens.shape[0] > 0:
        arr_f32 = tokens.astype(np.float32, copy=False)
        if not np.isfinite(arr_f32).all():
            raise IntegrityError("Token-Embeddings enthalten NaN oder Inf.")
        norms = np.linalg.norm(arr_f32, axis=1)
        min_norm = float(norms.min())
        max_norm = float(norms.max())
        if abs(min_norm - 1.0) > norm_tol or abs(max_norm - 1.0) > norm_tol:
            raise IntegrityError(
                f"Token-Embeddings nicht L2-normiert (norm_min={min_norm:.5f}, norm_max={max_norm:.5f}, tol={norm_tol})."
            )
    else:
        min_norm = 0.0
        max_norm = 0.0

    return {
        "total_tokens": int(tokens.shape[0]),
        "min_tokens": int(lengths.min()) if len(lengths) else 0,
        "max_tokens": int(lengths.max()) if len(lengths) else 0,
        "mean_tokens": float(lengths.mean()) if len(lengths) else 0.0,
        "empty_item_count": int((lengths == 0).sum()),
        "norm_min": min_norm,
        "norm_max": max_norm,
    }


def pack_ragged_token_list(
    token_list: Sequence[np.ndarray],
    expected_dim: int,
    storage_dtype: StorageDtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Packt eine Liste variabler 2D-Arrays ``[(L_i, D), ...]`` in ``(tokens, offsets)``."""
    target_dtype = _np_dtype(storage_dtype)
    offsets = np.zeros(len(token_list) + 1, dtype=np.int64)
    chunks: list[np.ndarray] = []
    cursor = 0
    for idx, mat in enumerate(token_list):
        arr = np.asarray(mat)
        if arr.ndim != 2 or arr.shape[1] != expected_dim:
            raise IntegrityError(
                f"Element {idx} hat ungültige Token-Matrix-Form {arr.shape}, erwartet (*, {expected_dim})"
            )
        casted = np.ascontiguousarray(arr, dtype=target_dtype)
        chunks.append(casted)
        cursor += casted.shape[0]
        offsets[idx + 1] = cursor
    if cursor == 0:
        tokens = np.zeros((0, expected_dim), dtype=target_dtype)
    else:
        tokens = np.concatenate(chunks, axis=0)
    return tokens, offsets


def write_dense_shard(
    shard_dir: Path,
    *,
    shard_index: int,
    start_row: int,
    ids: Sequence[str],
    embeddings: np.ndarray,
    spec: ModelSpec,
    modality: str,
    role: IndexRole,
    inference_dtype: str,
    storage_dtype: StorageDtype,
    input_slice_sha256: str,
    elapsed_sec: float,
) -> dict[str, Any]:
    """Schreibt einen vollständigen Dense-Shard atomar inkl. Prüfsummen."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(embeddings, dtype=_np_dtype(storage_dtype))
    stats = validate_dense_vectors(arr, len(ids), spec.embedding_dim)
    ids_sha = write_ids_jsonl(shard_dir / "ids.jsonl", ids)
    emb_sha = atomic_save_npy(shard_dir / "embeddings.npy", arr)
    meta: dict[str, Any] = {
        "schema_version": "cardiocite-embed-shard-v1",
        "status": "complete",
        "family": "dense",
        "model_key": spec.key,
        "hf_repo_id": spec.hf_repo_id,
        "hf_revision": spec.hf_revision,
        "mode": spec.mode,
        "similarity_fn": spec.similarity_fn,
        "modality": modality,
        "role": role,
        "shard_index": shard_index,
        "start_row": start_row,
        "end_row": start_row + len(ids),
        "count": len(ids),
        "embedding_dim": spec.embedding_dim,
        "inference_dtype": inference_dtype,
        "storage_dtype": storage_dtype,
        "input_slice_sha256": input_slice_sha256,
        "ids_sha256": ids_sha,
        "embeddings_sha256": emb_sha,
        "elapsed_sec": round(elapsed_sec, 4),
        **stats,
    }
    atomic_write_json(shard_dir / "shard_meta.json", meta)
    return meta


def write_late_shard(
    shard_dir: Path,
    *,
    shard_index: int,
    start_row: int,
    ids: Sequence[str],
    token_list: Sequence[np.ndarray],
    spec: ModelSpec,
    modality: str,
    role: IndexRole,
    inference_dtype: str,
    storage_dtype: StorageDtype,
    input_slice_sha256: str,
    elapsed_sec: float,
) -> dict[str, Any]:
    """Schreibt einen vollständigen Multi-Vector-Shard (MaxSim) atomar inkl. Prüfsummen."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    tokens, offsets = pack_ragged_token_list(token_list, spec.embedding_dim, storage_dtype)
    stats = validate_late_vectors(tokens, offsets, len(ids), spec.embedding_dim)
    ids_sha = write_ids_jsonl(shard_dir / "ids.jsonl", ids)
    tok_sha = atomic_save_npy(shard_dir / "tokens.npy", tokens)
    off_sha = atomic_save_npy(shard_dir / "offsets.npy", offsets)
    meta: dict[str, Any] = {
        "schema_version": "cardiocite-embed-shard-v1",
        "status": "complete",
        "family": "late",
        "model_key": spec.key,
        "hf_repo_id": spec.hf_repo_id,
        "hf_revision": spec.hf_revision,
        "mode": spec.mode,
        "similarity_fn": spec.similarity_fn,
        "modality": modality,
        "role": role,
        "shard_index": shard_index,
        "start_row": start_row,
        "end_row": start_row + len(ids),
        "count": len(ids),
        "embedding_dim": spec.embedding_dim,
        "inference_dtype": inference_dtype,
        "storage_dtype": storage_dtype,
        "input_slice_sha256": input_slice_sha256,
        "ids_sha256": ids_sha,
        "tokens_sha256": tok_sha,
        "offsets_sha256": off_sha,
        "elapsed_sec": round(elapsed_sec, 4),
        **stats,
    }
    atomic_write_json(shard_dir / "shard_meta.json", meta)
    return meta


def verify_shard(
    shard_dir: Path,
    *,
    expected_spec: ModelSpec | None = None,
    expected_modality: str | None = None,
    expected_role: IndexRole | None = None,
    expected_storage_dtype: StorageDtype | None = None,
    expected_count: int | None = None,
    expected_input_slice_sha256: str | None = None,
    check_arrays: bool = True,
) -> dict[str, Any]:
    """Verifiziert Integrität eines Shards (Metadaten, SHA-256, optional Array-Werte)."""
    meta_path = shard_dir / "shard_meta.json"
    if not meta_path.is_file():
        raise IntegrityError(f"shard_meta.json fehlt: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("status") != "complete":
        raise IntegrityError(f"Shard nicht abgeschlossen ({shard_dir}): status={meta.get('status')}")

    if expected_spec is not None:
        for k, v in (
            ("model_key", expected_spec.key),
            ("hf_repo_id", expected_spec.hf_repo_id),
            ("hf_revision", expected_spec.hf_revision),
            ("family", expected_spec.family),
            ("embedding_dim", expected_spec.embedding_dim),
        ):
            if meta.get(k) != v:
                raise IntegrityError(
                    f"Shard-Metadaten-Mismatch in {shard_dir} bei '{k}': "
                    f"erwartet {v!r}, gefunden {meta.get(k)!r}"
                )
    if expected_modality is not None and meta.get("modality") != expected_modality:
        raise IntegrityError(
            f"Modalitäts-Mismatch in {shard_dir}: erwartet {expected_modality}, gefunden {meta.get('modality')}"
        )
    if expected_role is not None and meta.get("role") != expected_role:
        raise IntegrityError(
            f"Rollen-Mismatch in {shard_dir}: erwartet {expected_role}, gefunden {meta.get('role')}"
        )
    if expected_storage_dtype is not None and meta.get("storage_dtype") != expected_storage_dtype:
        raise IntegrityError(
            f"Dtype-Mismatch in {shard_dir}: erwartet {expected_storage_dtype}, gefunden {meta.get('storage_dtype')}"
        )
    if expected_count is not None and meta.get("count") != expected_count:
        raise IntegrityError(
            f"Anzahl-Mismatch in {shard_dir}: erwartet {expected_count}, gefunden {meta.get('count')}"
        )
    if (
        expected_input_slice_sha256 is not None
        and meta.get("input_slice_sha256") != expected_input_slice_sha256
    ):
        raise IntegrityError(
            f"Eingabe-Hash-Mismatch in {shard_dir}: Eingabedaten haben sich seit Shard-Erstellung geändert."
        )

    ids_path = shard_dir / "ids.jsonl"
    if not ids_path.is_file() or sha256_file(ids_path) != meta.get("ids_sha256"):
        raise IntegrityError(f"SHA-256-Prüfung für ids.jsonl fehlgeschlagen: {ids_path}")
    ids = read_ids_jsonl(ids_path)
    if len(ids) != meta["count"]:
        raise IntegrityError(f"ID-Anzahl ({len(ids)}) != meta.count ({meta['count']}) in {shard_dir}")

    family = meta["family"]
    dim = int(meta["embedding_dim"])
    if family == "dense":
        emb_path = shard_dir / "embeddings.npy"
        if not emb_path.is_file() or sha256_file(emb_path) != meta.get("embeddings_sha256"):
            raise IntegrityError(f"SHA-256-Prüfung für embeddings.npy fehlgeschlagen: {emb_path}")
        if check_arrays:
            arr = np.load(emb_path, mmap_mode="r", allow_pickle=False)
            validate_dense_vectors(arr, len(ids), dim)
    elif family == "late":
        tok_path = shard_dir / "tokens.npy"
        off_path = shard_dir / "offsets.npy"
        if not tok_path.is_file() or sha256_file(tok_path) != meta.get("tokens_sha256"):
            raise IntegrityError(f"SHA-256-Prüfung für tokens.npy fehlgeschlagen: {tok_path}")
        if not off_path.is_file() or sha256_file(off_path) != meta.get("offsets_sha256"):
            raise IntegrityError(f"SHA-256-Prüfung für offsets.npy fehlgeschlagen: {off_path}")
        if check_arrays:
            tokens = np.load(tok_path, mmap_mode="r", allow_pickle=False)
            offsets = np.load(off_path, mmap_mode="r", allow_pickle=False)
            validate_late_vectors(tokens, offsets, len(ids), dim)
    else:
        raise IntegrityError(f"Unbekannte Shard-Familie '{family}' in {shard_dir}")

    return meta


def merge_shards_to_index(
    shard_dirs: Sequence[Path],
    index_dir: Path,
    *,
    spec: ModelSpec,
    modality: str,
    role: IndexRole,
    inference_dtype: str,
    storage_dtype: StorageDtype,
    source_jsonl_sha256: str,
) -> dict[str, Any]:
    """Führt geprüfte Shards in einen zusammenhängenden Live-Retrieval-Index zusammen."""
    if not shard_dirs:
        raise ValueError("Keine Shards zum Zusammenführen angegeben.")
    index_dir.mkdir(parents=True, exist_ok=True)

    all_ids: list[str] = []
    seen_ids: set[str] = set()
    shard_metas: list[dict[str, Any]] = []
    for sd in shard_dirs:
        meta = verify_shard(
            sd,
            expected_spec=spec,
            expected_modality=modality,
            expected_role=role,
            expected_storage_dtype=storage_dtype,
            check_arrays=False,
        )
        shard_metas.append(meta)
        s_ids = read_ids_jsonl(sd / "ids.jsonl")
        for rec_id in s_ids:
            if rec_id in seen_ids:
                raise IntegrityError(f"Doppelte ID '{rec_id}' über Shards hinweg gefunden.")
            seen_ids.add(rec_id)
            all_ids.append(rec_id)

    ids_sha = write_ids_jsonl(index_dir / "ids.jsonl", all_ids)
    target_dtype = _np_dtype(storage_dtype)

    if spec.family == "dense":
        merged = np.empty((len(all_ids), spec.embedding_dim), dtype=target_dtype)
        row = 0
        for sd, meta in zip(shard_dirs, shard_metas):
            arr = np.load(sd / "embeddings.npy", mmap_mode="r", allow_pickle=False)
            n = int(meta["count"])
            merged[row : row + n] = arr
            row += n
        stats = validate_dense_vectors(merged, len(all_ids), spec.embedding_dim)
        emb_sha = atomic_save_npy(index_dir / "embeddings.npy", merged)
        index_meta: dict[str, Any] = {
            "schema_version": "cardiocite-embed-index-v1",
            "family": "dense",
            "model_key": spec.key,
            "hf_repo_id": spec.hf_repo_id,
            "hf_revision": spec.hf_revision,
            "mode": spec.mode,
            "similarity_fn": spec.similarity_fn,
            "modality": modality,
            "role": role,
            "num_items": len(all_ids),
            "embedding_dim": spec.embedding_dim,
            "inference_dtype": inference_dtype,
            "storage_dtype": storage_dtype,
            "normalized": True,
            "source_jsonl_sha256": source_jsonl_sha256,
            "num_shards": len(shard_dirs),
            "ids_sha256": ids_sha,
            "embeddings_sha256": emb_sha,
            **stats,
        }
    else:
        total_tokens = sum(int(m["total_tokens"]) for m in shard_metas)
        merged_tokens = np.empty((total_tokens, spec.embedding_dim), dtype=target_dtype)
        merged_offsets = np.zeros(len(all_ids) + 1, dtype=np.int64)
        tok_cursor = 0
        item_cursor = 0
        for sd, meta in zip(shard_dirs, shard_metas):
            s_tok = np.load(sd / "tokens.npy", mmap_mode="r", allow_pickle=False)
            s_off = np.load(sd / "offsets.npy", allow_pickle=False)
            n_tok = int(s_tok.shape[0])
            n_items = int(meta["count"])
            if n_tok > 0:
                merged_tokens[tok_cursor : tok_cursor + n_tok] = s_tok
            merged_offsets[item_cursor + 1 : item_cursor + 1 + n_items] = s_off[1:] + tok_cursor
            tok_cursor += n_tok
            item_cursor += n_items
        stats = validate_late_vectors(merged_tokens, merged_offsets, len(all_ids), spec.embedding_dim)
        tok_sha = atomic_save_npy(index_dir / "tokens.npy", merged_tokens)
        off_sha = atomic_save_npy(index_dir / "offsets.npy", merged_offsets)
        index_meta = {
            "schema_version": "cardiocite-embed-index-v1",
            "family": "late",
            "model_key": spec.key,
            "hf_repo_id": spec.hf_repo_id,
            "hf_revision": spec.hf_revision,
            "mode": spec.mode,
            "similarity_fn": spec.similarity_fn,
            "modality": modality,
            "role": role,
            "num_items": len(all_ids),
            "embedding_dim": spec.embedding_dim,
            "inference_dtype": inference_dtype,
            "storage_dtype": storage_dtype,
            "normalized": True,
            "source_jsonl_sha256": source_jsonl_sha256,
            "num_shards": len(shard_dirs),
            "ids_sha256": ids_sha,
            "tokens_sha256": tok_sha,
            "offsets_sha256": off_sha,
            **stats,
        }

    atomic_write_json(index_dir / "index_meta.json", index_meta)
    return index_meta


def verify_index_dir(index_dir: Path, *, check_arrays: bool = True) -> dict[str, Any]:
    """Prüft Integrität eines zusammengeführten Live-Retrieval-Index."""
    meta_path = index_dir / "index_meta.json"
    if not meta_path.is_file():
        raise IntegrityError(f"index_meta.json fehlt: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ids_path = index_dir / "ids.jsonl"
    if not ids_path.is_file() or sha256_file(ids_path) != meta.get("ids_sha256"):
        raise IntegrityError(f"SHA-256-Prüfung für ids.jsonl fehlgeschlagen: {ids_path}")
    ids = read_ids_jsonl(ids_path)
    if len(ids) != int(meta["num_items"]):
        raise IntegrityError(f"ID-Anzahl ({len(ids)}) != num_items ({meta['num_items']}) in {index_dir}")

    family = meta["family"]
    dim = int(meta["embedding_dim"])
    if family == "dense":
        emb_path = index_dir / "embeddings.npy"
        if not emb_path.is_file() or sha256_file(emb_path) != meta.get("embeddings_sha256"):
            raise IntegrityError(f"SHA-256-Prüfung für embeddings.npy fehlgeschlagen: {emb_path}")
        if check_arrays:
            arr = np.load(emb_path, mmap_mode="r", allow_pickle=False)
            validate_dense_vectors(arr, len(ids), dim)
    elif family == "late":
        tok_path = index_dir / "tokens.npy"
        off_path = index_dir / "offsets.npy"
        if not tok_path.is_file() or sha256_file(tok_path) != meta.get("tokens_sha256"):
            raise IntegrityError(f"SHA-256-Prüfung für tokens.npy fehlgeschlagen: {tok_path}")
        if not off_path.is_file() or sha256_file(off_path) != meta.get("offsets_sha256"):
            raise IntegrityError(f"SHA-256-Prüfung für offsets.npy fehlgeschlagen: {off_path}")
        if check_arrays:
            tokens = np.load(tok_path, mmap_mode="r", allow_pickle=False)
            offsets = np.load(off_path, mmap_mode="r", allow_pickle=False)
            validate_late_vectors(tokens, offsets, len(ids), dim)
    else:
        raise IntegrityError(f"Unbekannte Index-Familie '{family}' in {index_dir}")
    return meta


@dataclass
class LoadedEmbeddingIndex:
    """Geöffneter Live-Retrieval-Index (Dense oder Late-Interaction, memmap-fähig)."""

    index_dir: Path
    meta: dict[str, Any]
    ids: list[str]
    id_to_index: dict[str, int]
    embeddings: np.ndarray | None = None
    tokens: np.ndarray | None = None
    offsets: np.ndarray | None = None

    @property
    def family(self) -> str:
        return str(self.meta["family"])

    @property
    def modality(self) -> str:
        return str(self.meta["modality"])

    @property
    def model_key(self) -> str:
        return str(self.meta["model_key"])

    @property
    def hf_repo_id(self) -> str:
        return str(self.meta["hf_repo_id"])

    @property
    def hf_revision(self) -> str:
        return str(self.meta["hf_revision"])

    @property
    def similarity_fn(self) -> str:
        return str(self.meta["similarity_fn"])

    def get_vector(self, item_id: str) -> np.ndarray:
        """Liefert eine unabhängige Kopie des Dense-Vektors ``(D,)`` oder der Token-Matrix ``(L, D)``."""
        idx = self.id_to_index[item_id]
        if self.family == "dense":
            assert self.embeddings is not None
            return np.array(self.embeddings[idx], copy=True)
        assert self.tokens is not None and self.offsets is not None
        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1])
        return np.array(self.tokens[start:end], copy=True)

    def close(self) -> None:
        self.embeddings = None
        self.tokens = None
        self.offsets = None


def load_embedding_index(
    index_dir: Path,
    *,
    verify: bool = True,
    mmap: bool = True,
) -> LoadedEmbeddingIndex:
    """Lädt einen gespeicherten Dense- oder Multi-Vector-Index für Live-Retrieval."""
    if verify:
        meta = verify_index_dir(index_dir, check_arrays=True)
    else:
        meta = json.loads((index_dir / "index_meta.json").read_text(encoding="utf-8"))
    ids = read_ids_jsonl(index_dir / "ids.jsonl")
    id_to_index = {rec_id: i for i, rec_id in enumerate(ids)}
    mmap_mode = "r" if mmap else None

    if meta["family"] == "dense":
        embeddings = np.load(index_dir / "embeddings.npy", mmap_mode=mmap_mode, allow_pickle=False)
        return LoadedEmbeddingIndex(
            index_dir=index_dir,
            meta=meta,
            ids=ids,
            id_to_index=id_to_index,
            embeddings=embeddings,
        )
    tokens = np.load(index_dir / "tokens.npy", mmap_mode=mmap_mode, allow_pickle=False)
    offsets = np.load(index_dir / "offsets.npy", allow_pickle=False)
    return LoadedEmbeddingIndex(
        index_dir=index_dir,
        meta=meta,
        ids=ids,
        id_to_index=id_to_index,
        tokens=tokens,
        offsets=offsets,
    )
