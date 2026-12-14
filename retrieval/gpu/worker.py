"""Eigenständiger GPU-Inferenz-Worker für CardioCite-Embeddings (Vast.ai / CUDA).

Funktionen:
- ``preflight``: Prüft zwingend CUDA, VRAM, Pakete und Speicherplatz vor dem Lauf.
- ``encode``:    Kodiert eine Korpus- oder Query-JSONL in fortsetzbare Shards mit SHA-256-Prüfung
                 und führt sie in einen Live-Retrieval-Index zusammen.
- ``score``:     Berechnet exakte Ähnlichkeiten (Dense Kosinus/Dot oder Multi-Vector MaxSim)
                 zwischen gespeicherten Query- und Korpus-Indizes und exportiert ``rankings.jsonl``.
- ``run``:       End-to-End-Lauf (Korpus-Shards + Query-Shards + exaktes Scoring + ``rankings.jsonl``
                 + ``manifest.json`` mit vollständiger Provenienz, ohne Kostenlogs).
- ``verify``:    Verifiziert Integrität aller Shards, Live-Indizes und Rankings anhand SHA-256.

Modell-Inferenz erfordert zwingend CUDA (keine CPU-Inferenz).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .backends import BackendFactory, EmbeddingBackend, create_backend
from .cuda_utils import (
    CudaDeviceInfo,
    CudaRequiredError,
    cleanup_cuda_memory,
    collect_runtime_versions,
    read_cuda_peak_stats,
    require_cuda,
    reset_cuda_peak_stats,
    seed_everything,
)
from .io_schema import (
    ImageRecord,
    Modality,
    TextRecord,
    atomic_write_json,
    detect_corpus_modality,
    load_image_jsonl,
    load_text_jsonl,
    read_rankings_jsonl,
    sha256_file,
    sha256_records_slice,
    write_rankings_jsonl,
)
from .models import MODEL_REGISTRY, ModelSpec, get_model_spec
from .scoring import (
    DEFAULT_MAXSIM_ELEMENT_BUDGET,
    build_query_rankings,
    score_indices,
)
from .storage import (
    IndexRole,
    IntegrityError,
    StorageDtype,
    atomic_save_npy,
    load_embedding_index,
    merge_shards_to_index,
    verify_index_dir,
    verify_shard,
    write_dense_shard,
    write_late_shard,
)

logger = logging.getLogger("retrieval.gpu.worker")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_provenance(start_dir: Path) -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(start_dir),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(start_dir),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return {"git_commit": commit, "git_dirty": bool(dirty_out)}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def _clean_stale_tmp_files(directory: Path) -> None:
    if not directory.is_dir():
        return
    for item in directory.iterdir():
        if item.is_file() and item.name.endswith(".tmp"):
            item.unlink(missing_ok=True)


@dataclass
class EncodeCollectionResult:
    index_dir: Path
    index_meta: dict[str, Any]
    shards_total: int
    shards_resumed: int
    shards_computed: int
    oom_retries: int
    final_batch_size: int
    elapsed_sec: float


def encode_records_sharded(
    records: Sequence[TextRecord | ImageRecord],
    *,
    backend: EmbeddingBackend,
    modality: Modality,
    role: IndexRole,
    output_root: Path,
    source_jsonl_sha256: str,
    shard_size: int,
    batch_size: int,
    storage_dtype: StorageDtype,
    allow_oom_backoff: bool = True,
    recompute_corrupted: bool = False,
) -> EncodeCollectionResult:
    """Kodiert Datensätze in fortsetzbare Shards mit SHA-256-Prüfung und baut Live-Index."""
    if shard_size <= 0:
        raise ValueError(f"shard_size muss > 0 sein, erhalten: {shard_size}")
    if batch_size <= 0:
        raise ValueError(f"batch_size muss > 0 sein, erhalten: {batch_size}")
    if role == "query" and modality != "text":
        raise ValueError("Queries unterstützen ausschließlich Text-Modalität.")

    spec = backend.spec
    shards_root = output_root / "shards" / role
    index_dir = output_root / ("queries" if role == "query" else "corpus")
    shards_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    shard_dirs: list[Path] = []
    shards_resumed = 0
    shards_computed = 0
    total_oom_retries = 0
    current_batch_size = batch_size

    total = len(records)
    num_shards = (total + shard_size - 1) // shard_size

    for shard_idx in range(num_shards):
        start_row = shard_idx * shard_size
        end_row = min(start_row + shard_size, total)
        slice_records = records[start_row:end_row]
        slice_ids = [r.id for r in slice_records]
        slice_sha = sha256_records_slice(slice_records)

        shard_dir = shards_root / f"shard_{shard_idx:05d}"
        shard_dirs.append(shard_dir)
        _clean_stale_tmp_files(shard_dir)

        meta_path = shard_dir / "shard_meta.json"
        if meta_path.is_file():
            try:
                verify_shard(
                    shard_dir,
                    expected_spec=spec,
                    expected_modality=modality,
                    expected_role=role,
                    expected_storage_dtype=storage_dtype,
                    expected_count=len(slice_records),
                    expected_input_slice_sha256=slice_sha,
                    check_arrays=True,
                )
                shards_resumed += 1
                logger.info(
                    "[%s] Shard %d/%d (%d Einträge) verifiziert & übersprungen (Resume).",
                    role,
                    shard_idx + 1,
                    num_shards,
                    len(slice_records),
                )
                continue
            except IntegrityError as exc:
                if not recompute_corrupted:
                    raise IntegrityError(
                        f"Vorhandener Shard {shard_dir} ist beschädigt oder passt nicht zur Eingabe: {exc}. "
                        "Mit --recompute-corrupted kann der betroffene Shard neu berechnet werden."
                    ) from exc
                logger.warning(
                    "[%s] Beschädigter Shard %s wird neu berechnet (--recompute-corrupted): %s",
                    role,
                    shard_dir,
                    exc,
                )
                shutil.rmtree(shard_dir, ignore_errors=True)

        shard_t0 = time.perf_counter()
        if role == "query":
            texts = [r.text for r in slice_records if isinstance(r, TextRecord)]
            vectors, current_batch_size, oom_retries = backend.encode_queries(
                texts,
                batch_size=current_batch_size,
                allow_oom_backoff=allow_oom_backoff,
            )
        elif modality == "text":
            texts = [r.text for r in slice_records if isinstance(r, TextRecord)]
            vectors, current_batch_size, oom_retries = backend.encode_text_documents(
                texts,
                batch_size=current_batch_size,
                allow_oom_backoff=allow_oom_backoff,
            )
        else:
            img_paths = [r.image_path for r in slice_records if isinstance(r, ImageRecord)]
            vectors, current_batch_size, oom_retries = backend.encode_image_documents(
                img_paths,
                batch_size=current_batch_size,
                allow_oom_backoff=allow_oom_backoff,
            )
        total_oom_retries += oom_retries
        shard_elapsed = time.perf_counter() - shard_t0

        if spec.family == "dense":
            assert isinstance(vectors, np.ndarray)
            write_dense_shard(
                shard_dir,
                shard_index=shard_idx,
                start_row=start_row,
                ids=slice_ids,
                embeddings=vectors,
                spec=spec,
                modality=modality,
                role=role,
                inference_dtype=backend.inference_dtype,
                storage_dtype=storage_dtype,
                input_slice_sha256=slice_sha,
                elapsed_sec=shard_elapsed,
            )
        else:
            assert isinstance(vectors, list)
            write_late_shard(
                shard_dir,
                shard_index=shard_idx,
                start_row=start_row,
                ids=slice_ids,
                token_list=vectors,
                spec=spec,
                modality=modality,
                role=role,
                inference_dtype=backend.inference_dtype,
                storage_dtype=storage_dtype,
                input_slice_sha256=slice_sha,
                elapsed_sec=shard_elapsed,
            )

        # Unmittelbare Rückprüfung jedes neu geschriebenen Shards
        verify_shard(
            shard_dir,
            expected_spec=spec,
            expected_modality=modality,
            expected_role=role,
            expected_storage_dtype=storage_dtype,
            expected_count=len(slice_records),
            expected_input_slice_sha256=slice_sha,
            check_arrays=False,
        )
        shards_computed += 1
        cleanup_cuda_memory(backend.device_info.device_index)
        logger.info(
            "[%s] Shard %d/%d (%d Einträge) in %.2fs abgeschlossen (batch_size=%d).",
            role,
            shard_idx + 1,
            num_shards,
            len(slice_records),
            shard_elapsed,
            current_batch_size,
        )

    index_meta = merge_shards_to_index(
        shard_dirs,
        index_dir,
        spec=spec,
        modality=modality,
        role=role,
        inference_dtype=backend.inference_dtype,
        storage_dtype=storage_dtype,
        source_jsonl_sha256=source_jsonl_sha256,
    )
    elapsed_sec = time.perf_counter() - t0
    return EncodeCollectionResult(
        index_dir=index_dir,
        index_meta=index_meta,
        shards_total=num_shards,
        shards_resumed=shards_resumed,
        shards_computed=shards_computed,
        oom_retries=total_oom_retries,
        final_batch_size=current_batch_size,
        elapsed_sec=elapsed_sec,
    )


def run_embedding_job(
    *,
    model_key: str,
    corpus_jsonl: Path,
    output_dir: Path,
    query_jsonl: Path | None = None,
    modality: Modality | None = None,
    image_root: Path | None = None,
    device: str = "cuda:0",
    dtype: str | None = None,
    storage_dtype: StorageDtype | None = None,
    attn_implementation: str = "auto",
    image_longest_edge: int | None = None,
    batch_size: int | None = None,
    query_batch_size: int = 16,
    shard_size: int | None = None,
    top_k: int = 0,
    save_score_matrix: bool = False,
    maxsim_element_budget: int = DEFAULT_MAXSIM_ELEMENT_BUDGET,
    seed: int = 42,
    allow_oom_backoff: bool = True,
    recompute_corrupted: bool = False,
    cuda_memory_fraction: float | None = None,
    cuda_alloc_conf: str | None = "expandable_segments:True",
    local_files_only: bool = False,
    cache_dir: str | None = None,
    run_id: str | None = None,
    backend_factory: BackendFactory = create_backend,
    use_cuda_scoring: bool = True,
) -> dict[str, Any]:
    """Führt einen vollständigen, fortsetzbaren GPU-Embedding- und Ranking-Lauf aus.

    Schreibt:
    - ``<output_dir>/shards/{document,query}/shard_XXXXX/`` (fortsetzbare Shards)
    - ``<output_dir>/corpus/`` (zusammengeführter Live-Retrieval-Index)
    - ``<output_dir>/queries/`` (falls ``query_jsonl`` angegeben)
    - ``<output_dir>/rankings.jsonl`` (falls ``query_jsonl`` angegeben)
    - ``<output_dir>/manifest.json`` (vollständige Provenienz, ohne Kostenlogs)
    """
    spec = get_model_spec(model_key)
    resolved_modality: Modality = modality or detect_corpus_modality(corpus_jsonl)
    resolved_storage_dtype: StorageDtype = storage_dtype or spec.default_storage_dtype  # type: ignore[assignment]
    resolved_batch_size = batch_size if batch_size is not None else (2 if resolved_modality == "image" else 16)
    resolved_shard_size = shard_size if shard_size is not None else (128 if resolved_modality == "image" else 512)
    resolved_image_root = (image_root or corpus_jsonl.parent).resolve()

    created_at = _utc_now_iso()
    effective_run_id = run_id or f"embed-{spec.key}-{resolved_modality}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Eingaben strikt vor GPU-Initialisierung validieren (Fail-Fast)
    corpus_sha = sha256_file(corpus_jsonl)
    if resolved_modality == "text":
        corpus_records: list[TextRecord | ImageRecord] = list(load_text_jsonl(corpus_jsonl))
    else:
        corpus_records = list(load_image_jsonl(corpus_jsonl, resolved_image_root))

    query_records: list[TextRecord] | None = None
    query_sha: str | None = None
    if query_jsonl is not None:
        query_sha = sha256_file(query_jsonl)
        query_records = load_text_jsonl(query_jsonl)

    aborts: list[dict[str, Any]] = []
    t_total_start = time.perf_counter()
    seed_everything(seed, cuda_available=True)

    backend: EmbeddingBackend | None = None
    corpus_res: EncodeCollectionResult | None = None
    query_res: EncodeCollectionResult | None = None
    rankings_sha: str | None = None
    scores_npy_sha: str | None = None
    scoring_sec: float = 0.0
    device_info: CudaDeviceInfo | None = None
    peak_stats: dict[str, int] = {"peak_vram_allocated_bytes": 0, "peak_vram_reserved_bytes": 0}

    try:
        backend = backend_factory(
            spec.key,
            device=device,
            dtype=dtype,
            attn_implementation=attn_implementation,
            image_longest_edge=image_longest_edge,
            cuda_memory_fraction=cuda_memory_fraction,
            cuda_alloc_conf=cuda_alloc_conf,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        device_info = backend.device_info
        reset_cuda_peak_stats(device_info.device_index)

        corpus_res = encode_records_sharded(
            corpus_records,
            backend=backend,
            modality=resolved_modality,
            role="document",
            output_root=output_dir,
            source_jsonl_sha256=corpus_sha,
            shard_size=resolved_shard_size,
            batch_size=resolved_batch_size,
            storage_dtype=resolved_storage_dtype,
            allow_oom_backoff=allow_oom_backoff,
            recompute_corrupted=recompute_corrupted,
        )

        if query_records is not None and query_sha is not None:
            query_res = encode_records_sharded(
                query_records,
                backend=backend,
                modality="text",
                role="query",
                output_root=output_dir,
                source_jsonl_sha256=query_sha,
                shard_size=max(resolved_shard_size, len(query_records)),
                batch_size=query_batch_size,
                storage_dtype=resolved_storage_dtype,
                allow_oom_backoff=allow_oom_backoff,
                recompute_corrupted=recompute_corrupted,
            )

        peak_stats = read_cuda_peak_stats(device_info.device_index)
        # Modell vor dem Scoring freigeben, um maximalen VRAM für chunked MaxSim bereitzustellen
        backend.close()
        backend = None

        if query_res is not None:
            t_score_start = time.perf_counter()
            corpus_idx = load_embedding_index(corpus_res.index_dir, verify=True, mmap=True)
            query_idx = load_embedding_index(query_res.index_dir, verify=True, mmap=True)
            try:
                scores_mat = score_indices(
                    query_idx,
                    corpus_idx,
                    use_cuda=use_cuda_scoring,
                    device=device_info.device,
                    maxsim_element_budget=maxsim_element_budget,
                )
                rankings = build_query_rankings(scores_mat, query_idx.ids, corpus_idx, top_k=top_k)
                rankings_path = output_dir / "rankings.jsonl"
                rankings_sha = write_rankings_jsonl(rankings_path, rankings)
                if save_score_matrix:
                    scores_npy_sha = atomic_save_npy(output_dir / "scores.npy", scores_mat)
            finally:
                corpus_idx.close()
                query_idx.close()
            scoring_sec = time.perf_counter() - t_score_start
            post_score_peak = read_cuda_peak_stats(device_info.device_index)
            peak_stats = {
                "peak_vram_allocated_bytes": max(
                    peak_stats["peak_vram_allocated_bytes"],
                    post_score_peak["peak_vram_allocated_bytes"],
                ),
                "peak_vram_reserved_bytes": max(
                    peak_stats["peak_vram_reserved_bytes"],
                    post_score_peak["peak_vram_reserved_bytes"],
                ),
            }
            cleanup_cuda_memory(device_info.device_index)

    except Exception as exc:
        aborts.append(
            {
                "timestamp_utc": _utc_now_iso(),
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )
        _write_manifest(
            output_dir=output_dir,
            run_id=effective_run_id,
            status="aborted",
            created_at=created_at,
            spec=spec,
            backend=backend,
            device_info=device_info,
            peak_stats=peak_stats,
            corpus_jsonl=corpus_jsonl,
            corpus_sha=corpus_sha,
            corpus_count=len(corpus_records),
            query_jsonl=query_jsonl,
            query_sha=query_sha,
            query_count=len(query_records) if query_records is not None else 0,
            image_root=resolved_image_root if resolved_modality == "image" else None,
            modality=resolved_modality,
            seed=seed,
            batch_size=resolved_batch_size,
            query_batch_size=query_batch_size,
            shard_size=resolved_shard_size,
            top_k=top_k,
            storage_dtype=resolved_storage_dtype,
            inference_dtype=backend.inference_dtype if backend is not None else (dtype or spec.default_inference_dtype),
            attn_implementation=backend.attn_implementation if backend is not None else attn_implementation,
            image_longest_edge=image_longest_edge or spec.default_image_longest_edge,
            maxsim_element_budget=maxsim_element_budget,
            allow_oom_backoff=allow_oom_backoff,
            cuda_memory_fraction=cuda_memory_fraction,
            cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", cuda_alloc_conf),
            corpus_res=corpus_res,
            query_res=query_res,
            rankings_sha=rankings_sha,
            scores_npy_sha=scores_npy_sha,
            scoring_sec=scoring_sec,
            total_sec=time.perf_counter() - t_total_start,
            aborts=aborts,
        )
        raise
    finally:
        if backend is not None:
            backend.close()

    return _write_manifest(
        output_dir=output_dir,
        run_id=effective_run_id,
        status="completed",
        created_at=created_at,
        spec=spec,
        backend=None,
        device_info=device_info,
        peak_stats=peak_stats,
        corpus_jsonl=corpus_jsonl,
        corpus_sha=corpus_sha,
        corpus_count=len(corpus_records),
        query_jsonl=query_jsonl,
        query_sha=query_sha,
        query_count=len(query_records) if query_records is not None else 0,
        image_root=resolved_image_root if resolved_modality == "image" else None,
        modality=resolved_modality,
        seed=seed,
        batch_size=resolved_batch_size,
        query_batch_size=query_batch_size,
        shard_size=resolved_shard_size,
        top_k=top_k,
        storage_dtype=resolved_storage_dtype,
        inference_dtype=corpus_res.index_meta["inference_dtype"] if corpus_res else (dtype or spec.default_inference_dtype),
        attn_implementation=attn_implementation,
        image_longest_edge=image_longest_edge or spec.default_image_longest_edge,
        maxsim_element_budget=maxsim_element_budget,
        allow_oom_backoff=allow_oom_backoff,
        cuda_memory_fraction=cuda_memory_fraction,
        cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", cuda_alloc_conf),
        corpus_res=corpus_res,
        query_res=query_res,
        rankings_sha=rankings_sha,
        scores_npy_sha=scores_npy_sha,
        scoring_sec=scoring_sec,
        total_sec=time.perf_counter() - t_total_start,
        aborts=aborts,
    )


def _write_manifest(
    *,
    output_dir: Path,
    run_id: str,
    status: str,
    created_at: str,
    spec: ModelSpec,
    backend: EmbeddingBackend | None,
    device_info: CudaDeviceInfo | None,
    peak_stats: dict[str, int],
    corpus_jsonl: Path,
    corpus_sha: str,
    corpus_count: int,
    query_jsonl: Path | None,
    query_sha: str | None,
    query_count: int,
    image_root: Path | None,
    modality: Modality,
    seed: int,
    batch_size: int,
    query_batch_size: int,
    shard_size: int,
    top_k: int,
    storage_dtype: StorageDtype,
    inference_dtype: str,
    attn_implementation: str,
    image_longest_edge: int | None,
    maxsim_element_budget: int,
    allow_oom_backoff: bool,
    cuda_memory_fraction: float | None,
    cuda_alloc_conf: str | None,
    corpus_res: EncodeCollectionResult | None,
    query_res: EncodeCollectionResult | None,
    rankings_sha: str | None,
    scores_npy_sha: str | None,
    scoring_sec: float,
    total_sec: float,
    aborts: list[dict[str, Any]],
) -> dict[str, Any]:
    git_info = _git_provenance(Path(__file__).resolve().parent)
    versions = collect_runtime_versions()

    manifest: dict[str, Any] = {
        "schema_version": "cardiocite-embed-manifest-v1",
        "run_id": run_id,
        "status": status,
        "created_at_utc": created_at,
        "completed_at_utc": _utc_now_iso(),
        **git_info,
        "model": {
            "model_key": spec.key,
            "hf_repo_id": spec.hf_repo_id,
            "hf_revision": spec.hf_revision,
            "license": spec.license_name,
            "family": spec.family,
            "mode": spec.mode,
            "similarity_fn": spec.similarity_fn,
            "embedding_dim": spec.embedding_dim,
            "inference_dtype": inference_dtype,
            "storage_dtype": storage_dtype,
            "attn_implementation": backend.attn_implementation if backend is not None else attn_implementation,
            "image_longest_edge": image_longest_edge,
            "primary_sources": list(spec.primary_sources),
        },
        "inputs": {
            "modality": modality,
            "corpus_path": str(corpus_jsonl),
            "corpus_sha256": corpus_sha,
            "corpus_count": corpus_count,
            "query_path": str(query_jsonl) if query_jsonl is not None else None,
            "query_sha256": query_sha,
            "query_count": query_count,
            "image_root": str(image_root) if image_root is not None else None,
        },
        "parameters": {
            "seed": seed,
            "batch_size": batch_size,
            "query_batch_size": query_batch_size,
            "shard_size": shard_size,
            "top_k": top_k,
            "maxsim_element_budget": maxsim_element_budget,
            "allow_oom_backoff": allow_oom_backoff,
            "cuda_memory_fraction": cuda_memory_fraction,
            "cuda_alloc_conf": cuda_alloc_conf,
        },
        "hardware": {
            "device": device_info.device if device_info else None,
            "gpu_name": device_info.gpu_name if device_info else None,
            "compute_capability": device_info.compute_capability if device_info else None,
            "vram_total_bytes": device_info.vram_total_bytes if device_info else None,
            "cuda_version": device_info.cuda_version if device_info else None,
            "bf16_supported": device_info.bf16_supported if device_info else None,
            **peak_stats,
            **versions,
        },
        "timing": {
            "corpus_encode_sec": round(corpus_res.elapsed_sec, 4) if corpus_res else 0.0,
            "query_encode_sec": round(query_res.elapsed_sec, 4) if query_res else 0.0,
            "scoring_sec": round(scoring_sec, 4),
            "total_sec": round(total_sec, 4),
        },
        "resume": {
            "corpus_shards_total": corpus_res.shards_total if corpus_res else 0,
            "corpus_shards_resumed": corpus_res.shards_resumed if corpus_res else 0,
            "corpus_shards_computed": corpus_res.shards_computed if corpus_res else 0,
            "corpus_oom_retries": corpus_res.oom_retries if corpus_res else 0,
            "corpus_final_batch_size": corpus_res.final_batch_size if corpus_res else batch_size,
            "query_shards_total": query_res.shards_total if query_res else 0,
            "query_shards_resumed": query_res.shards_resumed if query_res else 0,
            "query_shards_computed": query_res.shards_computed if query_res else 0,
            "query_oom_retries": query_res.oom_retries if query_res else 0,
        },
        "aborts": aborts,
        "artifacts": {
            "corpus_index_dir": str(corpus_res.index_dir) if corpus_res else None,
            "corpus_index_meta_sha256": sha256_file(corpus_res.index_dir / "index_meta.json")
            if corpus_res
            else None,
            "query_index_dir": str(query_res.index_dir) if query_res else None,
            "query_index_meta_sha256": sha256_file(query_res.index_dir / "index_meta.json")
            if query_res
            else None,
            "rankings_jsonl": str(output_dir / "rankings.jsonl") if rankings_sha else None,
            "rankings_jsonl_sha256": rankings_sha,
            "scores_npy": str(output_dir / "scores.npy") if scores_npy_sha else None,
            "scores_npy_sha256": scores_npy_sha,
        },
    }
    atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest


def verify_run_dir(run_dir: Path) -> dict[str, Any]:
    """Prüft alle Artefakte eines abgeschlossenen Embedding-Verzeichnisses end-to-end."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise IntegrityError(f"manifest.json fehlt: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise IntegrityError(f"Lauf nicht abgeschlossen: status={manifest.get('status')}")

    report: dict[str, Any] = {"run_dir": str(run_dir), "status": "ok", "checks": []}

    corpus_dir = run_dir / "corpus"
    corpus_meta = verify_index_dir(corpus_dir, check_arrays=True)
    expected_corpus_meta_sha = manifest["artifacts"].get("corpus_index_meta_sha256")
    actual_corpus_meta_sha = sha256_file(corpus_dir / "index_meta.json")
    if expected_corpus_meta_sha and actual_corpus_meta_sha != expected_corpus_meta_sha:
        raise IntegrityError("corpus/index_meta.json SHA-256 stimmt nicht mit manifest.json überein.")
    report["checks"].append({"target": "corpus", "num_items": corpus_meta["num_items"], "status": "ok"})

    query_dir = run_dir / "queries"
    if manifest["artifacts"].get("query_index_dir") is not None:
        query_meta = verify_index_dir(query_dir, check_arrays=True)
        expected_q_sha = manifest["artifacts"].get("query_index_meta_sha256")
        if expected_q_sha and sha256_file(query_dir / "index_meta.json") != expected_q_sha:
            raise IntegrityError("queries/index_meta.json SHA-256 stimmt nicht mit manifest.json überein.")
        report["checks"].append({"target": "queries", "num_items": query_meta["num_items"], "status": "ok"})

    rankings_sha = manifest["artifacts"].get("rankings_jsonl_sha256")
    if rankings_sha is not None:
        rankings_path = run_dir / "rankings.jsonl"
        if not rankings_path.is_file() or sha256_file(rankings_path) != rankings_sha:
            raise IntegrityError("rankings.jsonl fehlt oder SHA-256-Prüfung fehlgeschlagen.")
        parsed = read_rankings_jsonl(rankings_path)
        report["checks"].append({"target": "rankings.jsonl", "num_queries": len(parsed), "status": "ok"})

    # Auch alle vorhandenen Shards prüfen
    for role_name in ("document", "query"):
        role_shards_dir = run_dir / "shards" / role_name
        if role_shards_dir.is_dir():
            shard_paths = sorted(p for p in role_shards_dir.iterdir() if p.is_dir() and p.name.startswith("shard_"))
            for sp in shard_paths:
                verify_shard(sp, check_arrays=False)
            report["checks"].append(
                {"target": f"shards/{role_name}", "count": len(shard_paths), "status": "ok"}
            )

    return report


def run_preflight(*, device: str = "cuda:0", min_vram_gb: float = 20.0) -> dict[str, Any]:
    """Fail-Fast-Umgebungsprüfung für Vast.ai-GPU-Instanzen."""
    info = require_cuda(device)
    versions = collect_runtime_versions()
    missing = [
        k
        for k in ("torch_version", "transformers_version", "sentence_transformers_version", "pillow_version")
        if versions.get(k) is None
    ]
    if missing:
        raise RuntimeError(f"Fehlende Pflichtpakete: {', '.join(missing)}")

    vram_gb = info.vram_total_bytes / (1024**3)
    if vram_gb < min_vram_gb:
        raise RuntimeError(
            f"VRAM ({vram_gb:.1f} GiB auf {info.gpu_name}) unterhalb des Minimums ({min_vram_gb:.1f} GiB)."
        )

    # Prüfe MultiVectorEncoder-Verfügbarkeit (sentence-transformers >= 6.0.0)
    import sentence_transformers  # type: ignore[import-not-found]

    if not hasattr(sentence_transformers, "MultiVectorEncoder"):
        raise RuntimeError(
            "sentence_transformers.MultiVectorEncoder fehlt; benötigt sentence-transformers>=6.0.0."
        )

    disk = shutil.disk_usage(Path.cwd())
    return {
        "status": "ok",
        "device": info.device,
        "gpu_name": info.gpu_name,
        "compute_capability": info.compute_capability,
        "vram_gib": round(vram_gb, 2),
        "bf16_supported": info.bf16_supported,
        "cuda_version": info.cuda_version,
        "free_disk_gib": round(disk.free / (1024**3), 2),
        "versions": versions,
        "pinned_models": {
            k: {"repo": s.hf_repo_id, "revision": s.hf_revision, "mode": s.mode}
            for k, s in MODEL_REGISTRY.items()
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m retrieval.gpu.worker",
        description="CardioCite GPU-Embedding-Worker (CUDA zwingend, keine CPU-Inferenz).",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="command", required=True)

    # preflight
    p_pre = sub.add_parser("preflight", help="Prüft CUDA, VRAM, Pakete und Speicherplatz.")
    p_pre.add_argument("--device", default="cuda:0")
    p_pre.add_argument("--min-vram-gb", type=float, default=20.0)

    # run (end-to-end)
    p_run = sub.add_parser("run", help="Kodiert Korpus (+ Queries), speichert Live-Indizes und rankings.jsonl.")
    _add_encode_args(p_run)
    p_run.add_argument("--queries", type=Path, default=None, help="Optional: Query-JSONL {id, text}.")
    p_run.add_argument("--query-batch-size", type=int, default=16)
    p_run.add_argument("--top-k", type=int, default=0, help="0 = exaktes vollständiges Ranking aller Kandidaten.")
    p_run.add_argument("--save-score-matrix", action="store_true", help="Speichert zusätzlich scores.npy (float32).")
    p_run.add_argument("--maxsim-element-budget", type=int, default=DEFAULT_MAXSIM_ELEMENT_BUDGET)

    # encode (nur Korpus oder Queries)
    p_enc = sub.add_parser("encode", help="Kodiert ausschließlich Korpus-JSONL in Shards + Live-Index.")
    _add_encode_args(p_enc)

    # score (aus gespeicherten Indizes)
    p_sc = sub.add_parser("score", help="Berechnet exakte Ähnlichkeiten/Rankings aus gespeicherten Indizes.")
    p_sc.add_argument("--corpus-index", type=Path, required=True)
    p_sc.add_argument("--query-index", type=Path, required=True)
    p_sc.add_argument("--rankings-out", type=Path, required=True)
    p_sc.add_argument("--scores-npy-out", type=Path, default=None)
    p_sc.add_argument("--top-k", type=int, default=0)
    p_sc.add_argument("--device", default="cuda:0")
    p_sc.add_argument("--maxsim-element-budget", type=int, default=DEFAULT_MAXSIM_ELEMENT_BUDGET)
    p_sc.add_argument(
        "--allow-cpu-scoring",
        action="store_true",
        help="Nur für Offline-Scoring bereits gespeicherter Vektoren ohne GPU (keine Modell-Inferenz).",
    )

    # verify
    p_ver = sub.add_parser("verify", help="Verifiziert Integrität eines Embedding-Ausgabeverzeichnisses.")
    p_ver.add_argument("--run-dir", type=Path, required=True)

    return parser


def _add_encode_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="Modellschlüssel: nemotron-3.5-embed-8b | pplx-embed-v2-late-9b")
    p.add_argument("--corpus", type=Path, required=True, help="Korpus-JSONL ({id,text} oder {id,image}).")
    p.add_argument("--output-dir", type=Path, required=True, help="Zielordner (z. B. build/embed-<id>).")
    p.add_argument("--modality", choices=["text", "image"], default=None, help="Automatisch erkannt falls leer.")
    p.add_argument("--image-root", type=Path, default=None, help="Basisordner für relative Bildpfade.")
    p.add_argument("--device", default="cuda:0", help="Zwingend CUDA (z. B. cuda:0).")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default=None)
    p.add_argument("--storage-dtype", choices=["float16", "float32"], default=None)
    p.add_argument("--attn", default="auto", choices=["auto", "flash_attention_2", "sdpa", "eager"])
    p.add_argument("--image-longest-edge", type=int, default=None, help="Nur Nemotron (224..1540, Standard 1120).")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--shard-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-oom-backoff", action="store_true")
    p.add_argument("--recompute-corrupted", action="store_true")
    p.add_argument("--cuda-memory-fraction", type=float, default=None)
    p.add_argument("--cuda-alloc-conf", default="expandable_segments:True")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--run-id", default=None)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.command == "preflight":
            out = run_preflight(device=args.device, min_vram_gb=args.min_vram_gb)
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0

        if args.command == "verify":
            out = verify_run_dir(args.run_dir)
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0

        if args.command == "score":
            use_cuda = not args.allow_cpu_scoring
            if use_cuda:
                info = require_cuda(args.device)
                eff_device = info.device
            else:
                eff_device = "cpu"
            corpus_idx = load_embedding_index(args.corpus_index, verify=True, mmap=True)
            query_idx = load_embedding_index(args.query_index, verify=True, mmap=True)
            try:
                scores_mat = score_indices(
                    query_idx,
                    corpus_idx,
                    use_cuda=use_cuda,
                    device=eff_device,
                    maxsim_element_budget=args.maxsim_element_budget,
                )
                rankings = build_query_rankings(scores_mat, query_idx.ids, corpus_idx, top_k=args.top_k)
                rankings_sha = write_rankings_jsonl(args.rankings_out, rankings)
                scores_sha = (
                    atomic_save_npy(args.scores_npy_out, scores_mat)
                    if args.scores_npy_out is not None
                    else None
                )
            finally:
                corpus_idx.close()
                query_idx.close()
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "queries": len(rankings),
                        "candidates": len(corpus_idx.ids),
                        "rankings_out": str(args.rankings_out),
                        "rankings_sha256": rankings_sha,
                        "scores_npy_sha256": scores_sha,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

        if args.command in {"run", "encode"}:
            manifest = run_embedding_job(
                model_key=args.model,
                corpus_jsonl=args.corpus,
                output_dir=args.output_dir,
                query_jsonl=args.queries if args.command == "run" else None,
                modality=args.modality,
                image_root=args.image_root,
                device=args.device,
                dtype=args.dtype,
                storage_dtype=args.storage_dtype,
                attn_implementation=args.attn,
                image_longest_edge=args.image_longest_edge,
                batch_size=args.batch_size,
                query_batch_size=args.query_batch_size if args.command == "run" else 16,
                shard_size=args.shard_size,
                top_k=args.top_k if args.command == "run" else 0,
                save_score_matrix=args.save_score_matrix if args.command == "run" else False,
                maxsim_element_budget=(
                    args.maxsim_element_budget if args.command == "run" else DEFAULT_MAXSIM_ELEMENT_BUDGET
                ),
                seed=args.seed,
                allow_oom_backoff=not args.no_oom_backoff,
                recompute_corrupted=args.recompute_corrupted,
                cuda_memory_fraction=args.cuda_memory_fraction,
                cuda_alloc_conf=args.cuda_alloc_conf,
                local_files_only=args.local_files_only,
                cache_dir=args.cache_dir,
                run_id=args.run_id,
            )
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
            return 0

        parser.error(f"Unbekannter Befehl: {args.command}")
        return 2
    except CudaRequiredError as exc:
        logger.error("CUDA-Prüfung fehlgeschlagen: %s", exc)
        return 10
    except IntegrityError as exc:
        logger.error("Integritätsprüfung fehlgeschlagen: %s", exc)
        return 11
    except Exception as exc:
        logger.exception("Lauf fehlgeschlagen: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
