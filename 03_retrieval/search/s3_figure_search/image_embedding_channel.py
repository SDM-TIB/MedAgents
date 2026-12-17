"""S2 · Slides 18–19 · Image embedding channel for CardioCite.

Supports both pre-specified open-weights models:
- ``nemotron-3.5-embed-8b`` (single-vector dense, cosine/dot, Pixtral vision encoder)
- ``pplx-embed-v2-late-9b`` (multi-vector late interaction, symmetric 9B/9B, token/patch MaxSim)

Use cases:
- ``pages`` (whole page image without OCR)
- ``figures`` (cropped figure image without OCR)

Text queries are searched against stored image embeddings in the same vector space or via
token/patch MaxSim. Any model inference strictly requires CUDA (no CPU inference).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from step2.s1_search_models.embedding_worker.backends import (
    BackendFactory,
    EmbeddingBackend,
    create_backend,
)
from step2.s1_search_models.embedding_worker.io_schema import QueryRanking, SearchHit, read_rankings_jsonl
from step2.s1_search_models.embedding_worker.scoring import (
    DEFAULT_MAXSIM_ELEMENT_BUDGET,
    score_single_query_live,
)
from step2.s1_search_models.embedding_worker.storage import (
    LoadedEmbeddingIndex,
    StorageDtype,
    load_embedding_index,
    verify_index_dir,
)
from step2.s1_search_models.embedding_worker.worker import main as worker_main
from step2.s1_search_models.embedding_worker.worker import run_embedding_job


class ImageEmbeddingChannel:
    """Search channel for stored page and figure-crop embeddings (dense or MaxSim)."""

    def __init__(
        self,
        index_dir: Path | str,
        *,
        device: str = "cuda:0",
        dtype: str | None = None,
        attn_implementation: str = "auto",
        verify_integrity: bool = True,
        mmap: bool = True,
        local_files_only: bool = False,
        cache_dir: str | None = None,
        backend_factory: BackendFactory = create_backend,
    ) -> None:
        self._index_dir = Path(index_dir)
        self._index: LoadedEmbeddingIndex = load_embedding_index(
            self._index_dir,
            verify=verify_integrity,
            mmap=mmap,
        )
        if self._index.modality != "image":
            self._index.close()
            raise ValueError(
                f"ImageEmbeddingChannel expects modality='image', but index {self._index_dir} "
                f"has modality='{self._index.modality}'."
            )
        self._device = device
        self._dtype = dtype
        self._attn_implementation = attn_implementation
        self._local_files_only = local_files_only
        self._cache_dir = cache_dir
        self._backend_factory = backend_factory
        self._backend: EmbeddingBackend | None = None

    @property
    def index_meta(self) -> dict[str, Any]:
        return dict(self._index.meta)

    @property
    def ids(self) -> list[str]:
        return list(self._index.ids)

    def verify(self) -> dict[str, Any]:
        """Check SHA-256 integrity, dimensions, finiteness and L2 normalization of the image index."""
        return verify_index_dir(self._index_dir, check_arrays=True)

    def _ensure_backend(self) -> EmbeddingBackend:
        if self._backend is None:
            self._backend = self._backend_factory(
                self._index.model_key,
                device=self._device,
                dtype=self._dtype,
                attn_implementation=self._attn_implementation,
                local_files_only=self._local_files_only,
                cache_dir=self._cache_dir,
            )
        return self._backend

    def encode_query(self, query_text: str) -> np.ndarray:
        """Encode exactly one text query on CUDA (no image queries, no CPU inference)."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query_text must be a non-empty string.")
        backend = self._ensure_backend()
        encoded, _, _ = backend.encode_queries([query_text], batch_size=1)
        if isinstance(encoded, list):
            return np.asarray(encoded[0], dtype=np.float32)
        return np.asarray(encoded[0], dtype=np.float32)

    def search_by_vector(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 10,
        use_cuda: bool = False,
        maxsim_element_budget: int = DEFAULT_MAXSIM_ELEMENT_BUDGET,
    ) -> list[SearchHit]:
        """Exact live search against the loaded image index using an encoded query vector."""
        hits = score_single_query_live(
            query_vector,
            self._index,
            top_k=top_k,
            use_cuda=use_cuda,
            device=self._device,
            maxsim_element_budget=maxsim_element_budget,
        )
        return list(hits)

    def search_precomputed_query(
        self,
        query_id: str,
        query_index_dir: Path | str,
        *,
        top_k: int = 10,
        use_cuda: bool = False,
        verify_query_index: bool = True,
        maxsim_element_budget: int = DEFAULT_MAXSIM_ELEMENT_BUDGET,
    ) -> list[SearchHit]:
        """Search using a precomputed query vector from ``query_index_dir``."""
        q_idx = load_embedding_index(Path(query_index_dir), verify=verify_query_index, mmap=True)
        try:
            if (
                q_idx.hf_repo_id != self._index.hf_repo_id
                or q_idx.hf_revision != self._index.hf_revision
            ):
                raise ValueError(
                    "Model/revision mismatch between query index and image corpus index: "
                    f"{q_idx.hf_repo_id}@{q_idx.hf_revision} vs. "
                    f"{self._index.hf_repo_id}@{self._index.hf_revision}"
                )
            q_vec = q_idx.get_vector(query_id)
        finally:
            q_idx.close()
        return self.search_by_vector(
            q_vec,
            top_k=top_k,
            use_cuda=use_cuda,
            maxsim_element_budget=maxsim_element_budget,
        )

    def search(
        self,
        query_text: str,
        *,
        top_k: int = 10,
        use_cuda_scoring: bool = True,
        maxsim_element_budget: int = DEFAULT_MAXSIM_ELEMENT_BUDGET,
    ) -> list[SearchHit]:
        """Encode ``query_text`` live on CUDA and return the exact top-K image hits."""
        q_vec = self.encode_query(query_text)
        return self.search_by_vector(
            q_vec,
            top_k=top_k,
            use_cuda=use_cuda_scoring,
            maxsim_element_budget=maxsim_element_budget,
        )

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        self._index.close()

    def __enter__(self) -> ImageEmbeddingChannel:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def load_rankings(rankings_jsonl: Path | str) -> list[QueryRanking]:
    """Read an exported ``rankings.jsonl`` for downstream metrics and RRF fusion."""
    return read_rankings_jsonl(Path(rankings_jsonl))


def run_image_embedding_channel(
    *,
    model_key: str,
    corpus_jsonl: Path | str,
    image_root: Path | str,
    output_dir: Path | str,
    query_jsonl: Path | str | None = None,
    device: str = "cuda:0",
    dtype: str | None = None,
    storage_dtype: StorageDtype | None = None,
    image_longest_edge: int | None = None,
    batch_size: int = 2,
    query_batch_size: int = 16,
    shard_size: int = 128,
    top_k: int = 0,
    seed: int = 42,
    backend_factory: BackendFactory = create_backend,
    use_cuda_scoring: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the complete GPU image embedding channel (page images or crops)."""
    return run_embedding_job(
        model_key=model_key,
        corpus_jsonl=Path(corpus_jsonl),
        image_root=Path(image_root),
        output_dir=Path(output_dir),
        query_jsonl=Path(query_jsonl) if query_jsonl is not None else None,
        modality="image",
        device=device,
        dtype=dtype,
        storage_dtype=storage_dtype,
        image_longest_edge=image_longest_edge,
        batch_size=batch_size,
        query_batch_size=query_batch_size,
        shard_size=shard_size,
        top_k=top_k,
        seed=seed,
        backend_factory=backend_factory,
        use_cuda_scoring=use_cuda_scoring,
        **kwargs,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``query`` (live search) or ``run`` (delegates to the worker with ``--modality image``)."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "run":
        return worker_main(["run", "--modality", "image", *args_list[1:]])

    parser = argparse.ArgumentParser(
        prog="python3 -m step2.s3_figure_search.image_embedding_channel",
        description="Image embedding channel (live query on CUDA or 'run' for GPU indexing).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_q = sub.add_parser("query", help="Searches a text query live (CUDA) against an image index.")
    p_q.add_argument("--index-dir", type=Path, required=True)
    p_q.add_argument("--text", required=True)
    p_q.add_argument("--top-k", type=int, default=10)
    p_q.add_argument("--device", default="cuda:0")
    p_q.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default=None)

    parsed = parser.parse_args(args_list)
    if parsed.command == "query":
        with ImageEmbeddingChannel(parsed.index_dir, device=parsed.device, dtype=parsed.dtype) as ch:
            hits = ch.search(parsed.text, top_k=parsed.top_k)
        print(json.dumps([h.to_dict() for h in hits], ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
