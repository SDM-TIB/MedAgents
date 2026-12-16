"""S2 · Slide 15 · Concrete CUDA inference backends for Nemotron-3.5-Embed-8B and pplx-embed-v2-late-9b.

Primary sources:
- ``nvidia/Nemotron-3.5-Embed-8B-BF16`` (rev ``a9e9f4e2bcfbebc07bfc37f415e90ec88e3ed894``):
  ``SentenceTransformer`` with ``encode_query`` (prefix ``query: ``) and ``encode_document``
  (prefix ``passage: ``), 4096-dim mean pooling + L2 norm, ``longest_edge`` 1120 (max. 1540).
- ``perplexity-ai/pplx-embed-v2-late-9b`` (rev ``e6f9fd05b69356dec68b9b15443d3e963f3d2c09``):
  ``MultiVectorEncoder`` (``sentence-transformers>=6.0.0``), strictly symmetric 9B/9B
  for ``encode_query`` (prefix ``[Q] ``) and ``encode_document`` (prefix ``[D] ``),
  128-dim token/patch vectors with ``MultiVectorMask`` + L2 norm. No mixed text+image batches.

Every backend enforces CUDA via ``require_cuda()`` — no CPU inference.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from step2.s1_search_models.embedding_worker.cuda_utils import (
    CudaDeviceInfo,
    cleanup_cuda_memory,
    require_cuda,
    run_with_oom_backoff,
)
from step2.s1_search_models.embedding_worker.models import (
    NEMOTRON_MODEL_KEY,
    PPLX_LATE_MODEL_KEY,
    ModelSpec,
    get_model_spec,
)

logger = logging.getLogger(__name__)


def _resolve_torch_dtype(dtype_name: str, device_info: CudaDeviceInfo) -> tuple[Any, str]:
    import torch  # type: ignore[import-not-found]

    norm = dtype_name.strip().lower()
    if norm == "bfloat16":
        if not device_info.bf16_supported:
            raise RuntimeError(
                f"GPU '{device_info.gpu_name}' (SM {device_info.compute_capability}) does not support bfloat16. "
                "Please choose --dtype float16 or float32, or use an Ampere+/Hopper+/Blackwell GPU."
            )
        return torch.bfloat16, "bfloat16"
    if norm == "float16":
        return torch.float16, "float16"
    if norm == "float32":
        return torch.float32, "float32"
    raise ValueError(f"Invalid inference dtype '{dtype_name}' (allowed: bfloat16, float16, float32).")


def _resolve_attn_implementation(requested: str, device_info: CudaDeviceInfo) -> str:
    """Select the attention backend; ``auto`` uses FlashAttention 2 if available, otherwise ``sdpa``."""
    norm = requested.strip().lower()
    if norm in {"flash_attention_2", "sdpa", "eager"}:
        return norm
    if norm != "auto":
        raise ValueError(
            f"Invalid attn_implementation '{requested}' (allowed: auto, flash_attention_2, sdpa, eager)."
        )
    major = int(device_info.compute_capability.split(".")[0])
    if major >= 8:
        try:
            import flash_attn  # type: ignore[import-not-found]  # noqa: F401

            return "flash_attention_2"
        except ImportError:
            pass
        try:
            import kernels  # type: ignore[import-not-found]  # noqa: F401

            return "flash_attention_2"
        except ImportError:
            pass
    return "sdpa"


def _load_rgb_images(paths: Sequence[Path]) -> list[Image.Image]:
    """Load images as in-memory RGB copies and close file descriptors immediately."""
    images: list[Image.Image] = []
    for path in paths:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            rgb.load()
            images.append(rgb)
    return images


def _close_images(images: Sequence[Image.Image]) -> None:
    for img in images:
        try:
            img.close()
        except Exception:
            pass


class EmbeddingBackend(ABC):
    """Common interface for pinned GPU embedding backends."""

    spec: ModelSpec
    device_info: CudaDeviceInfo
    inference_dtype: str
    attn_implementation: str

    @abstractmethod
    def encode_queries(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[np.ndarray | list[np.ndarray], int, int]:
        """Encode text queries. Returns ``(embeddings, final_batch_size, oom_retries)``."""

    @abstractmethod
    def encode_text_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[np.ndarray | list[np.ndarray], int, int]:
        """Encode text documents. Returns ``(embeddings, final_batch_size, oom_retries)``."""

    @abstractmethod
    def encode_image_documents(
        self,
        image_paths: Sequence[Path],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[np.ndarray | list[np.ndarray], int, int]:
        """Encode image documents (RGB). Returns ``(embeddings, final_batch_size, oom_retries)``."""

    @abstractmethod
    def close(self) -> None:
        """Release model weights and the CUDA cache."""


BackendFactory = Callable[..., EmbeddingBackend]


class NemotronDenseBackend(EmbeddingBackend):
    """CUDA backend for ``nvidia/Nemotron-3.5-Embed-8B-BF16`` (4096-dim, L2-normalized)."""

    def __init__(
        self,
        *,
        device: str = "cuda:0",
        dtype: str | None = None,
        attn_implementation: str = "auto",
        image_longest_edge: int | None = None,
        cuda_memory_fraction: float | None = None,
        cuda_alloc_conf: str | None = "expandable_segments:True",
        local_files_only: bool = False,
        cache_dir: str | None = None,
    ) -> None:
        self.spec = get_model_spec(NEMOTRON_MODEL_KEY)
        self.device_info = require_cuda(
            device,
            memory_fraction=cuda_memory_fraction,
            alloc_conf=cuda_alloc_conf,
        )
        req_dtype = dtype or self.spec.default_inference_dtype
        torch_dtype, self.inference_dtype = _resolve_torch_dtype(req_dtype, self.device_info)
        self.attn_implementation = _resolve_attn_implementation(attn_implementation, self.device_info)

        if image_longest_edge is not None:
            if not (224 <= image_longest_edge <= (self.spec.max_image_longest_edge or 1540)):
                raise ValueError(
                    f"image_longest_edge must be between 224 and {self.spec.max_image_longest_edge}, "
                    f"got: {image_longest_edge}"
                )
        self.image_longest_edge = image_longest_edge or self.spec.default_image_longest_edge

        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        model_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "attn_implementation": self.attn_implementation,
        }
        logger.info(
            "Loading %s@%s on %s (dtype=%s, attn=%s, longest_edge=%s)",
            self.spec.hf_repo_id,
            self.spec.hf_revision,
            self.device_info.device,
            self.inference_dtype,
            self.attn_implementation,
            self.image_longest_edge,
        )
        self._model = SentenceTransformer(
            self.spec.hf_repo_id,
            revision=self.spec.hf_revision,
            device=self.device_info.device,
            model_kwargs=model_kwargs,
            local_files_only=local_files_only,
            cache_folder=cache_dir,
        )
        self._model.eval()

        # Apply the optionally configured image resolution (up to 1540 px) to the PixtralImageProcessor
        if (
            self.image_longest_edge is not None
            and self.image_longest_edge != self.spec.default_image_longest_edge
        ):
            self._configure_image_longest_edge(self.image_longest_edge)

    def _configure_image_longest_edge(self, longest_edge: int) -> None:
        first_mod = self._model[0]
        processor = getattr(first_mod, "processor", None) or getattr(first_mod, "tokenizer", None)
        img_proc = getattr(processor, "image_processor", None)
        if img_proc is not None and hasattr(img_proc, "size") and isinstance(img_proc.size, dict):
            img_proc.size["longest_edge"] = int(longest_edge)
            logger.info("PixtralImageProcessor longest_edge set to %d px", longest_edge)

    def _encode_dense_items(
        self,
        items: Sequence[Any],
        *,
        is_query: bool,
        batch_size: int,
        allow_oom_backoff: bool,
        is_image_paths: bool = False,
    ) -> tuple[np.ndarray, int, int]:
        def _run_batch(batch: Sequence[Any]) -> list[np.ndarray]:
            loaded_images: list[Image.Image] | None = None
            try:
                if is_image_paths:
                    loaded_images = _load_rgb_images(batch)
                    # Per the Nemotron-3.5 model card, encode_document accepts [{"image": ...}] or PIL.Image
                    payload: list[Any] = [{"image": img} for img in loaded_images]
                else:
                    payload = list(batch)

                if is_query:
                    arr = self._model.encode_query(
                        payload,
                        batch_size=len(payload),
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                else:
                    arr = self._model.encode_document(
                        payload,
                        batch_size=len(payload),
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                mat = np.asarray(arr, dtype=np.float32)
                if mat.ndim == 1:
                    mat = mat[None, :]
                return [mat[i] for i in range(mat.shape[0])]
            finally:
                if loaded_images is not None:
                    _close_images(loaded_images)

        rows, final_bs, oom_retries = run_with_oom_backoff(
            items,
            batch_size,
            _run_batch,
            allow_backoff=allow_oom_backoff,
            device_index=self.device_info.device_index,
            on_oom=lambda old_bs, new_bs, exc: logger.warning(
                "CUDA OOM in NemotronDenseBackend: reducing batch_size %d -> %d (%s)",
                old_bs,
                new_bs,
                exc,
            ),
        )
        stacked = np.stack(rows, axis=0) if rows else np.zeros((0, self.spec.embedding_dim), dtype=np.float32)
        return stacked, final_bs, oom_retries

    def encode_queries(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[np.ndarray, int, int]:
        return self._encode_dense_items(
            texts,
            is_query=True,
            batch_size=batch_size,
            allow_oom_backoff=allow_oom_backoff,
            is_image_paths=False,
        )

    def encode_text_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[np.ndarray, int, int]:
        return self._encode_dense_items(
            texts,
            is_query=False,
            batch_size=batch_size,
            allow_oom_backoff=allow_oom_backoff,
            is_image_paths=False,
        )

    def encode_image_documents(
        self,
        image_paths: Sequence[Path],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[np.ndarray, int, int]:
        return self._encode_dense_items(
            image_paths,
            is_query=False,
            batch_size=batch_size,
            allow_oom_backoff=allow_oom_backoff,
            is_image_paths=True,
        )

    def close(self) -> None:
        if hasattr(self, "_model") and self._model is not None:
            del self._model
            self._model = None  # type: ignore[assignment]
        cleanup_cuda_memory(self.device_info.device_index)


class PplxLateBackend(EmbeddingBackend):
    """CUDA backend for ``perplexity-ai/pplx-embed-v2-late-9b`` (symmetric 9B/9B, 128-dim MaxSim)."""

    def __init__(
        self,
        *,
        device: str = "cuda:0",
        dtype: str | None = None,
        attn_implementation: str = "auto",
        cuda_memory_fraction: float | None = None,
        cuda_alloc_conf: str | None = "expandable_segments:True",
        local_files_only: bool = False,
        cache_dir: str | None = None,
    ) -> None:
        self.spec = get_model_spec(PPLX_LATE_MODEL_KEY)
        self.device_info = require_cuda(
            device,
            memory_fraction=cuda_memory_fraction,
            alloc_conf=cuda_alloc_conf,
        )
        req_dtype = dtype or self.spec.default_inference_dtype
        torch_dtype, self.inference_dtype = _resolve_torch_dtype(req_dtype, self.device_info)
        self.attn_implementation = _resolve_attn_implementation(attn_implementation, self.device_info)

        from sentence_transformers import MultiVectorEncoder  # type: ignore[import-not-found]

        model_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "attn_implementation": self.attn_implementation,
        }
        logger.info(
            "Loading %s@%s (symmetric 9B/9B) on %s (dtype=%s, attn=%s)",
            self.spec.hf_repo_id,
            self.spec.hf_revision,
            self.device_info.device,
            self.inference_dtype,
            self.attn_implementation,
        )
        self._model = MultiVectorEncoder(
            self.spec.hf_repo_id,
            revision=self.spec.hf_revision,
            device=self.device_info.device,
            model_kwargs=model_kwargs,
            local_files_only=local_files_only,
            cache_folder=cache_dir,
        )
        self._model.eval()

    def _encode_late_items(
        self,
        items: Sequence[Any],
        *,
        is_query: bool,
        batch_size: int,
        allow_oom_backoff: bool,
        is_image_paths: bool = False,
    ) -> tuple[list[np.ndarray], int, int]:
        def _run_batch(batch: Sequence[Any]) -> list[np.ndarray]:
            loaded_images: list[Image.Image] | None = None
            try:
                if is_image_paths:
                    loaded_images = _load_rgb_images(batch)
                    # Per the pplx-embed-v2-late-9b model card: pure image batches with PIL RGB images
                    payload: list[Any] = loaded_images
                else:
                    payload = list(batch)

                # MultiVectorEncoder supports convert_to_numpy=True (NOT convert_to_tensor!)
                if is_query:
                    out = self._model.encode_query(
                        payload,
                        batch_size=len(payload),
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                else:
                    out = self._model.encode_document(
                        payload,
                        batch_size=len(payload),
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                if isinstance(out, np.ndarray):
                    # Guard the singular fallback (should not occur with list input)
                    mats = [np.asarray(out, dtype=np.float32)]
                else:
                    mats = [np.asarray(m, dtype=np.float32) for m in out]
                return mats
            finally:
                if loaded_images is not None:
                    _close_images(loaded_images)

        return run_with_oom_backoff(
            items,
            batch_size,
            _run_batch,
            allow_backoff=allow_oom_backoff,
            device_index=self.device_info.device_index,
            on_oom=lambda old_bs, new_bs, exc: logger.warning(
                "CUDA OOM in PplxLateBackend: reducing batch_size %d -> %d (%s)",
                old_bs,
                new_bs,
                exc,
            ),
        )

    def encode_queries(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[list[np.ndarray], int, int]:
        return self._encode_late_items(
            texts,
            is_query=True,
            batch_size=batch_size,
            allow_oom_backoff=allow_oom_backoff,
            is_image_paths=False,
        )

    def encode_text_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[list[np.ndarray], int, int]:
        return self._encode_late_items(
            texts,
            is_query=False,
            batch_size=batch_size,
            allow_oom_backoff=allow_oom_backoff,
            is_image_paths=False,
        )

    def encode_image_documents(
        self,
        image_paths: Sequence[Path],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[list[np.ndarray], int, int]:
        return self._encode_late_items(
            image_paths,
            is_query=False,
            batch_size=batch_size,
            allow_oom_backoff=allow_oom_backoff,
            is_image_paths=True,
        )

    def close(self) -> None:
        if hasattr(self, "_model") and self._model is not None:
            del self._model
            self._model = None  # type: ignore[assignment]
        cleanup_cuda_memory(self.device_info.device_index)


def create_backend(
    model_key: str,
    *,
    device: str = "cuda:0",
    dtype: str | None = None,
    attn_implementation: str = "auto",
    image_longest_edge: int | None = None,
    cuda_memory_fraction: float | None = None,
    cuda_alloc_conf: str | None = "expandable_segments:True",
    local_files_only: bool = False,
    cache_dir: str | None = None,
) -> EmbeddingBackend:
    """Factory for pinned CUDA embedding backends."""
    spec = get_model_spec(model_key)
    if spec.key == NEMOTRON_MODEL_KEY:
        return NemotronDenseBackend(
            device=device,
            dtype=dtype,
            attn_implementation=attn_implementation,
            image_longest_edge=image_longest_edge,
            cuda_memory_fraction=cuda_memory_fraction,
            cuda_alloc_conf=cuda_alloc_conf,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
    if spec.key == PPLX_LATE_MODEL_KEY:
        if image_longest_edge is not None:
            logger.warning(
                "--image-longest-edge=%d is ignored for %s (Qwen3VLProcessor uses checkpoint pixel limits).",
                image_longest_edge,
                spec.key,
            )
        return PplxLateBackend(
            device=device,
            dtype=dtype,
            attn_implementation=attn_implementation,
            cuda_memory_fraction=cuda_memory_fraction,
            cuda_alloc_conf=cuda_alloc_conf,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
    raise ValueError(f"No backend registered for model '{spec.key}'.")
