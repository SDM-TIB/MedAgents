"""Zwingende CUDA-Prüfung, GPU-Speicherkontrolle, Determinismus und OOM-Backoff.

Keine CPU-Inferenz: Jede Modell-Ausführung muss eine valide CUDA-GPU vorweisen.
"""

from __future__ import annotations

import gc
import os
import platform
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

TIn = TypeVar("TIn")
TOut = TypeVar("TOut")


class CudaRequiredError(RuntimeError):
    """Wird ausgelöst, wenn CUDA nicht verfügbar oder ein Nicht-CUDA-Gerät angefordert wurde."""


@dataclass(frozen=True)
class CudaDeviceInfo:
    device: str
    device_index: int
    gpu_name: str
    compute_capability: str
    vram_total_bytes: int
    cuda_version: str | None
    torch_version: str
    bf16_supported: bool


def configure_cuda_alloc_env(alloc_conf: str | None = "expandable_segments:True") -> str | None:
    """Setzt ``PYTORCH_CUDA_ALLOC_CONF`` vor der CUDA-Initialisierung, falls noch nicht gesetzt."""
    if not alloc_conf:
        return os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf
    return os.environ["PYTORCH_CUDA_ALLOC_CONF"]


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise CudaRequiredError(
            "PyTorch mit CUDA-Unterstützung ist nicht installiert. "
            "CPU-Inferenz ist deaktiviert; bitte Vast-Setup (retrieval/gpu/vast_setup.sh) auf einer CUDA-GPU ausführen."
        ) from exc
    return torch


def require_cuda(
    device: str = "cuda:0",
    *,
    memory_fraction: float | None = None,
    alloc_conf: str | None = "expandable_segments:True",
) -> CudaDeviceInfo:
    """Prüft zwingend die Verfügbarkeit einer CUDA-GPU und konfiguriert Speicherlimits.

    Lehnt ``cpu``, ``mps`` oder fehlende CUDA-Geräte strikt ab.
    """
    if not isinstance(device, str) or not device.strip():
        raise CudaRequiredError("Ungültige Geräteangabe (leer). Nur 'cuda' oder 'cuda:<idx>' erlaubt.")
    normalized = device.strip().lower()
    if normalized == "cuda":
        normalized = "cuda:0"
    if not normalized.startswith("cuda:"):
        raise CudaRequiredError(
            f"Gerät '{device}' abgelehnt: Modell-Inferenz erfordert zwingend CUDA (keine CPU-Inferenz)."
        )
    try:
        device_index = int(normalized.split(":", 1)[1])
    except ValueError as exc:
        raise CudaRequiredError(f"Ungültiger CUDA-Geräteindex in '{device}'.") from exc
    if device_index < 0:
        raise CudaRequiredError(f"Negativer CUDA-Geräteindex nicht zulässig: '{device}'.")

    configure_cuda_alloc_env(alloc_conf)
    torch = _import_torch()

    if not torch.cuda.is_available():
        raise CudaRequiredError(
            "torch.cuda.is_available() ist False. Keine CUDA-GPU gefunden — CPU-Inferenz ist strikt verboten."
        )
    device_count = int(torch.cuda.device_count())
    if device_count <= 0 or device_index >= device_count:
        raise CudaRequiredError(
            f"Angefordertes Gerät '{normalized}' nicht vorhanden (sichtbare CUDA-Geräte: {device_count})."
        )

    torch.cuda.set_device(device_index)
    if memory_fraction is not None:
        if not (0.05 <= memory_fraction <= 1.0):
            raise ValueError(f"cuda_memory_fraction muss in [0.05, 1.0] liegen, erhalten: {memory_fraction}")
        torch.cuda.set_per_process_memory_fraction(float(memory_fraction), device_index)

    props = torch.cuda.get_device_properties(device_index)
    bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    return CudaDeviceInfo(
        device=f"cuda:{device_index}",
        device_index=device_index,
        gpu_name=str(props.name),
        compute_capability=f"{props.major}.{props.minor}",
        vram_total_bytes=int(props.total_memory),
        cuda_version=getattr(torch.version, "cuda", None),
        torch_version=str(torch.__version__),
        bf16_supported=bf16_supported,
    )


def seed_everything(seed: int, *, cuda_available: bool = True) -> None:
    """Setzt reproduzierbare Zufallsstarts für Python, NumPy und PyTorch/CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    torch.manual_seed(seed)
    if cuda_available and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def cleanup_cuda_memory(device_index: int | None = None) -> None:
    """Gibt Python-Objekte und CUDA-Caching-Allocator-Speicher explizit frei."""
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    if torch.cuda.is_available():
        if device_index is not None:
            with torch.cuda.device(device_index):
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        else:
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()


def reset_cuda_peak_stats(device_index: int) -> None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device_index)


def read_cuda_peak_stats(device_index: int) -> dict[str, int]:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return {"peak_vram_allocated_bytes": 0, "peak_vram_reserved_bytes": 0}
    if not torch.cuda.is_available():
        return {"peak_vram_allocated_bytes": 0, "peak_vram_reserved_bytes": 0}
    return {
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated(device_index)),
        "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved(device_index)),
    }


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Erkennt CUDA-Out-of-Memory-Fehler robust über PyTorch-Versionen hinweg."""
    cls_name = type(exc).__name__
    if cls_name in {"OutOfMemoryError", "CudaOutOfMemoryError"}:
        return True
    msg = str(exc).lower()
    return (
        "cuda out of memory" in msg
        or "cublas_status_alloc_failed" in msg
        or "hip out of memory" in msg
    )


def run_with_oom_backoff(
    items: Sequence[TIn],
    initial_batch_size: int,
    encode_batch: Callable[[Sequence[TIn]], Sequence[TOut]],
    *,
    allow_backoff: bool = True,
    device_index: int | None = None,
    on_oom: Callable[[int, int, BaseException], None] | None = None,
) -> tuple[list[TOut], int, int]:
    """Verarbeitet ``items`` in Batches und halbiert bei CUDA-OOM die Batchgröße bis min. 1.

    Bei OOM mit ``batch_size == 1`` wird der Fehler nach Speicherbereinigung sauber weitergereicht
    (kein stilles Überspringen, kein CPU-Fallback).

    Returns:
        ``(results, final_batch_size, oom_retries)``
    """
    if initial_batch_size <= 0:
        raise ValueError(f"initial_batch_size muss > 0 sein, erhalten: {initial_batch_size}")
    if not items:
        return [], initial_batch_size, 0

    results: list[TOut] = []
    batch_size = int(initial_batch_size)
    oom_retries = 0
    cursor = 0
    total = len(items)

    while cursor < total:
        end = min(cursor + batch_size, total)
        batch = items[cursor:end]
        try:
            batch_out = encode_batch(batch)
        except Exception as exc:
            if not (allow_backoff and is_cuda_oom_error(exc)):
                raise
            cleanup_cuda_memory(device_index)
            if batch_size <= 1:
                raise RuntimeError(
                    f"CUDA OOM selbst bei batch_size=1 an Position {cursor}: {exc}"
                ) from exc
            next_batch_size = max(1, batch_size // 2)
            oom_retries += 1
            if on_oom is not None:
                on_oom(batch_size, next_batch_size, exc)
            batch_size = next_batch_size
            continue

        if len(batch_out) != len(batch):
            raise RuntimeError(
                f"Backend lieferte {len(batch_out)} Ergebnisse für Batch-Größe {len(batch)}."
            )
        results.extend(batch_out)
        cursor = end

    return results, batch_size, oom_retries


def collect_runtime_versions() -> dict[str, str | None]:
    """Erfasst relevante Paket- und Python-Versionen für das Manifest."""
    versions: dict[str, str | None] = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": None,
        "transformers_version": None,
        "sentence_transformers_version": None,
        "pillow_version": None,
    }
    for mod_name, key in (
        ("torch", "torch_version"),
        ("transformers", "transformers_version"),
        ("sentence_transformers", "sentence_transformers_version"),
        ("PIL", "pillow_version"),
    ):
        try:
            mod = __import__(mod_name)
            versions[key] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[key] = None
    return versions
