"""GPU-Inference-Worker und Speicher-/Scoring-Schicht für CardioCite Embeddings.

Unterstützt die vorab festgelegten Open-Weights-Modelle aus Schritt 2:
- ``nvidia/Nemotron-3.5-Embed-8B-BF16`` (Single-Vector Dense, 4096-dim, Kosinus/Dot)
- ``perplexity-ai/pplx-embed-v2-late-9b`` (Multi-Vector Late Interaction, symmetrisch 9B/9B, 128-dim, MaxSim)

Modell-Inferenz erfordert zwingend CUDA (keine CPU-Inferenz).
"""

from __future__ import annotations

from .models import (
    MODEL_REGISTRY,
    NEMOTRON_MODEL_KEY,
    PPLX_LATE_MODEL_KEY,
    ModelSpec,
    get_model_spec,
)

__all__ = [
    "MODEL_REGISTRY",
    "NEMOTRON_MODEL_KEY",
    "PPLX_LATE_MODEL_KEY",
    "ModelSpec",
    "get_model_spec",
]
