"""S2 · Slide 15 · GPU inference worker and storage/scoring layer for CardioCite embeddings.

Supports the pre-specified open-weights models from step 2:
- ``nvidia/Nemotron-3.5-Embed-8B-BF16`` (single-vector dense, 4096-dim, cosine/dot)
- ``perplexity-ai/pplx-embed-v2-late-9b`` (multi-vector late interaction, symmetric 9B/9B, 128-dim, MaxSim)

Model inference strictly requires CUDA (no CPU inference).
"""

from __future__ import annotations

from step2.s1_search_models.embedding_worker.models import (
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
