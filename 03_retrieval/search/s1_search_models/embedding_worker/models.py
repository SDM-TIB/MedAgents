"""S2 · Slide 15 · Pinned model specifications from primary Hugging Face sources.

All repository IDs, commit SHAs, architectures, prompts and restrictions were
verified directly against the official Hugging Face model cards and configuration files
(as of 2026-12-13).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelFamily = Literal["dense", "late"]
SimilarityFn = Literal["cosine", "maxsim"]

NEMOTRON_MODEL_KEY = "nemotron-3.5-embed-8b"
PPLX_LATE_MODEL_KEY = "pplx-embed-v2-late-9b"


@dataclass(frozen=True)
class ModelSpec:
    """Immutable model specification with a pinned Hugging Face revision."""

    key: str
    hf_repo_id: str
    hf_revision: str
    family: ModelFamily
    mode: str
    license_name: str
    license_url: str
    architecture: str
    st_loader_class: str
    embedding_dim: int
    similarity_fn: SimilarityFn
    query_prompt: str
    document_prompt: str
    checkpoint_dtype: str
    default_inference_dtype: str
    default_storage_dtype: str
    max_query_tokens: int
    max_document_tokens: int
    default_image_longest_edge: int | None
    max_image_longest_edge: int | None
    supports_mixed_image_text: bool
    primary_sources: tuple[str, ...]
    caveats: tuple[str, ...]


MODEL_REGISTRY: dict[str, ModelSpec] = {
    NEMOTRON_MODEL_KEY: ModelSpec(
        key=NEMOTRON_MODEL_KEY,
        hf_repo_id="nvidia/Nemotron-3.5-Embed-8B-BF16",
        hf_revision="a9e9f4e2bcfbebc07bfc37f415e90ec88e3ed894",
        family="dense",
        mode="single_vector_dense",
        license_name="OpenMDW-1.1",
        license_url="https://openmdw.ai/license/1-1/",
        architecture="Mistral3Model (Ministral3 text + Pixtral vision, is_causal=false, mean pooling + L2 norm)",
        st_loader_class="SentenceTransformer",
        embedding_dim=4096,
        similarity_fn="cosine",
        query_prompt="query: ",
        document_prompt="passage: ",
        checkpoint_dtype="bfloat16",
        default_inference_dtype="bfloat16",
        default_storage_dtype="float32",
        max_query_tokens=32768,
        max_document_tokens=32768,
        default_image_longest_edge=1120,
        max_image_longest_edge=1540,
        supports_mixed_image_text=True,
        primary_sources=(
            "https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16/tree/a9e9f4e2bcfbebc07bfc37f415e90ec88e3ed894",
            "https://arxiv.org/abs/2612.02850",
        ),
        caveats=(
            "According to the model card, queries are text only (no image queries).",
            "Default image resolution is longest_edge=1120 px (can be raised to at most 1540 px); "
            "text plus image tokens together must not exceed 32,768 tokens.",
            "BF16 scores can vary slightly numerically across GPU architectures, batch sizes and attention backends "
            "(flash_attention_2 vs. sdpa).",
            "Checkpoint size approx. 16.78 GB (4 safetensors shards in BF16); recommended from 24 GB VRAM "
            "(Ampere/Hopper/Blackwell).",
        ),
    ),
    PPLX_LATE_MODEL_KEY: ModelSpec(
        key=PPLX_LATE_MODEL_KEY,
        hf_repo_id="perplexity-ai/pplx-embed-v2-late-9b",
        hf_revision="e6f9fd05b69356dec68b9b15443d3e963f3d2c09",
        family="late",
        mode="symmetric_9b_9b",
        license_name="MIT",
        license_url="https://opensource.org/licenses/MIT",
        architecture="Qwen3_5Model (24 linear_attention + 8 full_attention, is_causal=false, 4096->128 Dense, MultiVectorMask, L2 norm)",
        st_loader_class="MultiVectorEncoder",
        embedding_dim=128,
        similarity_fn="maxsim",
        query_prompt="[Q] ",
        document_prompt="[D] ",
        checkpoint_dtype="float32",
        default_inference_dtype="bfloat16",
        default_storage_dtype="float16",
        max_query_tokens=1024,
        max_document_tokens=4096,
        default_image_longest_edge=None,
        max_image_longest_edge=None,
        supports_mixed_image_text=False,
        primary_sources=(
            "https://huggingface.co/perplexity-ai/pplx-embed-v2-late-9b/tree/e6f9fd05b69356dec68b9b15443d3e963f3d2c09",
            "https://arxiv.org/abs/2610.29523",
        ),
        caveats=(
            "Symmetric 9B/9B operation: both queries and documents are encoded with "
            "perplexity-ai/pplx-embed-v2-late-9b (no asymmetric 0.6B query encoder).",
            "No mixed text+image inputs: text and image batches must be encoded strictly separately.",
            "PyLate incompatibility: the model expects [Q] / [D] at the first position (use the native "
            "sentence-transformers>=6.0.0 MultiVectorEncoder, not PyLate).",
            "On the document side, MultiVectorMask removes 32 ASCII punctuation tokens; a document "
            "consisting solely of punctuation can yield 0 token vectors (scored with sentinel -1e9).",
            "model.safetensors on Hugging Face is stored in float32 (~33.57 GB download). "
            "Loading with dtype=bfloat16 reduces VRAM to ~17–22 GB (mamba_ssm_dtype stays float32 in config.json); "
            "for the exact checkpoint dtype float32, >=48 GB VRAM is recommended.",
            "Token/patch vectors have variable length (for full-page images often ~1,000–1,700 vectors of 128 dim.); "
            "storage defaults to a float16 ragged index, MaxSim accumulation is always in float32.",
        ),
    ),
}

# Optional alias names for convenient CLI use
MODEL_ALIASES: dict[str, str] = {
    "nemotron": NEMOTRON_MODEL_KEY,
    "nemotron-3.5-embed-8b": NEMOTRON_MODEL_KEY,
    "nemotron-3.5-embed-8b-bf16": NEMOTRON_MODEL_KEY,
    "nvidia/nemotron-3.5-embed-8b-bf16": NEMOTRON_MODEL_KEY,
    "pplx": PPLX_LATE_MODEL_KEY,
    "pplx-late": PPLX_LATE_MODEL_KEY,
    "pplx-embed-v2-late-9b": PPLX_LATE_MODEL_KEY,
    "perplexity-ai/pplx-embed-v2-late-9b": PPLX_LATE_MODEL_KEY,
}


def get_model_spec(name: str) -> ModelSpec:
    """Deterministically resolve a model key or alias to a pinned ModelSpec."""
    normalized = name.strip().lower()
    canonical = MODEL_ALIASES.get(normalized, normalized)
    if canonical not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown model '{name}'. Valid keys: {valid}")
    return MODEL_REGISTRY[canonical]
