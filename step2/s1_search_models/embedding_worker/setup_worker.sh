#!/usr/bin/env bash
# S2 · Slide 15 · Environment for the embedding worker on one CUDA GPU.
# Creates .venv-embed, installs the pinned packages and runs the preflight check.
# It never allocates hardware, uploads data or contacts a paid service.
#
#   bash step2/s1_search_models/embedding_worker/setup_worker.sh
#
# Optional: TORCH_INDEX_URL (wheel index for the local CUDA driver), MIN_VRAM_GB (default 20).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
VENV="${ROOT}/.venv-embed"
TORCH=2.15.0 TORCHVISION=0.29.2
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" TOKENIZERS_PARALLELISM=false

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: the worker requires a CUDA GPU" >&2; exit 10; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
[[ -d "${VENV}" ]] || uv venv --python 3.12 "${VENV}"
source "${VENV}/bin/activate"
uv pip install ${TORCH_INDEX_URL:+--index-url "${TORCH_INDEX_URL}"} "torch==${TORCH}" "torchvision==${TORCHVISION}"
uv pip install -r "${HERE}/requirements.lock.txt"
cd "${ROOT}"
python3 -m step2.s1_search_models.embedding_worker.worker preflight --device cuda:0 --min-vram-gb "${MIN_VRAM_GB:-20}"
