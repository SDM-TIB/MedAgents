#!/usr/bin/env bash
# Idempotentes Vast.ai-Setup-Skript für den CardioCite GPU-Embedding-Worker.
# Führt KEINE Instanzmiete, KEINE Uploads und KEINE Kostenprotokollierung durch.
#
# Nutzung auf der Vast.ai-GPU-Instanz (im Repo-Wurzelverzeichnis):
#   bash retrieval/gpu/vast_setup.sh
#
# Optionale Umgebungsvariablen:
#   VENV_DIR             Ziel-Venv (Standard: .venv-embed)
#   PYTHON_VERSION       Python-Version (Standard: 3.12)
#   TORCH_VERSION        PyTorch-Version (Standard: 2.15.0)
#   TORCHVISION_VERSION  Torchvision-Version (Standard: 0.29.2)
#   TORCH_INDEX_URL      Optionaler PyTorch-Wheel-Index (z. B. https://download.pytorch.org/whl/cu128)
#   HF_HOME              Hugging-Face-Cache-Ordner (Standard: /workspace/.cache/huggingface falls vorhanden)
#   MIN_VRAM_GB          Mindest-VRAM für Preflight (Standard: 20)
#   INSTALL_FLASH_ATTN   1 = optional flash-attn aus Quelle bauen, falls kernels nicht genügt (Standard: 0)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOCK_FILE="${SCRIPT_DIR}/requirements.lock.txt"

VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv-embed}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TORCH_VERSION="${TORCH_VERSION:-2.15.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.29.2}"
MIN_VRAM_GB="${MIN_VRAM_GB:-20}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-0}"

if [[ -z "${HF_HOME:-}" ]]; then
  if [[ -d /workspace ]]; then
    export HF_HOME="/workspace/.cache/huggingface"
  else
    export HF_HOME="${HOME}/.cache/huggingface"
  fi
fi
mkdir -p "${HF_HOME}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

echo "[vast_setup] Prüfe NVIDIA-GPU (CUDA zwingend)..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[vast_setup] FEHLER: nvidia-smi nicht gefunden. Dieser Worker erfordert zwingend eine CUDA-GPU." >&2
  exit 10
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

DRIVER_CUDA_MAJOR="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\)\..*/\1/p' | head -n 1 || true)"
echo "[vast_setup] Treiber-CUDA-Hauptversion: ${DRIVER_CUDA_MAJOR:-unbekannt}"

if ! command -v uv >/dev/null 2>&1; then
  echo "[vast_setup] Installiere uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[vast_setup] Erstelle Python-${PYTHON_VERSION}-Venv unter ${VENV_DIR}..."
  uv venv --python "${PYTHON_VERSION}" "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "[vast_setup] Installiere PyTorch ${TORCH_VERSION} + Torchvision ${TORCHVISION_VERSION} (CUDA)..."
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  uv pip install --index-url "${TORCH_INDEX_URL}" \
    "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"
elif [[ "${DRIVER_CUDA_MAJOR}" == "12" ]]; then
  echo "[vast_setup] CUDA-12-Treiber erkannt -> nutze PyTorch cu128 Wheel-Index (Override via TORCH_INDEX_URL)."
  uv pip install --index-url "https://download.pytorch.org/whl/cu128" \
    "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"
else
  uv pip install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"
fi

echo "[vast_setup] Installiere gepinnte Abhängigkeiten aus ${LOCK_FILE}..."
uv pip install -r "${LOCK_FILE}"

if [[ "${INSTALL_FLASH_ATTN}" == "1" ]]; then
  echo "[vast_setup] Baue optionales flash-attn (--no-build-isolation)..."
  uv pip install packaging ninja
  uv pip install flash-attn --no-build-isolation
fi

echo "[vast_setup] Führe Preflight-Check aus..."
cd "${REPO_ROOT}"
python3 -m retrieval.gpu.worker preflight --device cuda:0 --min-vram-gb "${MIN_VRAM_GB}"

cat <<EOF

[vast_setup] Bereit. Umgebung aktivieren mit:
  source "${VENV_DIR}/bin/activate"
  export HF_HOME="${HF_HOME}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF}"
EOF
