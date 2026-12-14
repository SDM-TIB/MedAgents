#!/bin/bash
# Entry point inside a new, private lease workspace. The controller supplies uv.
set -euo pipefail
umask 077
export PATH="$PWD/.venv/bin:$PWD:/usr/local/nvidia/bin:/usr/local/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu
export HOME="$PWD/home" HF_HOME="$PWD/hf-cache"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=150 HF_HUB_DOWNLOAD_TIMEOUT=180 OMP_NUM_THREADS=4
mode="$1"
shift
case "$mode" in
  setup)
    exec 1>&2
    mkdir -p "$HOME" "$HF_HOME"
    echo "CC_STAGE gpu" >&2
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    echo "CC_STAGE venv" >&2
    ./uv --version
    ./uv venv --python 3.12 .venv
    source .venv/bin/activate
    echo "CC_STAGE dependencies" >&2
    ./uv pip install --no-cache 'torch==2.15.0' 'torchvision==0.29.2' \
        -r retrieval/gpu/requirements.lock.txt
    ./uv pip check
    ./uv pip freeze
    echo "CC_STAGE preflight" >&2
    python3 -m retrieval.gpu.worker preflight --device cuda:0 --min-vram-gb 20
    ;;
  run)
    exec python3 infra/retrieval_gpu/stream.py "$@"
    ;;
  live)
    exec python3 -m retrieval serve --worker
    ;;
  *) exit 2 ;;
esac
