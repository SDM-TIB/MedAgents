#!/bin/bash
set -euo pipefail
umask 077
export PATH="$PWD/.venv/bin:$PWD:/usr/local/nvidia/bin:/usr/local/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu
export HOME="$PWD/home" HF_HOME="$PWD/hfcache" XDG_CACHE_HOME="$PWD/cache"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True UV_LINK_MODE=copy UV_HTTP_TIMEOUT=150 OMP_NUM_THREADS=4
case "$1" in
setup)
    mkdir -p "$HOME" "$HF_HOME" "$XDG_CACHE_HOME"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    ./uv --version
    ./uv venv --python 3.12 .venv
    source .venv/bin/activate
    ./uv pip install --no-cache torch==2.15.0 transformers==5.20.0 huggingface-hub==2.7.0 tokenizers==0.23.3 safetensors==0.8.0 numpy==2.5.4
    ./uv pip check
    ./uv pip freeze
    python3 -c 'import torch, transformers, tokenizers; assert torch.cuda.is_available();print(torch.cuda.get_device_name(),torch.__version__,transformers.__version__)'
    ;;
run)
    exec .venv/bin/python worker.py
    ;;
*) exit 2 ;;
esac
