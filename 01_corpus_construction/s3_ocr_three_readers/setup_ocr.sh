#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=150 HF_HUB_DOWNLOAD_TIMEOUT=180
export VLLM_USE_FLASHINFER_SAMPLER=0 DEBIAN_FRONTEND=noninteractive
if ! command -v g++; then apt-get update -qq && apt-get install -y --no-install-recommends g++; fi
g++ --version
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export PATH="/workspace/cc:$PATH"
export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu
uv --version
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --no-cache 'vllm==0.30.0' 'transformers==5.14.0' 'mineru-vl-utils==2.0.10' 'chandra-ocr==0.3.0' 'opencv-python-headless' 'accelerate' 'nvidia-cuda-nvcc==13.0.88' 'nvidia-cuda-crt==13.0.88' 'nvidia-nvvm==13.0.88' 2>&1 | tee install.log
uv pip freeze | sed 's/^/PACKAGE /'
python -u gpu_ocr.py "$@"
