"""Private CUDA worker. Receives only pinned software, never the study datastore."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
CONTEXT = 1048576
INPUT_TOKENS = 1000000
META = "CC_QWEN_CONFIG "


def snapshot():
    data = json.loads(Path(__file__).with_name("checkpoint.json").read_bytes())
    if data["repo_id"] != MODEL or data["revision"] != REVISION:
        raise ValueError("Unexpected checkpoint")
    return data


def options(port, seed):
    return [
        "vllm",
        "serve",
        "./snapshot",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        MODEL,
        "--trust-remote-code",
        "--load-format",
        "safetensors",
        "--max-model-len",
        str(CONTEXT),
        "--enable-prefix-caching",
        "--gpu-memory-utilization",
        "0.92",
        "--cpu-offload-gb",
        "0",
        "--disable-flashinfer-autotune",
        "--kv-cache-dtype",
        "nvfp4",
        "--attention-config.indexer_kv_dtype",
        "fp8",
        "--max-num-batched-tokens",
        "8192",
        "--max-num-seqs",
        "12",
        "--enforce-eager",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen4",
        "--reasoning-parser",
        "qwen4",
        "--generation-config",
        "vllm",
        "--limit-mm-per-prompt",
        '{"video":0}',
        "--allowed-media-domains",
        "disabled.invalid",
        "--disable-uvicorn-access-log",
        "--seed",
        str(seed),
    ]


def install():
    os.environ.update(
        UV_HTTP_TIMEOUT="180", HF_HUB_DOWNLOAD_TIMEOUT="180", HF_HUB_DISABLE_PROGRESS_BARS="1"
    )
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=compute_cap,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    print("CC_GPU", info, flush=True)
    sm, free, driver = info.split(",")
    if float(sm) < 9 or int(free) < 75500 or int(driver.split(".")[0]) < 595:
        raise RuntimeError("One CUDA 13.2 device with sufficient free VRAM is required")
    if shutil.disk_usage(".").free < 98 * 2**30:
        raise RuntimeError("Insufficient disk space")
    if not shutil.which("g++"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "--no-install-recommends", "g++"], check=True)
    print("CC_STAGE dependencies", flush=True)
    subprocess.run(["./uv", "venv", "--managed-python", "--python", "3.12.16", "venv"], check=True)
    subprocess.run(
        [
            "./uv",
            "pip",
            "sync",
            "--no-cache",
            "--python",
            "venv/bin/python",
            "--only-binary=:all:",
            "--require-hashes",
            "requirements.lock",
        ],
        check=True,
    )
    subprocess.run(["./uv", "pip", "check", "--python", "venv/bin/python"], check=True)
    [compiler] = Path("venv/lib").glob("python*/site-packages/nvidia/*/bin/nvcc")
    cuda = compiler.resolve().parents[1]
    os.environ["CUDA_HOME"] = os.environ["CUDA_PATH"] = str(cuda)
    os.environ["PATH"] = f"{Path('venv/bin').absolute()}:{cuda}/bin:{os.environ['PATH']}"
    os.execv("venv/bin/python", ["python", "-u", "worker.py", "launch", *sys.argv[2:]])


def launch(port, seed):
    from importlib.metadata import version

    import torch
    from huggingface_hub import snapshot_download
    from support import verify_files

    if not torch.version.cuda.startswith("13.2") or torch.cuda.device_count() != 1:
        raise RuntimeError("Unexpected CUDA device or runtime")
    spec = snapshot()
    print("CC_STAGE snapshot", flush=True)
    root = Path(
        snapshot_download(
            repo_id=MODEL, revision=REVISION, token=False, allow_patterns=list(spec["files"]), max_workers=5
        )
    )
    if root.name != REVISION:
        raise RuntimeError("Wrong checkpoint revision")
    print("CC_STAGE verify", flush=True)
    verify_files(root, spec["files"])
    cfg = json.loads((root / "config.json").read_bytes())
    if (
        cfg["architectures"] != ["Qwen4MoeForConditionalGeneration"]
        or cfg["text_config"]["max_position_embeddings"] != CONTEXT
        or not cfg["vision_config"]
        or cfg["quantization_config"]["quant_method"] != "fp8"
    ):
        raise ValueError("Unexpected architecture, context or precision")
    Path("snapshot").symlink_to(root, target_is_directory=True)
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_ENGINE_READY_TIMEOUT_S="1200", VLLM_USE_RUST_FRONTEND="0")
    cmd = options(port, seed)
    data = {
        "snapshot": spec,
        "command": cmd,
        "python": platform.python_version(),
        "versions": {
            k: version(k) for k in ("vllm", "torch", "torchvision", "transformers", "huggingface-hub")
        },
        "gpu": torch.cuda.get_device_name(),
        "memory": torch.cuda.mem_get_info(),
        "cuda": torch.version.cuda,
    }
    print("\n" + META + json.dumps(data, sort_keys=True), flush=True)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    if sys.argv[1] == "supervise":
        from support import supervise

        try:
            sys.exit(supervise(int(sys.argv[5])))
        finally:
            private = Path.cwd()
            if private.parent == Path("/workspace") and re.fullmatch(r"cc-qwen-[a-f0-9]{24}", private.name):
                os.chdir(private.parent)
                shutil.rmtree(private)
    if sys.argv[1] == "install":
        install()
    if sys.argv[1] == "launch":
        launch(int(sys.argv[2]), int(sys.argv[3]))
