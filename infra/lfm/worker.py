"""Finite, CUDA-only LFM3-VL worker. Invoked in a disposable private directory."""

import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

MODEL = "LiquidAI/LFM3-VL-2B"
REVISION = "2c4698d322e04fd09df81e41d9a21dbe88b438ea"
CONTEXT = 128000
PYTHON = "3.12.16"
GIB = 1024**3
MIN_FREE_GIB = 14
META = "CC_LFM_METADATA "
STOPPED = "CC_LFM_STOPPED "
LOCK = Path(__file__).with_name("checkpoint.json")


def checkpoint():
    spec = json.loads(LOCK.read_bytes())
    if (spec["repo_id"], spec["revision"]) != (MODEL, REVISION):
        raise ValueError("Unexpected checkpoint")
    return spec


def verify_files(root, files):
    """Check all model code and tensors before the serving process may import them."""
    if {p.name for p in root.iterdir()} != set(files):
        raise ValueError("Unexpected files in model snapshot")
    for name, info in files.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != info["bytes"]:
            raise ValueError(f"Incorrect file size for {name}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Incorrect digest for {name}")


def check_memory(free, total, shared):
    if free < MIN_FREE_GIB * GIB or total < free:
        raise RuntimeError(f"LFM requires at least {MIN_FREE_GIB} GiB free VRAM")
    # Leave headroom for the driver and existing jobs. vLLM measures this
    # fraction against the device's total VRAM, including on shared hosts.
    budget = min(free - 2 * GIB, (12 if shared else 18) * GIB)
    return f"{budget / total:.7f}"


def options(port, seed, fraction):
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
        "--model-impl",
        "vllm",
        "--load-format",
        "safetensors",
        "--dtype",
        "bfloat16",
        "--enforce-eager",
        "--cpu-offload-gb",
        "0",
        "--gpu-memory-utilization",
        fraction,
        "--max-model-len",
        str(CONTEXT),
        "--max-num-batched-tokens",
        "8192",
        "--max-num-seqs",
        "4",
        "--generation-config",
        "auto",
        "--seed",
        str(seed),
        "--reasoning-parser",
        "qwen3",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--limit-mm-per-prompt",
        '{"video":0}',
        "--allowed-media-domains",
        "disabled.invalid",
        "--mm-processor-cache-gb",
        "0",
        "--no-enable-prefix-caching",
        "--disable-uvicorn-access-log",
    ]


def install():
    if platform.machine() != "x86_64" or sys.platform != "linux":
        raise RuntimeError("The locked wheels require x86-64 Linux")
    if shutil.disk_usage(".").free < 22 * GIB:
        raise RuntimeError("Insufficient disk space for the LFM worker")
    rows = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )
    if len(rows) != 1:
        raise RuntimeError("Expected one visible GPU")
    capability, free_mib, driver = rows[0].split(",")
    if float(capability) < 8 or int(driver.split(".")[0]) < 580:
        raise RuntimeError("Requires SM 80+ and a CUDA 13-compatible NVIDIA driver")
    if int(free_mib) < MIN_FREE_GIB * 1024:
        raise RuntimeError("Insufficient free VRAM before installation")
    if not shutil.which("g++"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(
            ["apt-get", "-o", "DPkg::Lock::Timeout=120", "install", "-y", "--no-install-recommends", "g++"],
            check=True,
        )
    subprocess.run(["./uv", "venv", "--managed-python", "--python", PYTHON, "venv"], check=True)
    subprocess.run(
        [
            "./uv",
            "pip",
            "sync",
            "--python",
            "venv/bin/python",
            "--only-binary=:all:",
            "--require-hashes",
            "--no-cache",
            "requirements.lock",
        ],
        check=True,
    )
    # Use the CUDA 13 toolkit from the lock file even on a CUDA 12 base image.
    [compiler] = Path("venv/lib").glob("python*/site-packages/nvidia/*/bin/nvcc")
    cuda = compiler.resolve().parents[1]
    os.environ["CUDA_HOME"] = os.environ["CUDA_PATH"] = str(cuda)
    os.environ["PATH"] = f"{Path('venv/bin').absolute()}:{cuda}/bin:{os.environ['PATH']}"
    os.execv("venv/bin/python", ["python", "-u", "worker.py", "launch", *sys.argv[2:]])


def launch(port, seed, shared):
    from importlib.metadata import version

    import torch
    from huggingface_hub import snapshot_download
    from vllm.platforms import current_platform

    if (
        not current_platform.is_cuda()
        or torch.cuda.device_count() != 1
        or not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported(including_emulation=False)
        or torch.cuda.get_device_capability()[0] < 8
    ):
        raise RuntimeError("A single native BF16 CUDA device is required")
    if not torch.version.cuda.startswith("13.0"):
        raise RuntimeError("Unexpected CUDA build")
    spec = checkpoint()
    root = Path(
        snapshot_download(
            repo_id=MODEL,
            revision=REVISION,
            allow_patterns=list(spec["files"]),
            token=False,
        )
    )
    if root.name != REVISION:
        raise ValueError("Snapshot revision mismatch")
    verify_files(root, spec["files"])
    cfg = json.loads((root / "config.json").read_bytes())
    if (
        cfg["architectures"] != ["Lfm3VlForConditionalGeneration"]
        or cfg["dtype"] != "bfloat16"
        or cfg["vision_config"]["dtype"] != "bfloat16"
        or cfg["text_config"]["max_position_embeddings"] != CONTEXT
    ):
        raise ValueError("Unexpected architecture, precision or context length")
    Path("snapshot").symlink_to(root, target_is_directory=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    free, total = torch.cuda.mem_get_info()
    cmd = options(port, seed, check_memory(free, total, shared))
    metadata = {
        "snapshot": spec,
        "command": cmd,
        "python": platform.python_version(),
        "versions": {
            p: version(p)
            for p in (
                "torch",
                "torchvision",
                "transformers",
                "vllm",
                "huggingface-hub",
                "flashinfer-python",
            )
        },
        "platform": type(current_platform).__name__,
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "free_before_launch": free,
        "total_vram_bytes": total,
        "torch_cuda": torch.version.cuda,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "generation_defaults": json.loads((root / "generation_config.json").read_bytes()),
    }
    print("\n" + META + json.dumps(metadata, sort_keys=True), flush=True)
    os.execvp(cmd[0], cmd)


def isolated_env():
    root = str(Path.cwd())
    return {
        "HOME": root,
        "TMPDIR": root,
        "HF_HOME": root + "/hf",
        "PATH": "/usr/local/nvidia/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "LD_LIBRARY_PATH": "/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu",
        "LANG": "C.UTF-8",
        "DEBIAN_FRONTEND": "noninteractive",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_DO_NOT_TRACK": "1",
        "VLLM_TARGET_DEVICE": "cuda",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "VLLM_LOOPBACK_IP": "127.0.0.1",
        "OMP_NUM_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
        **{k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES") if k in os.environ},
    }


def stop_group(process, grace=15):
    """The worker is its own session. Other jobs can share this GPU."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        end = time.monotonic() + grace
        while time.monotonic() < end:
            process.poll()
            os.killpg(process.pid, 0)
            time.sleep(0.1)
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def supervise(seconds):
    import select

    # EOF on the same SSH session that carries the tunnel is the stop signal.
    # An additional local deadline also handles a lost SSH client.
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_stop)
    end = time.monotonic() + seconds
    process = subprocess.Popen(
        [sys.executable, "-u", "worker.py", "install", *sys.argv[2:5]],
        stdin=subprocess.DEVNULL,
        env=isolated_env(),
        start_new_session=True,
    )
    reason = "stop"
    try:
        while not stop:
            if process.poll() is not None:
                reason = "worker_exit"
                return 1
            if time.monotonic() >= end:
                reason = "deadline"
                return 124
            if select.select([sys.stdin], [], [], 0.5)[0]:
                break
        return 0
    finally:
        stop_group(process)
        private = Path.cwd()
        if private.parent == Path("/workspace") and re.fullmatch(r"cc-lfm-[a-f0-9]{24}", private.name):
            os.chdir(private.parent)
            shutil.rmtree(private)
        print("\n" + STOPPED + json.dumps({"reason": reason, "exit_code": process.returncode}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "supervise":
        sys.exit(supervise(int(sys.argv[5])))
    if sys.argv[1] == "install":
        install()
    if sys.argv[1] == "launch":
        launch(int(sys.argv[2]), int(sys.argv[3]), bool(int(sys.argv[4])))
