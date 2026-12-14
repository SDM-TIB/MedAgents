"""One private BF16 Gemma 4 judge on a dedicated single-GPU worker."""

import json
import os
import re
import resource
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from infra.lfm import worker as base
else:
    # The upload gives the shared provisioning helpers this private import name.
    import base_worker as base

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
SERVED = "gemma-4-26b-a4b-it-" + REVISION
CONTEXT = 128000
OFFER_MIB = 81000
BATCH_TOKENS = 4096
MAX_SEQS = 8
IMAGE_LIMIT = 64
IMAGE_TOKENS = 1120
META = "CC_GEMMA_METADATA "
STAGE = "CC_GEMMA_STAGE "
SAMPLE = "CC_GEMMA_SAMPLE "
DIAGNOSTIC = "CC_GEMMA_DIAGNOSTIC "
PACKAGES = (
    "torch",
    "torchvision",
    "transformers",
    "vllm",
    "huggingface-hub",
    "xgrammar",
    "flashinfer-python",
    "triton",
    "safetensors",
    "nvidia-cuda-nvcc",
    "nvidia-cutlass-dsl",
)
STOPPED = "CC_GEMMA_STOPPED "
LOCK = Path(__file__).with_name("checkpoint.json")


def checkpoint():
    spec = json.loads(LOCK.read_bytes())
    if (spec["repo_id"], spec["revision"]) != (MODEL, REVISION) or len(spec["files"]) != 9:
        raise ValueError("Unexpected Gemma checkpoint")
    return spec


def options(port, seed):
    # Both names refer to the same pre-verified snapshot. Keep the revision
    # flags explicit even for local paths so that vLLM records both identities.
    return [
        "vllm",
        "serve",
        "./snapshot",
        "--tokenizer",
        "./snapshot",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        SERVED,
        "--revision",
        REVISION,
        "--tokenizer-revision",
        REVISION,
        "--model-impl",
        "vllm",
        "--load-format",
        "safetensors",
        "--safetensors-load-strategy",
        "lazy",
        "--moe-backend",
        "triton",
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--cpu-offload-gb",
        "0",
        "--enforce-eager",
        "--disable-flashinfer-autotune",
        "--enable-chunked-prefill",
        "--enable-hybrid-kv-cache-manager",
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        str(CONTEXT),
        "--max-num-batched-tokens",
        str(BATCH_TOKENS),
        "--max-num-seqs",
        str(MAX_SEQS),
        "--generation-config",
        "auto",
        "--seed",
        str(seed),
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--mm-processor-kwargs",
        json.dumps({"max_soft_tokens": IMAGE_TOKENS}),
        "--limit-mm-per-prompt",
        json.dumps({"image": IMAGE_LIMIT, "video": 0}),
        "--allowed-media-domains",
        "disabled.invalid",
        "--mm-processor-cache-gb",
        "0",
        "--disable-prefix-caching",
        "--disable-uvicorn-access-log",
    ]


def _stage(name):
    print("\n" + STAGE + name, flush=True)


def check_memory(free, total):
    """Both nvidia-smi and CUDA report usable VRAM, below a board's nominal size."""
    if total < 78 * base.GIB or free > total or free < 0.94 * total:
        raise RuntimeError("Insufficient dedicated GPU memory")


def preflight():
    if shutil.disk_usage(".").free < 80 * base.GIB:
        raise RuntimeError("Insufficient disk space")
    rows = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    if len(rows) != 1:
        raise RuntimeError("Expected one GPU")
    total, free = map(int, rows[0].split(","))
    check_memory(free * 1024**2, total * 1024**2)
    _stage("provisioning")
    base.install()


def launch(port, seed, pipe_fd):
    _stage("runtime_check")
    from importlib.metadata import version

    import torch
    from huggingface_hub import snapshot_download
    from vllm.platforms import current_platform

    if (
        not current_platform.is_cuda()
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability()[0] < 8
        or not torch.cuda.is_bf16_supported(including_emulation=False)
        or not torch.version.cuda.startswith("13.0")
    ):
        raise RuntimeError("Native CUDA BF16 required")
    _stage("download")
    spec = checkpoint()
    root = Path(
        snapshot_download(repo_id=MODEL, revision=REVISION, allow_patterns=list(spec["files"]), token=False)
    )
    if root.name != REVISION:
        raise ValueError("Snapshot revision mismatch")
    _stage("hash_verification")
    base.verify_files(root, spec["files"])
    cfg = json.loads((root / "config.json").read_bytes())
    if (
        cfg["architectures"] != ["Gemma4ForConditionalGeneration"]
        or cfg["dtype"] != "bfloat16"
        or cfg["vision_config"]["dtype"] != "bfloat16"
        or cfg["text_config"]["max_position_embeddings"] < CONTEXT
    ):
        raise ValueError("Unexpected Gemma architecture, precision or context length")
    Path("snapshot").symlink_to(root, target_is_directory=True)
    free, total = torch.cuda.mem_get_info()
    check_memory(free, total)
    cmd = options(port, seed)
    metadata = {
        "snapshot": spec,
        "command": cmd,
        "python": sys.version.split()[0],
        "versions": {key: version(key) for key in PACKAGES},
        "platform": type(current_platform).__name__,
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "torch_cuda": torch.version.cuda,
        "free_before_launch": free,
        "total_vram_bytes": total,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
    }
    print("\n" + META + json.dumps(metadata, sort_keys=True), flush=True)
    # The installer passes only the read descriptor number across exec. Its
    # child processes close non-standard descriptors. Read after provisioning.
    with os.fdopen(pipe_fd, "rb") as pipe:
        key = pipe.read(65)
    if not re.fullmatch(rb"[0-9a-f]{64}", key):
        raise ValueError("Invalid ephemeral token frame")
    _stage("engine_start")
    os.execvpe(cmd[0], cmd, {**os.environ, "HF_HUB_OFFLINE": "1", "VLLM_API_KEY": key.decode("ascii")})


def _start(port, seed):
    if not select.select([sys.stdin], [], [], 20)[0]:
        raise TimeoutError("Missing controller")
    frame = sys.stdin.buffer.readline(66)
    if not re.fullmatch(rb"[0-9a-f]{64}\n", frame):
        raise ValueError("Invalid controller frame")
    read_fd, write_fd = os.pipe()
    try:
        with os.fdopen(write_fd, "wb") as stream:
            stream.write(frame[:-1])
        return subprocess.Popen(
            [sys.executable, "-u", "worker.py", "install", str(port), str(seed), str(read_fd)],
            stdin=subprocess.DEVNULL,
            pass_fds=(read_fd,),
            env=base.isolated_env(),
            start_new_session=True,
        )
    finally:
        os.close(read_fd)


def _resources(cgroup=Path("/sys/fs/cgroup")):
    """Best-effort counters for initialization only. Never inspect other processes."""
    values = {}
    try:
        row = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .split(",")
        )
        values.update(zip(("gpu_used_mib", "gpu_free_mib", "gpu_busy_pct"), map(int, row), strict=True))
    except (ValueError, OSError, subprocess.SubprocessError):
        pass
    for filename, key in (("memory.current", "memory_current_mib"), ("memory.max", "memory_limit_mib")):
        try:
            values[key] = int((cgroup / filename).read_text()) // (1024**2)
        except (ValueError, OSError):
            pass
    try:
        data = dict(line.split() for line in (cgroup / "memory.events").read_text().splitlines())
        values["oom_kill"] = int(data["oom_kill"])
    except (KeyError, ValueError, OSError):
        pass
    try:
        values["disk_free_mib"] = shutil.disk_usage(".").free // (1024**2)
    except OSError:
        pass
    print("\n" + SAMPLE + json.dumps(values, sort_keys=True), flush=True)


def supervise(port, seed, seconds):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    end = time.monotonic() + seconds
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, request_stop)
    process = _start(port, seed)
    reason = "stop"
    sampling = True
    next_sample = 0.0
    try:
        while not stop:
            if process.poll() is not None:
                reason = "worker_exit"
                return 1
            if time.monotonic() >= end:
                reason = "deadline"
                return 124
            if sampling and time.monotonic() >= next_sample:
                _resources()
                next_sample = time.monotonic() + 20
            if select.select([sys.stdin], [], [], 0.5)[0]:
                if sampling and os.read(sys.stdin.fileno(), 1) == b"R":
                    sampling = False
                else:
                    break
        return 0
    finally:
        base.stop_group(process)
        if sampling:
            _resources()
        private = Path.cwd()
        if private.parent == Path("/workspace") and re.fullmatch(r"cc-gemma-[a-f0-9]{24}", private.name):
            os.chdir(private.parent)
            shutil.rmtree(private)
        print("\n" + STOPPED + json.dumps({"reason": reason, "exit_code": process.returncode}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "supervise":
        sys.exit(supervise(*map(int, sys.argv[2:])))
    if sys.argv[1] == "install":
        preflight()
    if sys.argv[1] == "launch":
        launch(*map(int, sys.argv[2:]))
