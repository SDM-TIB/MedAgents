"""Translate untrusted worker output into bounded, content-free startup events."""

import json
import re
import time
from collections import Counter, deque

from . import worker

_ANSI = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
_FRAME = re.compile(r'File "([^"\r\n]{1,2048})", line ([0-9]{1,6})\b')
_KNOWN_FILES = frozenset(
    [
        "worker",
        "base_worker",
        "gemma4",
        "gemma4_mm",
        "configuration_gemma4",
        "processing_gemma4",
        "modeling_gemma4",
        "image_processing_gemma4",
        "triton_attn",
        "triton_unified_attention",
        "flash_attn",
        "flash_attn_interface",
        "flashinfer",
        "flashinfer_cutlass_moe",
        "fused_moe",
        "triton_moe",
        "unquantized",
        "activation",
        "weight_utils",
        "default_loader",
        "loader",
        "registry",
        "interfaces",
        "model_runner",
        "gpu_model_runner",
        "gpu_worker",
        "cuda",
        "config",
        "vllm",
        "model",
        "multimodal",
        "scheduler",
        "kv_cache_interface",
        "kv_cache_utils",
        "cache_utils",
        "engine",
        "preprocessing",
        "processing",
        "profiling",
        "core",
        "core_client",
        "async_llm",
        "api_server",
        "engine_args",
        "arg_utils",
        "serve",
        "envs",
        "main",
        "utils",
        "compiler",
        "driver",
        "build",
        "cpp_extension",
        "jit",
        "init",
        "tensor",
        "layout",
        "tokenizer",
        "tokenizers",
        "processing_utils",
        "configuration_utils",
        "auto_factory",
        "modeling_utils",
        "auto",
        "models",
        "_ops",
        "logger",
    ]
)
_ERROR = re.compile(
    r"\b(OutOfResources|CalledProcessError|CUDAError|OutOfMemoryError|AssertionError|AttributeError|"
    r"ValidationError|ValueError|TypeError|KeyError|IndexError|FileNotFoundError|PermissionError|"
    r"TimeoutError|ModuleNotFoundError|ImportError|OSError|NotImplementedError|RuntimeError|"
    r"ConnectionError|CompileError|CompilationError|InternalError|EngineDeadError|"
    r"HFValidationError|LocalEntryNotFoundError|SafetensorError|NameError|MemoryError|Exception)\b(?=:|$)"
)
# Match only fixed categories. Never copy exception messages, paths, commands or HTTP payloads.
_CAUSES = {
    "shared_memory": r"out of resource.*shared|shared[ _]memory.*(exceed|limit|require)|too much shared",
    "host_memory": r"cannot allocate memory|cgroup.*oom|oom.kil(l|ler)|bad_alloc",
    "gpu_memory": r"out of memory|outofmemoryerror|cublas_status_alloc_failed|insufficient dedicated gpu|free memory on device",
    "kv_cache": r"kv.cache|no available memory for the cache blocks|cache blocks.*required",
    "weight_hash": r"incorrect digest|incorrect file size|unexpected files in model snapshot",
    "disk_space": r"disk space|no space left|disk quota",
    "context": r"max.model.len|max.num.batched.tokens|context length",
    "multimodal": r"max_soft_tokens|mm.processor|image.processor|gemma4processor|multimodal|image token|mm.prefix",
    "weights": r"(weight|parameter).*(shape|size|missing|load|not initialized)|safetensor|size mismatch",
    "arguments": r"unrecognized arguments|invalid choice|unexpected keyword|argument .*required",
    "offline_model": r"repo id|repositorynotfound|offline mode|local_files_only|huggingface.co",
    "dependency": r"no module named|cannot import name|undefined symbol|cannot open shared object",
    "backend": r"attention backend|head.size|head.dim|backend .*unsupported|supported backend|moe.backend",
    "compiler": r"nvcc|ptxas|ninja|compilation|failed to build|compiler|compute capability",
    "cuda": r"cuda error|cuda driver|no kernel image|cublas_status|illegal memory access|device.side assert",
    "network": r"\bconnection|network is unreachable|timeout|address already in use|name resolution",
    "wrapper": r"engine core initialization failed|enginecore failed to start|worker initialization failed",
}
_COMPONENTS = ("flashinfer", "flash_attn", "triton", "cutlass", "torch", "transformers", "vllm", "xgrammar")
_PROGRESS = {
    "config": r"resolved architecture|vllm api server version",
    "engine_init": r"initializing a v1 llm engine",
    "weights": r"loading safetensors checkpoint|starting to load model",
    "weights_loaded": r"loading weights took|model loading took",
    "mm_profile": r"profiling with|encoder cache will be initialized",
    "kv_profile": r"available kv cache memory",
    "kv_allocated": r"kv cache size: [\d,]+ tokens",
    "warmup": r"kernel warmup|warm.?up model|warming up",
    "engine_ready": r"init engine .*took",
    "http_ready": r"application startup complete",
}
_NUMBERS = {
    "model_gib": r"model loading took ([0-9.]{1,10}) gib",
    "kv_gib": r"available kv cache memory: (-?[0-9.]{1,10}) gib",
    "kv_tokens": r"kv cache size: ([0-9,]{1,12}) tokens",
    "estimated_concurrency": r"maximum concurrency for [0-9,]+ tokens per request: ([0-9.]{1,10})x",
    "requested_mib": r"tried to allocate ([0-9.]{1,10}) mib",
    "shared_bytes_required": r"required: ([0-9]{1,9}), hardware limit:",
    "shared_bytes_limit": r"hardware limit: ([0-9]{1,9})\b",
}
_STAGES = {"provisioning", "download", "hash_verification", "engine_start", "runtime_check"}
_LIMIT = 256


def _numbers(line):
    values = {}
    for key, pattern in _NUMBERS.items():
        if match := re.search(pattern, line):
            value = match[1].replace(",", "")
            try:
                values[key] = float(value) if "." in value else int(value)
            except ValueError:
                continue
    return values


def _metadata(obj, remote, seed):
    if obj["snapshot"] != worker.checkpoint() or obj["command"] != worker.options(remote, seed):
        raise ValueError("Unexpected identity")
    safe = {"snapshot": obj["snapshot"], "command": obj["command"]}
    for key in ("free_before_launch", "total_vram_bytes"):
        if key in obj and type(obj[key]) is int and 0 <= obj[key] < 2**46:
            safe[key] = obj[key]
    cc = obj.get("compute_capability")
    if isinstance(cc, list) and len(cc) == 2 and all(type(n) is int and 0 <= n < 100 for n in cc):
        safe["compute_capability"] = cc
    # Keep only expected version shapes and GPU families. Protocol fields are
    # assembled here instead of persisting an arbitrary CC_GEMMA_... log line.
    number = r"[0-9]{1,5}(?:\.[0-9]{1,6}){1,4}(?:\+cu[0-9]{3})?"
    for key, pattern in (
        ("python", number),
        ("torch_cuda", number),
        ("driver", number),
        (
            "gpu",
            r"NVIDIA (?:RTX (?:PRO )?[0-9]{4}D?|[AHB][0-9]{2,3})(?:[ -](?:NVL|PCIE|SXM[0-9]?|[0-9]{2,3}GB|Blackwell|Server|Edition|Workstation))*",
        ),
        ("platform", r"(?:Nvml|NonNvml)?CudaPlatform"),
    ):
        if key in obj and re.fullmatch(pattern, obj[key], re.IGNORECASE):
            safe[key] = obj[key]
    if "versions" in obj:
        safe["versions"] = {
            k: v
            for k, v in obj["versions"].items()
            if k in worker.PACKAGES and isinstance(v, str) and re.fullmatch(number, v)
        }
    return safe


def _protocol(line, remote, seed):
    if line.startswith(worker.STAGE):
        stage = line[len(worker.STAGE) :]
        if stage in _STAGES:
            return worker.STAGE, stage
    if line.startswith(worker.META):
        return worker.META, _metadata(json.loads(line[len(worker.META) :]), remote, seed)
    if line.startswith(worker.STOPPED):
        obj = json.loads(line[len(worker.STOPPED) :])
        if (
            obj["reason"] in ("stop", "worker_exit", "deadline")
            and type(obj["exit_code"]) is int
            and -256 <= obj["exit_code"] <= 255
        ):
            return worker.STOPPED, {"reason": obj["reason"], "exit_code": obj["exit_code"]}
    if line.startswith(worker.SAMPLE):
        data = json.loads(line[len(worker.SAMPLE) :])
        fields = {
            "gpu_free_mib",
            "gpu_used_mib",
            "gpu_busy_pct",
            "memory_current_mib",
            "memory_limit_mib",
            "oom_kill",
            "disk_free_mib",
        }
        return worker.SAMPLE, {
            k: v for k, v in data.items() if k in fields and type(v) is int and 0 <= v < 2**32
        }
    return None


def _source(path, number):
    name = path.rsplit("/", 1)[-1].removesuffix(".py")
    package = next((p for p in _COMPONENTS if f"/{p}/" in path), "other")
    return [package, name if name in _KNOWN_FILES else "other", int(number)]


def _infer(line, stack):
    text = line.lower()
    if frame := _FRAME.search(line):
        stack.append(_source(frame[1], frame[2]))
        return None
    if "traceback (most recent call last)" in text:
        stack.clear()
        return None
    exc = _ERROR.search(line)
    is_error = exc or re.search(
        r"\b(error|exception|fatal|outofresources|failed):|\berror [0-9]{2}-[0-9]{2}", text
    )
    if is_error:
        cause = next((label for label, pat in _CAUSES.items() if re.search(pat, text)), "unclassified")
        component = next((part for part in _COMPONENTS if part in text), None)
        return {
            "event": "failure",
            "exception": exc[1] if exc else "other",
            "category": cause,
            "component": component,
            "frames": list(stack),
            **_numbers(text),
        }
    if "using " in text or "selected " in text or "forcing " in text:
        for backend in (
            "triton_attn",
            "triton_flash_attn",
            "flashinfer_cutlass",
            "flashinfer_trtllm",
            "flash_attn",
            "flashinfer",
            "triton",
        ):
            if backend in text and ("backend" in text or "moe" in text):
                return {"event": "backend", "value": backend}
    if name := next((label for label, pat in _PROGRESS.items() if re.search(pat, text)), None):
        return {"event": name, **_numbers(text)}
    return None


def capture(stream, log, token, remote=None, seed=None, ready=None):
    """Use only the worker's protocol and allowlisted diagnostics before readiness."""
    started = time.monotonic()
    stack = deque(maxlen=6)
    count = 0
    seen = set()
    with stream, log.open("ab", buffering=0) as out:
        for raw in stream:
            if token in raw or len(raw) > 65536:
                continue
            line = _ANSI.sub("", raw.decode("utf-8", "replace")).strip()
            if ready is not None and ready.is_set() and not line.startswith(worker.STOPPED):
                continue
            event = None
            if line.startswith("CC_GEMMA_"):
                try:
                    parsed = _protocol(line, remote, seed)
                except (KeyError, AttributeError, TypeError, ValueError, RecursionError):
                    parsed = None
                if parsed:
                    prefix, value = parsed
                    if prefix == worker.SAMPLE:
                        event = {"event": "resources", **value}
                    else:
                        output = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
                        out.write((prefix + output + "\n").encode())
                        event = {
                            "event": value
                            if prefix == worker.STAGE
                            else "identity"
                            if prefix == worker.META
                            else "shutdown"
                        }
                elif line.startswith(worker.META):
                    event = {"event": "failure", "category": "invalid_worker_metadata"}
            elif count < _LIMIT:
                event = _infer(line, stack)
            if not event or count >= _LIMIT:
                continue
            ident = json.dumps(event, sort_keys=True)
            if event["event"] != "resources" and ident in seen:
                continue
            seen.add(ident)
            count += 1
            event["seconds"] = round(time.monotonic() - started, 3)
            out.write((worker.DIAGNOSTIC + json.dumps(event, sort_keys=True) + "\n").encode())


def summary(events):
    failures = [e for e in events if e["event"] == "failure"]
    samples = [e for e in events if e["event"] == "resources"]
    errors = Counter(x["category"] for x in failures)
    stages = {
        e["event"]: e["seconds"]
        for e in events
        if e["event"] not in ("failure", "resources", "backend", "shutdown")
    }
    oom = [e["oom_kill"] for e in samples if "oom_kill" in e]
    return {
        "phases_seconds": stages,
        "failure_categories": dict(errors),
        "first_specific_error": next(
            (e for e in failures if e["category"] not in ("unclassified", "wrapper")), None
        ),
        "peak_observed_gpu_mib": max(
            (e["gpu_used_mib"] for e in samples if "gpu_used_mib" in e), default=None
        ),
        "oom_kill_delta": oom[-1] - oom[0] if len(oom) > 1 else None,
        "event_limit_reached": len(events) >= _LIMIT,
    }
