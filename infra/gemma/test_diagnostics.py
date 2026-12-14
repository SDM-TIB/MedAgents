"""Synthetic diagnostic fixtures. No live model, private logs, GPU, SSH or network."""

import io
import json
from threading import Event

import pytest

from . import diagnostics, server, worker


def _events(tmp_path, lines, ready=None):
    raw = "\n".join(lines) + "\n"
    log = tmp_path / "events"
    diagnostics.capture(io.BytesIO(raw.encode()), log, b"f" * 64, 50100, 13, ready)
    data = log.read_text()
    assert "secret-123" not in data and "private.example" not in data and ("f" * 64) not in data
    return server.shared._events(log, worker.DIAGNOSTIC)


def test_diagnostics_error_frames_and_profiling(tmp_path):
    events = _events(
        tmp_path,
        [
            worker.STAGE + "engine_start",
            "INFO Model loading took 48.21 GiB memory and 5.2 seconds",
            "INFO Available KV cache memory: 21.05 GiB",
            "INFO GPU KV cache size: 326,104 tokens, Maximum concurrency for 128,000 tokens per request: 2.55x",
            "INFO Using TRITON_ATTN backend",
            "Traceback (most recent call last):",
            '  File "/tmp/secret-123/vllm/model_executor/models/gemma4.py", line 512, in forward',
            '  File "/tmp/secret-123/triton/runtime/secret-123.py", line 77, in compile',
            "triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 113152, Hardware limit: 101376. secret-123",
            "RuntimeError: Engine core initialization failed. See cause above.",
        ],
    )
    stats = diagnostics.summary(events)
    assert stats["failure_categories"] == {"shared_memory": 1, "wrapper": 1}
    e = stats["first_specific_error"]
    assert e["frames"] == [["vllm", "gemma4", 512], ["triton", "other", 77]]
    assert e["component"] == "triton"
    assert e["shared_bytes_required"] == 113152 and e["shared_bytes_limit"] == 101376
    assert [a["seconds"] for a in events] == sorted(a["seconds"] for a in events)
    assert "engine_start" in stats["phases_seconds"]
    captured = {a["event"]: a for a in events}
    assert captured["weights_loaded"]["model_gib"] == 48.21
    assert captured["kv_profile"]["kv_gib"] == 21.05
    assert captured["kv_allocated"]["kv_tokens"] == 326104
    assert captured["kv_allocated"]["estimated_concurrency"] == 2.55
    assert captured["backend"]["value"] == "triton_attn"


@pytest.mark.parametrize(
    ("error", "category"),
    [
        ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 32.00 MiB.", "gpu_memory"),
        ("ValueError: No available memory for the cache blocks", "kv_cache"),
        ("RuntimeError: Failed to build extension from flashinfer via ninja", "compiler"),
        ("ValueError: max_model_len (128000) exceeds the derived context length", "context"),
        ("vllm serve: error: unrecognized arguments: --invalid", "arguments"),
        ("ImportError: undefined symbol", "dependency"),
        ("ValidationError: Unsupported max_soft_tokens value", "multimodal"),
        ("RuntimeError: No supported attention backend", "backend"),
        ("RuntimeError: CUDA error: no kernel image", "cuda"),
        ("OSError: [Errno 12] Cannot allocate memory", "host_memory"),
        ("RuntimeError: mystery", "unclassified"),
    ],
)
def test_failure_categories(tmp_path, error, category):
    (event,) = _events(tmp_path, [error + " private.example secret-123"])
    assert event["category"] == category


def test_protocol_and_injected_payloads(tmp_path):
    obj = {
        "snapshot": worker.checkpoint(),
        "command": worker.options(50100, 13),
        "gpu": "NVIDIA RTX 6000D",
        "versions": {"vllm": "0.34.0", "torch": "secret-123"},
        "key": "secret-123",
    }
    events = _events(
        tmp_path,
        [
            worker.STAGE + "secret-123",
            worker.META + json.dumps(obj),
            worker.META + json.dumps(dict(obj, command=["secret-123"])),
            worker.STOPPED + json.dumps({"reason": "stop", "exit_code": -15, "bad": "secret-123"}),
            worker.STAGE + "f" * 64,
            worker.SAMPLE + '{"oom_kill":2,"gpu_used_mib":1024,"secret-123":1}',
            worker.SAMPLE + '{"oom_kill":3,"gpu_used_mib":52345,"disk_free_mib":"secret-123"}',
            worker.SAMPLE + "[1,2,3]",
            worker.DIAGNOSTIC + '{"event":"secret-123"}',
            f"authorization: Bearer {obj['key']}",
            "WARNING https://private.example/path",
        ],
    )
    stats = diagnostics.summary(events)
    assert stats["peak_observed_gpu_mib"] == 52345
    assert stats["oom_kill_delta"] == 1
    assert stats["failure_categories"] == {"invalid_worker_metadata": 1}
    (metadata,) = server.shared._events(tmp_path / "events", worker.META)
    assert metadata["gpu"] == "NVIDIA RTX 6000D" and metadata["versions"] == {"vllm": "0.34.0"}


def test_disable_capture_after_ready(tmp_path):
    ready = Event()
    ready.set()
    events = _events(
        tmp_path,
        [
            "OutOfMemoryError: secret-123",
            worker.STAGE + "engine_start",
            worker.SAMPLE + '{"gpu_used_mib":7}',
            worker.STOPPED + '{"reason":"stop","exit_code":-15}',
        ],
        ready,
    )
    assert [x["event"] for x in events] == ["shutdown"]


def test_resource_readings(tmp_path, monkeypatch, capsys):
    (tmp_path / "memory.max").write_text("max")
    (tmp_path / "memory.current").write_text(str(6 * 1024**3))
    (tmp_path / "memory.events").write_text("oom 1\noom_kill 4\n")
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **kw: "51000, 29990, 83")
    worker._resources(tmp_path)
    sample = json.loads(capsys.readouterr().out.strip().removeprefix(worker.SAMPLE))
    assert "memory_limit_mib" not in sample and sample["memory_current_mib"] == 6144
    assert sample["oom_kill"] == 4 and sample["gpu_free_mib"] == 29990 and sample["gpu_busy_pct"] == 83


def test_skips_unknown_telemetry(tmp_path, monkeypatch, capsys):
    def offline(*args, **kwargs):
        raise OSError("secret-123")

    monkeypatch.setattr(worker.subprocess, "check_output", offline)
    monkeypatch.setattr(worker.shutil, "disk_usage", offline)
    worker._resources(tmp_path)
    assert capsys.readouterr().out.strip() == worker.SAMPLE + "{}"


def test_supervisor_disables_sampling_on_ready(monkeypatch, capsys):
    import os
    from types import SimpleNamespace

    rd, wr = os.pipe()
    with os.fdopen(wr, "wb") as stream:
        stream.write(b"R")
    samples = []
    child = SimpleNamespace(poll=lambda: None, returncode=-15)
    monkeypatch.setattr(worker.resource, "setrlimit", lambda *a: None)
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    monkeypatch.setattr(worker, "_start", lambda *a: child)
    monkeypatch.setattr(worker.base, "stop_group", lambda *a: None)
    monkeypatch.setattr(worker, "_resources", lambda: samples.append(1))
    with os.fdopen(rd, "rb") as stream:
        monkeypatch.setattr(worker.sys, "stdin", stream)
        assert worker.supervise(50010, 13, 30) == 0
    assert len(samples) == 1
    assert json.loads(capsys.readouterr().out.strip().removeprefix(worker.STOPPED)) == {
        "reason": "stop",
        "exit_code": -15,
    }
