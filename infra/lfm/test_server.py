"""Offline deployment tests. No credentials, real SSH, model imports or inference."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from infra.lfm import Server, probe, serve, server, worker

SSH = [
    "ssh",
    "-T",
    "-F",
    "/dev/null",
    "-o",
    "ClearAllForwardings=yes",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "root@192.0.2.1",
]


def test_lock_and_model_contract():
    spec = worker.checkpoint()
    assert spec["repo_id"] == "LiquidAI/LFM3-VL-2B"
    assert spec["files"]["model.safetensors"] == {
        "bytes": 3836417920,
        "sha256": "a9bb8b1c159c9d6c3007bc1c7ad8018b599f759d97da2701714e37426283e131",
    }
    assert len(spec["files"]) == 15
    cmd = worker.options(43210, 123, "0.5")
    for flag, value in {
        "--host": "127.0.0.1",
        "--port": "43210",
        "--model-impl": "vllm",
        "--served-model-name": worker.MODEL,
        "--cpu-offload-gb": "0",
        "--seed": "123",
        "--dtype": "bfloat16",
        "--max-model-len": "128000",
        "--reasoning-parser": "qwen3",
        "--tool-call-parser": "qwen3_coder",
        "--default-chat-template-kwargs": '{"enable_thinking":false}',
    }.items():
        assert cmd[cmd.index(flag) + 1] == value
    assert "--enable-auto-tool-choice" in cmd and "--enforce-eager" in cmd
    lock = (server.HERE / "requirements.lock").read_text()
    for package in ("vllm==0.34.0", "torch==2.14.0", "transformers==5.22.0", "nvidia-cuda-nvcc==13.0.88"):
        assert package in lock


def test_file_verification(tmp_path):
    data = b"example"
    (tmp_path / "test").write_bytes(data)
    expected = {"test": {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}
    worker.verify_files(tmp_path, expected)
    (tmp_path / "test").write_bytes(data.upper())
    with pytest.raises(ValueError, match="digest"):
        worker.verify_files(tmp_path, expected)
    (tmp_path / "extra").touch()
    with pytest.raises(ValueError, match="Unexpected"):
        worker.verify_files(tmp_path, expected)


def test_gpu_guard_and_headroom(monkeypatch):
    assert float(worker.check_memory(14 * worker.GIB, 48 * worker.GIB, True)) == 0.25
    assert float(worker.check_memory(24 * worker.GIB, 24 * worker.GIB, False)) == 0.75
    with pytest.raises(RuntimeError, match="VRAM"):
        worker.check_memory(13 * worker.GIB, 48 * worker.GIB, True)
    monkeypatch.setattr(worker.shutil, "disk_usage", lambda _: SimpleNamespace(free=30 * worker.GIB))
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **k: "7.5, 24576, 581.1\n")
    with pytest.raises(RuntimeError, match="CUDA"):
        worker.install()


def test_no_host_environment(monkeypatch):
    monkeypatch.setenv("PRIVATE_TEST_SECRET", "synthetic")
    env = worker.isolated_env()
    assert "PRIVATE_TEST_SECRET" not in env
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert env["VLLM_TARGET_DEVICE"] == "cuda"


def test_ssh_scope_and_payload(tmp_path):
    original = SSH.copy()
    forward = server._ssh(SSH, forwarding=(25252, 35353))
    assert SSH == original
    assert "ClearAllForwardings=yes" in server._ssh(SSH)
    assert "ClearAllForwardings=yes" not in forward
    assert "ExitOnForwardFailure=yes" in forward and "StrictHostKeyChecking=yes" in forward
    assert forward[-3:] == ["-L", "127.0.0.1:25252:127.0.0.1:35353", SSH[-1]]
    fake_uv = tmp_path / "uv"
    fake_uv.write_text("test")
    with tarfile.open(fileobj=io.BytesIO(server._payload(fake_uv))) as archive:
        assert set(archive.getnames()) == {"uv", "requirements.lock", "worker.py", "checkpoint.json"}
        assert archive.getmember("uv").mode == 0o700


def test_ssh_forwards_with_openssh():
    # OpenSSH's -G prints configuration and exits without connecting.
    result = subprocess.run(
        ["ssh", "-G", *server._ssh(SSH, forwarding=(25252, 35353))[1:]],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "localforward [127.0.0.1]:25252 [127.0.0.1]:35353" in result.stdout
    assert "exitonforwardfailure yes" in result.stdout


def test_terminate_only_own_session():
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        assert os.getpgid(process.pid) != os.getpgrp()
        worker.stop_group(process)
        assert process.returncode != 0


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(server.record, "git", lambda *_: "synthetic")

    def offline_ssh(args, *, forwarding=None):
        assert args == SSH
        if not forwarding:
            return [sys.executable, "-c", "import sys; assert sys.stdin.buffer.read() == b'fixture'"]
        metadata = worker.META + json.dumps({"snapshot": worker.checkpoint()})
        stopped = worker.STOPPED + json.dumps({"reason": "stop", "exit_code": -15})
        code = f"import sys; print({metadata!r},flush=True); sys.stdin.read(); print({stopped!r})"
        return [sys.executable, "-c", code]

    def offline_models(session, url, **kwargs):
        assert session.trust_env is False
        assert url.startswith("http://127.0.0.1:") and url.endswith("/v1/models")
        return SimpleNamespace(
            status_code=200, json=lambda: {"data": [{"id": worker.MODEL, "max_model_len": 128000}]}
        )

    monkeypatch.setattr(server, "_ssh", offline_ssh)
    monkeypatch.setattr(server, "_payload", lambda _: b"fixture")
    monkeypatch.setattr(server.requests.Session, "get", offline_models)
    monkeypatch.setattr(server.vast, "lease", Mock(side_effect=AssertionError("unexpected lease")))
    monkeypatch.setattr(server.shutil, "which", lambda _: sys.executable)


def test_shared_lifecycle(tmp_path, offline):
    with serve(tmp_path, ssh=SSH, seconds=60, startup_seconds=8) as endpoint:
        assert endpoint.env == {
            "CARDIOCITE_LFM3_BASE_URL": endpoint.url,
            "CARDIOCITE_LFM3_MODEL_ID": "LiquidAI/LFM3-VL-2B",
        }
        folder = endpoint.run_dir
        assert (folder / "ready.json").is_file()
    assert json.loads((folder / "stopped.json").read_text())["reason"] == "stop"
    result = json.loads((folder / "manifest.json").read_text())
    assert result["shared"] and result["abort"] is None
    assert result["outputs_sha256"]["worker.log"] == server.record.sha(folder / "worker.log")
    with pytest.raises(FileExistsError), serve(tmp_path, ssh=SSH):
        pytest.fail("unexpected overwrite")


def test_owned_lease_releases_on_abort(tmp_path, offline, monkeypatch):
    events = []

    @contextmanager
    def fake_lease(folder, job, **kw):
        assert job == "lfm3" and kw["seconds"] == 90
        events.append("owned")
        try:
            yield SSH
        finally:
            assert (folder / "stopped.json").exists()
            events.append("released")

    monkeypatch.setattr(server.vast, "lease", fake_lease)
    with pytest.raises(LookupError), serve(tmp_path, seconds=90, startup_seconds=8):
        raise LookupError("abort")
    assert events == ["owned", "released"]
    assert json.loads((tmp_path / "lfm" / "manifest.json").read_text())["abort"] == "LookupError"


def test_wrong_endpoint_refused(tmp_path, monkeypatch):
    (tmp_path / "worker.log").write_text(worker.META + json.dumps({"snapshot": worker.checkpoint()}) + "\n")
    monkeypatch.setattr(
        server.requests.Session,
        "get",
        lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: {"data": [{"id": "other"}]}),
    )
    with pytest.raises(RuntimeError, match="Wrong served"):
        server._wait(
            SimpleNamespace(poll=lambda: None),
            Server("http://127.0.0.1:1234/v1", tmp_path),
            time.monotonic() + 1,
        )


def _events(deltas):
    for delta in deltas:
        yield (
            b"data: "
            + json.dumps(
                {"id": "test", "model": worker.MODEL, "choices": [{"index": 0, "delta": delta}]}
            ).encode()
        )
    yield b"data: [DONE]"


def test_synthetic_streaming_probe(tmp_path, monkeypatch):
    server_instance = Server("http://127.0.0.1:1234/v1", tmp_path)

    @contextmanager
    def synthetic(session, url, **kwargs):
        assert session.trust_env is False
        data = kwargs["json"]
        assert data["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert data["tool_choice"] == "auto"
        if len(data["messages"]) == 1:
            deltas = [
                {
                    "tool_calls": [
                        {
                            "id": "call0",
                            "index": 0,
                            "function": {"name": "record_color", "arguments": '{"color":'},
                        }
                    ]
                },
                {"tool_calls": [{"index": 0, "function": {"arguments": '"red"}'}}]},
            ]
        else:
            assert data["messages"][-1]["tool_call_id"] == "call0"
            deltas = [{"content": "CC"}, {"content": "739"}]
        yield SimpleNamespace(iter_lines=lambda: _events(deltas), raise_for_status=lambda: None)

    monkeypatch.setattr(server.requests.Session, "post", synthetic)
    assert server_instance.probe()["receipt"] == "CC739"
    assert (tmp_path / "probe" / "verified.json").is_file()
    with pytest.raises(ValueError):
        Server("https://external.invalid/v1", tmp_path).probe()


def test_truncated_stream():
    with pytest.raises(RuntimeError, match="Incomplete"):
        probe._stream(SimpleNamespace(iter_lines=list), io.StringIO(), worker.MODEL)
