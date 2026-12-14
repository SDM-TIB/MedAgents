"""Offline-only P5 deployment tests. No network, lease, model imports or inference."""

import base64
import hashlib
import io
import json
import os
import sys
import tarfile
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from infra.gemma import Server, serve, server, worker


def test_google_identity_and_flags():
    lock = worker.checkpoint()
    assert lock["repo_id"] == "google/gemma-4-26B-A4B-it"
    assert lock["revision"] == "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    assert len(lock["files"]) == 9
    assert (
        sum(obj["bytes"] for name, obj in lock["files"].items() if name.endswith(".safetensors"))
        == 51612009916
    )
    cmd = worker.options(33001, 45)
    for flag, value in {
        "--host": "127.0.0.1",
        "--port": "33001",
        "--tensor-parallel-size": "1",
        "--revision": lock["revision"],
        "--tokenizer-revision": lock["revision"],
        "--served-model-name": "gemma-4-26b-a4b-it-" + lock["revision"],
        "--dtype": "bfloat16",
        "--safetensors-load-strategy": "lazy",
        "--moe-backend": "triton",
        "--cpu-offload-gb": "0",
        "--model-impl": "vllm",
        "--max-model-len": "128000",
        "--max-num-seqs": "8",
        "--max-num-batched-tokens": "4096",
        "--seed": "45",
    }.items():
        assert cmd[cmd.index(flag) + 1] == value
    assert json.loads(cmd[cmd.index("--limit-mm-per-prompt") + 1])["image"] >= 2
    assert json.loads(cmd[cmd.index("--mm-processor-kwargs") + 1])["max_soft_tokens"] == 1120
    assert {
        "--enforce-eager",
        "--disable-flashinfer-autotune",
        "--enable-chunked-prefill",
        "--enable-hybrid-kv-cache-manager",
    }.issubset(cmd)
    assert "--api-key" not in cmd and "--trust-remote-code" not in cmd


def test_archive_is_closed(tmp_path):
    uv = tmp_path / "uv"
    uv.write_bytes(b"fixture")
    with tarfile.open(fileobj=io.BytesIO(server._archive(uv))) as archive:
        assert set(archive.getnames()) == {
            "uv",
            "worker.py",
            "base_worker.py",
            "checkpoint.json",
            "requirements.lock",
        }
        assert archive.getmember("uv").mode == 0o700
        assert b"vllm==0.34.0" in archive.extractfile("requirements.lock").read()
        assert archive.extractfile("checkpoint.json").read() == worker.LOCK.read_bytes()


@pytest.mark.parametrize(
    "devices", ["79000,78500", "81559,81600", "81559,76000", "97400,50000", "97600,97100\n97600,97100"]
)
def test_hardware_rejection(devices, monkeypatch):
    monkeypatch.setattr(worker.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * worker.base.GIB))
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **kw: devices)
    install = Mock(side_effect=AssertionError("unexpected installer call"))
    monkeypatch.setattr(worker.base, "install", install)
    with pytest.raises(RuntimeError, match="GPU"):
        worker.preflight()
    install.assert_not_called()


@pytest.mark.parametrize("mib", [81559, 85200, 85651, 97600])
def test_preflight_supports_dedicated_gpu(mib, monkeypatch):
    monkeypatch.setattr(worker.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * worker.base.GIB))
    monkeypatch.setattr(worker.subprocess, "check_output", lambda *a, **kw: f"{mib},{mib - 512}")
    install = Mock()
    monkeypatch.setattr(worker.base, "install", install)
    worker.preflight()
    install.assert_called_once_with()


def test_key_in_anonymous_pipe_survives_exec(tmp_path, monkeypatch):
    # A disposable stub uses the exact exec pattern in the shared bootstrap.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "worker.py").write_text(
        "import os,sys\n"
        "assert 'VLLM_API_KEY' not in os.environ\n"
        "if sys.argv[1]=='install':\n"
        "    os.execv(sys.executable,['python','-u','worker.py','launch',*sys.argv[2:]])\n"
        "with os.fdopen(int(sys.argv[4]),'rb') as pipe: key=pipe.read()\n"
        "assert len(key)==64 and key.decode() not in ' '.join(sys.argv)\n"
    )
    rd, wr = os.pipe()
    with os.fdopen(wr, "wb") as stream:
        stream.write(b"b" * 64 + b"\n")
    with os.fdopen(rd, "r") as stream:
        monkeypatch.setattr(worker.sys, "stdin", stream)
        with worker._start(22099, 123) as process:
            assert process.wait(timeout=5) == 0


def test_capture_filters_untrusted_text_and_credentials(tmp_path):
    private = b"b" * 64
    marker = worker.STAGE.encode()
    data = io.BytesIO(
        b"arbitrary transcript\n"
        + private
        + b"\n"
        + marker
        + private
        + b"\nRuntimeError: untrusted text\n"
        + marker
        + b"provisioning\n"
    )
    log = tmp_path / "events"
    server._capture(data, log, private)
    saved = log.read_bytes()
    assert private not in saved and b"untrusted" not in saved and b"transcript" not in saved
    assert b"CC_GEMMA_DIAGNOSTIC" in saved and b"provisioning" in saved


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(server.record, "git", lambda *_: "synthetic")
    events = []
    key = hashlib.sha256(b"test frame only").hexdigest()
    original = server.secrets.token_hex
    monkeypatch.setattr(server.secrets, "token_hex", lambda n: key if n == 32 else original(n))

    @contextmanager
    def lease(folder, job, **kw):
        assert job == "gemma4" and kw["mem"] == 81000 and kw["disk"] >= 100
        events.append("lease")
        try:
            yield ["synthetic"]
        finally:
            events.append("release")
            assert (folder / "stopped.json").is_file()

    def ssh(args, *, forwarding=None):
        assert args == ["synthetic"]
        if not forwarding:
            return [sys.executable, "-c", "import sys; assert sys.stdin.buffer.read()==b'fixture'"]
        metadata = worker.META + json.dumps(
            {"snapshot": worker.checkpoint(), "command": worker.options(forwarding[1], 43)}
        )
        stopped = worker.STOPPED + json.dumps({"reason": "stop", "exit_code": -15})
        code = (
            "import sys,os\n"
            "key=sys.stdin.buffer.readline().decode().strip()\n"
            "assert len(key)==64 and key not in str(os.environ) and key not in str(sys.argv)\n"
            "print(key,flush=True)\n"
            f"print({metadata!r},flush=True)\n"
            "sys.stdin.read()\n"
            f"print({stopped!r},flush=True)\n"
        )
        return [sys.executable, "-c", code]

    def get(session, url, **kw):
        assert not session.trust_env and not kw["allow_redirects"] and url.endswith("/v1/models")
        if "headers" not in kw:
            events.append("denied")
            return SimpleNamespace(status_code=401)
        assert kw["headers"]["Authorization"] == "Bearer " + key
        events.append("authorized")
        return SimpleNamespace(
            status_code=200, json=lambda: {"data": [{"id": worker.SERVED, "max_model_len": 128000}]}
        )

    monkeypatch.setattr(server.vast, "lease", lease)
    monkeypatch.setattr(server.shared, "_ssh", ssh)
    monkeypatch.setattr(server.shutil, "which", lambda _: sys.executable)
    monkeypatch.setattr(server, "_archive", lambda _: b"fixture")
    monkeypatch.setattr(server.requests.Session, "get", get)
    return events, key


def test_finite_lease_and_nonpersistence(tmp_path, offline):
    events, key = offline
    with serve(tmp_path, seconds=90, startup_seconds=6, seed=43) as endpoint:
        assert endpoint.url == f"http://127.0.0.1:{endpoint.port}/v1"
        assert endpoint.env == {
            "CARDIOCITE_JUDGE_PORT": str(endpoint.port),
            "CARDIOCITE_JUDGE_API_KEY": key,
        }
        assert key not in repr(endpoint)
        assert (endpoint.run_dir / "ready.json").is_file()
    assert events == ["lease", "denied", "authorized", "release"]
    with pytest.raises(RuntimeError, match="closed"):
        _ = endpoint.env
    assert all(key.encode() not in p.read_bytes() for p in endpoint.run_dir.rglob("*") if p.is_file())
    manifest = json.loads((endpoint.run_dir / "manifest.json").read_text())
    assert manifest["abort"] is None
    assert "diagnostics.json" in manifest["outputs_sha256"]
    assert set(manifest["outputs_sha256"]) >= {"stopped.json", "worker.events", "ready.json", "start.json"}


def test_mandatory_authentication_and_release(tmp_path, offline, monkeypatch):
    events, _ = offline
    monkeypatch.setattr(server.requests.Session, "get", lambda *a, **k: SimpleNamespace(status_code=200))
    with (
        pytest.raises(RuntimeError, match="unauthenticated"),
        serve(tmp_path, seconds=90, startup_seconds=6, seed=43),
    ):
        pytest.fail("Unauthorized exposure")
    assert events == ["lease", "release"]
    assert json.loads((tmp_path / "gemma/manifest.json").read_text())["abort"] == "RuntimeError"


def test_release_on_interrupted_run(tmp_path, offline):
    events, _ = offline
    with pytest.raises(InterruptedError), serve(tmp_path, seconds=90, startup_seconds=6, seed=43):
        raise InterruptedError
    assert events[-1] == "release"
    assert json.loads((tmp_path / "gemma/manifest.json").read_text())["abort"] == "InterruptedError"


@pytest.mark.parametrize("correct", [True, False])
def test_probe_schema_images_and_authorization(tmp_path, monkeypatch, correct):
    endpoint = Server(37870, tmp_path, 99)

    def post(session, url, **kw):
        assert url == "http://127.0.0.1:37870/v1/chat/completions"
        assert not session.trust_env and not kw["allow_redirects"]
        assert kw["headers"]["Authorization"] == "Bearer " + endpoint.env["CARDIOCITE_JUDGE_API_KEY"]
        data = kw["json"]
        assert data["model"] == worker.SERVED and data["seed"] == 99 and not data["stream"]
        assert data["response_format"]["type"] == "json_schema"
        schema = data["response_format"]["json_schema"]
        assert schema["strict"] and set(schema["schema"]["required"]) == {"first", "second"}
        images = data["messages"][1]["content"][1:]
        assert data["chat_template_kwargs"] == {"enable_thinking": False} and not data["include_reasoning"]
        assert [x["image_url"]["url"].split(",")[0] for x in images] == [
            "data:image/png;base64",
            "data:image/webp;base64",
        ]
        colors = []
        for item in images:
            binary = base64.b64decode(item["image_url"]["url"].split(",")[1])
            with Image.open(io.BytesIO(binary)) as im:
                colors.append(im.getpixel((192, 192)))
        assert colors == [(255, 0, 0), (0, 0, 255)]
        answer = {"first": "red", "second": "blue"} if correct else {"first": "blue", "second": "red"}
        result = {
            "model": worker.SERVED,
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer)}}],
        }
        return SimpleNamespace(status_code=200, json=lambda: result)

    monkeypatch.setattr(server.requests.Session, "post", post)
    if correct:
        assert endpoint.probe()["answer"] == {"first": "red", "second": "blue"}
    else:
        with pytest.raises(RuntimeError, match="image order"):
            endpoint.probe()
        assert not (tmp_path / "probe/verified.json").exists()
    assert all(endpoint._token.encode() not in p.read_bytes() for p in (tmp_path / "probe").iterdir())
