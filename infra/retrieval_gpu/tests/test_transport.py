"""Reject unexpected names, redirects, file types and framing before publication."""

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from infra.retrieval_gpu import stream
from infra.retrieval_gpu.artifacts import Job
from infra.retrieval_gpu.bundle import batch, worker_files
from infra.retrieval_gpu.transport import (
    HERE,
    Remote,
    receive,
    synchronize,
    upload,
)
from retrieval.records import code_hashes


def _frame(name, body=b"ok", **changes):
    header = {"name": name, "size": len(body), "sha256": hashlib.sha256(body).hexdigest(), **changes}
    return json.dumps(header).encode() + b"\n" + body


@pytest.mark.parametrize(
    "name",
    [
        "../outside",
        "dir/../outside",
        "/absolute",
        "a//b",
        ".",
        "..",
        ".env",
        r"dir\bad",
        "name\nline",
        "a/./bad",
        "a/.ssh/key",
        "-/../file",
    ],
)
def test_paths_even_if_allowlisted_cannot_escape(local, name):
    with pytest.raises(ValueError, match="path"):
        receive(io.BytesIO(_frame(name)), local, {name: 4}, lambda *_: None)
    assert not list(local.iterdir())


@pytest.mark.parametrize(
    "changes",
    [
        {"size": 0},
        {"size": -1},
        {"size": True},
        {"size": 5},
        {"sha256": "x"},
        {"size": 3},
        {"sha256": "a" * 64},
    ],
)
def test_malformed_or_truncated_frame_never_left_in_place(local, changes):
    with pytest.raises(ValueError):
        receive(io.BytesIO(_frame("ok", **changes)), local, {"ok": 4}, lambda *_: None)
    assert not (local / "ok").exists()


def test_symlink_and_existing_objects_rejected(local):
    dest = local / "dest"
    dest.mkdir()
    target = local / "outside"
    target.mkdir()
    (dest / "redirect").symlink_to(target, target_is_directory=True)
    name = "redirect/ok"
    with pytest.raises(ValueError, match="Indirect"):
        receive(io.BytesIO(_frame(name)), dest, {name: 4}, lambda *_: None)
    assert not list(target.iterdir())
    (dest / "ok").write_text("prior")
    with pytest.raises(FileExistsError):
        receive(io.BytesIO(_frame("ok")), dest, {"ok": 4}, lambda *_: None)
    assert (dest / "ok").read_text() == "prior"


def test_duplicate_unauthorized_or_missing_file_raises(local):
    for data in (_frame("other"), b'{"finished":true}\n', _frame("ok") + _frame("ok")):
        with pytest.raises(ValueError):
            receive(io.BytesIO(data), local, {"ok": 4}, lambda *_: None)


def test_allowlisted_tar_omits_local_metadata_and_unregistered_files(site):
    sources = worker_files(site.root)
    assert set(code_hashes()) == {
        path for path in sources if path.startswith("retrieval/") and path.endswith(".py")
    }
    archive = io.BytesIO()
    upload(archive, sources)
    archive.seek(0)
    with tarfile.open(fileobj=archive) as reader:
        assert set(reader.getnames()) == set(sources)
        for obj in reader.getmembers():
            assert obj.isfile() and obj.mode == (0o700 if obj.name == "uv" else 0o600)
            assert not obj.uname and not obj.gname
            assert not any(part in obj.name for part in (".env", "/tests/", "benchmark/", ".git"))
    bogus = site.root / "link"
    bogus.symlink_to(site.root / ".env")
    with pytest.raises(ValueError, match="regular"):
        upload(io.BytesIO(), {"allowed": bogus})


@pytest.mark.parametrize("jobname", ["dense-image", "late-text"])
def test_worker_stream_emits_exact_files(fixtures, monkeypatch, jobname):
    model, modality = jobname.split("-")
    data = batch(fixtures.root, fixtures.index, [modality])
    job = Job(data, model, modality)
    monkeypatch.chdir(fixtures.root)

    def synthesize(args, **kwargs):
        assert args == fixtures.jobs[jobname]
        assert kwargs["stdin"] == subprocess.DEVNULL
        output = Path(args[args.index("--output-dir") + 1])
        shutil.copytree(fixtures.remote / jobname, output)
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    monkeypatch.setattr(stream.subprocess, "Popen", synthesize)
    buffer = io.BytesIO()
    assert stream.produce(job.command, buffer) == 0
    buffer.seek(0)
    out = fixtures.root / "reconstructed"
    out.mkdir()
    received = {}
    receive(buffer, out, job.expected(), lambda name, digest, size: received.update({name: digest}))
    assert set(received) == set(job.expected())
    assert not buffer.read()
    assert not any(x.startswith("corpus/") and x.endswith(job.vector) for x in received)


def test_worker_entrypoint_is_scoped(local):
    shell = HERE / "worker.sh"
    subprocess.run(["bash", "-n", shell], check=True)
    entry = shell.read_text()
    assert "./uv venv --python 3.12 .venv" in entry and "./uv pip install " in entry
    assert "python3 -m retrieval serve --worker" in entry
    args = Remote(["ssh", "-T", "worker"], local).args("run", "query; exit")
    assert args[:3] == ["ssh", "-T", "worker"]
    assert "env -i " in args[-1] and "'query; exit'" in args[-1]
    incoming = io.BytesIO(b"banner\n\nCC_STREAM_READY\nnext\n")
    synchronize(incoming)
    assert incoming.read() == b"next\n"
    with pytest.raises(ValueError):
        synchronize(io.BytesIO(b"incomplete"))
