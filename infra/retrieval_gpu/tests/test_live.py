"""A real local socket and harness client with synthetic BM25 or a stand-in SSH process."""

import json
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

from infra.retrieval_gpu import live
from infra.retrieval_gpu.bundle import live_files
from infra.retrieval_gpu.client import LOOPBACK, search
from infra.retrieval_gpu.transport import process
from retrieval.records import read, rows


def test_private_local_search_works_with_harness_and_standalone_client(site, locked):
    locked("bm25_page")
    script = """
import sys, os, json, subprocess
from agent.harness.retrieval import RetrievalClient
from infra.retrieval_gpu.client import COMMAND
assert sys.argv[1] == os.environ[COMMAND]
with_client = RetrievalClient(sys.argv[1])
assert with_client.search("taga1", 1)[0].page_id.startswith("aaa")
result=json.loads(subprocess.check_output([sys.executable, "-m", "infra.retrieval_gpu",
    "search", "--query", "tagb1", "--k", "1"]))
assert result[0]["page_id"].startswith("bbb")
"""
    folder = live.live([sys.executable, "-c", script, "{retrieval_cmd}"], root=site.root, seconds=60)
    assert read(folder / "work.json") == {"models": [], "requests": 2}
    assert [r["ordinal"] for r in rows(folder / "searches.jsonl")] == [1, 2]
    assert "taga1" not in (folder / "searches.jsonl").read_text()
    assert not list((site.root / "build").glob("retrieval-socket-*"))


def test_persistent_mixed_worker_receives_only_selected_data(fixtures, fake, locked, monkeypatch):
    site = fixtures
    locked("dense_page", "dense_image", "late_image")
    plan = live_files(site.root)
    page_id, sha = next(iter(plan.pages.items()))
    monkeypatch.setenv("HOST_SECRET", "synthetic")
    fake.producer = f"""
import sys, os, json
assert 'HOST_SECRET' not in os.environ
print("CC_STREAM_READY",flush=True)
for i,line in enumerate(sys.stdin):
    message=json.loads(line)
    assert set(message)=={{"query","k","language"}}
    assert message["query"] == ["retrieval initialization","first","second"][i]
    print(json.dumps([{{"page_id":{page_id!r},"image_sha256":{sha!r},"rank":1,"score":i}}]), flush=True)
"""
    script = """
from infra.retrieval_gpu.client import search
assert search("first", 1)[0]["score"]==1
assert search("second", 1)[0]["score"]==2
"""
    folder = live.live([sys.executable, "-c", script], root=site.root, seconds=60)
    assert read(folder / "work.json") == {"models": ["dense", "late"], "requests": 2}
    assert fake.terminated == ["retrieval-live"]
    assert fake.leases[0][1]["mem"] == 75000
    assert fake.commands == [("live", [])]
    uploaded = fake.uploads[0]
    assert any(k.endswith("dense-text/corpus/embeddings.npy") for k in uploaded)
    assert any(k.endswith("dense-image/corpus/embeddings.npy") for k in uploaded)
    assert any(k.endswith("late-image/corpus/tokens.npy") for k in uploaded)
    assert not any(
        k.startswith(("benchmark/", "runs/", "data/"))
        or "late-text" in k
        or k.endswith(("queries.jsonl", "rankings.jsonl", "image.jsonl", "text.jsonl", ".env", ".sqlite"))
        for k in uploaded
    )


@pytest.mark.parametrize("crash", ["harness", "worker"])
def test_worker_released_on_abort(fixtures, fake, locked, crash):
    locked("dense_page")
    fake.producer = (
        """
import sys
print("CC_STREAM_READY",flush=True)
for line in sys.stdin:
    print("[]",flush=True)
"""
        if crash == "harness"
        else 'print("CC_STREAM_READY",flush=True)'
    )
    with pytest.raises((RuntimeError, ValueError, OSError)):
        live.live([sys.executable, "-c", "raise SystemExit(4)"], root=fixtures.root, seconds=60)
    assert fake.terminated == ["retrieval-live"]
    assert not list((fixtures.root / "build").glob("retrieval-socket-*"))
    manifest = next((fixtures.root / "runs").glob("*-retrieval-live-*/manifest.json"))
    assert read(manifest)["abort"]


def test_endpoint_is_private_and_rejects_non_authorized_requests(site, locked):
    locked("bm25_page")
    service = live.Service(live_files(site.root), site.root, lambda *_: [], lambda: True, None, site.root)
    with live.endpoint(service, site.root) as config:
        info = read(config)
        assert not config.stat().st_mode & 0o077
        assert not config.parent.stat().st_mode & 0o077
        with socket.create_connection((LOOPBACK, info["port"]), timeout=3) as sock:
            request = {"query": "q", "language": "en", "k": 1, "token": "wrong"}
            sock.sendall(json.dumps(request).encode() + b"\n")
            assert json.loads(sock.recv(512)) == {"error": "search_failed"}
        assert service.count == 0
        with pytest.raises(RuntimeError, match="failed"):
            search("q", 11, connection=config)
        assert search("q", 1, connection=config) == []
        config.chmod(0o644)
        with pytest.raises(PermissionError):
            search("q", 1, connection=config)
        assert service.count == 1
    assert not config.exists()
    with pytest.raises(OSError):
        socket.create_connection((LOOPBACK, info["port"]), timeout=3)


def test_translation_lives_on_host_and_only_for_german(site, locked, monkeypatch):
    locked("bm25_en_page")
    seen = []

    def translate(query, language, **options):
        assert language == "de" and options == {"root": site.root, "local_port": 12000}
        return "translated"

    def backend(payload, _timeout):
        seen.append(payload)
        return []

    monkeypatch.setattr(live, "translation_for", translate)
    service = live.Service(live_files(site.root), site.root, backend, lambda: True, 12000, site.root)
    with live.endpoint(service, site.root) as config:
        for language in ("de", "en"):
            search("a request", 1, connection=config, language=language)
    assert seen == [
        {"query": "a request", "k": 1, "language": "de", "translation": "translated"},
        {"query": "a request", "k": 1, "language": "en"},
    ]


def test_malformed_result_terminates_session(local):
    plan = SimpleNamespace(frozen={"channels": ["dense_page"]}, pages={"p": "s", "q": "s"})
    hit = {"rank": 1, "page_id": "p", "score": 1, "image_sha256": "s"}
    for updates in (
        {"rank": 2},
        {"page_id": "missing"},
        {"score": float("inf")},
        {"image_sha256": "other"},
    ):
        with pytest.raises(ValueError):
            live._validated([{**hit, **updates}], plan.pages, 1)
    service = live.Service(
        plan, local, lambda *_: [hit, {**hit, "page_id": "q", "rank": 2}], lambda: True, None
    )
    request = {"query": "q", "language": "en", "k": 2, "token": service.token}
    with pytest.raises(ValueError):
        service.request(request)
    assert service.failed.is_set()
    with pytest.raises(ValueError, match="stopping"):
        service.request(request)


def test_ssh_timeout_terminates_process(local):
    with (
        process(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            local / "worker.log",
            stdin=subprocess.PIPE,
        ) as proc,
        pytest.raises(TimeoutError),
    ):
        live._exchange(proc, {"query": "q", "k": 1, "language": "en"}, 0.05)
    assert proc.poll() is not None


def test_live_lexical_selection_only_sends_selected_projection(site, locked):
    locked("bm25_en_page")
    plan = live_files(site.root)
    assert any(path.endswith("/text_en.jsonl") for path in plan.files)
    assert not any(
        path.endswith(("/text.jsonl", "/queries.jsonl", "/translations.json")) for path in plan.files
    )
