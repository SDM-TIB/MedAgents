"""Synthetic pages, a stand-in worker process and a real loopback socket. No lease, no inference."""

import json
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from infra import vast
from infra.refine import wide_live, wide_worker
from infra.retrieval_gpu.client import search as client_search
from infra.retrieval_gpu.live import endpoint
from infra.retrieval_gpu.tests.conftest import fixtures, locked, offline, site  # noqa: F401
from infra.retrieval_gpu.transport import HERE as GPU_INFRA
from retrieval.adapter import LiveGPU
from retrieval.live import FrozenSearch
from retrieval.records import digest, read, rows

CHANNEL, LIMIT = wide_worker.CHANNEL, wide_worker.LIMIT
PAGES = 150


@pytest.fixture
def local():
    with tempfile.TemporaryDirectory(dir=GPU_INFRA.parents[1] / "build", prefix="refine-wide-") as tmp:
        yield Path(tmp)


def frozen_search(channels=(CHANNEL,)):
    """An unloaded FrozenSearch around the real LiveGPU ranking code with fixed scores."""
    items = {
        f"i{n:03d}": {"page_id": f"p{n:03d}", "image_sha256": f"{n:064x}", "unit": "image"}
        for n in range(PAGES)
    }
    items["i149"]["image_sha256"] = items["i148"]["image_sha256"]  # two pages share one image
    scores = {key: float((n * 37) % 101) for n, key in enumerate(items)}  # contains tied scores
    scores["i007"] = -1e9  # a page without token vectors never enters the ranking
    order = sorted(items, key=lambda key: -scores[key])

    class Channel:
        ids = tuple(items)

        def encode_query(self, query):
            return np.array([1.0], dtype=np.float32)

        def search_by_vector(self, vector, *, top_k, use_cuda):
            assert use_cuda and top_k == 0 and vector.dtype == np.float16
            return [
                SimpleNamespace(to_dict=lambda r=rank, k=key: {"rank": r, "id": k, "score": scores[k]})
                for rank, key in enumerate(order, 1)
            ]

        def close(self):
            pass

    search = FrozenSearch.__new__(FrozenSearch)
    search.channels, search.items, search.lexical = tuple(channels), items, {}
    search.lock, search.closed, search.worker = threading.Lock(), False, True
    search.gpu = LiveGPU(None, {}, [], items)
    search.gpu.channels = search.channels
    search.gpu.indices = {"late-image": Channel()}
    return search


def pages_of(search):
    return {item["page_id"]: item["image_sha256"] for item in search.items.values()}


def service_for(folder, backend):
    (folder / "retrieval").mkdir()
    (folder / wide_live.FREEZE).write_text("synthetic freeze\n")
    plan = SimpleNamespace(frozen={"channels": [CHANNEL]}, pages=pages_of(frozen_search()))
    return wide_live.WideService(plan, folder, backend, lambda: True, folder)


def worker_backend(search, freeze_sha256):
    def backend(payload, _timeout):
        sink = StringIO()
        wide_worker.serve(search, freeze_sha256, StringIO(json.dumps(payload) + "\n"), sink)
        return json.loads(sink.getvalue())

    return backend


def test_first_ten_pages_equal_the_frozen_search():
    search = frozen_search()
    frozen = search("  heart failure  ", 10)
    assert len(frozen) == 10
    assert wide_worker.wide(search, "  heart failure  ", 10) == frozen
    hundred = wide_worker.wide(search, "heart failure", LIMIT)
    assert hundred[:10] == frozen
    assert len(hundred) == LIMIT and [hit["rank"] for hit in hundred] == list(range(1, LIMIT + 1))
    assert len({hit["image_sha256"] for hit in hundred}) == LIMIT
    for k in (1, 9, 11, 37):
        assert wide_worker.wide(search, "heart failure", k) == hundred[:k]
    everything = search.gpu.rankings("heart failure")[CHANNEL]
    assert len(everything) == PAGES - 2 and "p007" not in {hit.page_id for hit in everything}


@pytest.mark.parametrize("k", [0, -1, LIMIT + 1, 10.0, "10", True, None])
def test_page_budget_bounds(k):
    with pytest.raises(ValueError, match="budget"):
        wide_worker.wide(frozen_search(), "query", k)


@pytest.mark.parametrize("query", ["", "   ", None, 7])
def test_empty_or_non_text_query_is_refused(query):
    with pytest.raises(ValueError, match="non-empty"):
        wide_worker.wide(frozen_search(), query, 5)


@pytest.mark.parametrize("channels", [("late_page",), ("late_image", "bm25_page"), ("dense_image",), ()])
def test_worker_refuses_other_frozen_channels(channels):
    search = frozen_search(channels)
    with pytest.raises(ValueError, match="late-image channel alone"):
        wide_worker.wide(search, "query", 5)
    search.channels = (CHANNEL,)
    search.close()
    with pytest.raises(ValueError, match="Closed"):
        wide_worker.wide(search, "query", 5)


def test_worker_protocol_reports_identity_and_errors():
    sink = StringIO()
    lines = ['{"query":"q","k":2}', '{"query":"q","k":101}', '{"query":"q","k":1,"language":"en"}', "[]"]
    wide_worker.serve(frozen_search(), "f" * 64, StringIO("\n".join(lines) + "\n"), sink)
    first, *errors = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert set(first) == {"channel", "freeze_sha256", "hits"}
    assert first["channel"] == CHANNEL and first["freeze_sha256"] == "f" * 64 and len(first["hits"]) == 2
    assert errors == [{"error": "ValueError"}] * 3


def test_host_guard_accepts_only_frozen_late_image(monkeypatch):
    def plan(channels, selected, models):
        frozen = {"channels": channels, "selected": selected}
        monkeypatch.setattr(
            wide_live, "live_files", lambda _root: SimpleNamespace(frozen=frozen, models=models)
        )
        return wide_live.wide_plan(Path("unused"))

    assert plan([CHANNEL], CHANNEL, {"late"}).models == {"late"}
    for arguments in (
        (["late_page"], "late_page", {"late"}),
        ([CHANNEL, "bm25_page"], "rrf+late_image+bm25_page", {"late"}),
        ([CHANNEL, "dense_image"], "rrf+late_image+dense_image", {"late", "dense"}),
        (["bm25_page"], "bm25_page", set()),
        ([CHANNEL], "rrf+late_image", {"late"}),
    ):
        with pytest.raises(ValueError, match="only for the frozen late-image"):
            plan(*arguments)


def test_service_counts_logs_and_limits_requests(tmp_path):
    search = frozen_search()
    service = service_for(tmp_path, None)
    service.backend = worker_backend(search, service.freeze_sha256)

    def ask(k=5, **changes):
        request = {"query": "follow up", "k": k, "language": None, "token": service.token}
        return service.request({**request, **changes})

    assert ask(LIMIT) == wide_worker.wide(search, "follow up", LIMIT)
    assert ask(10, language="de") == search("follow up", 10)
    for bad in ({"k": LIMIT + 1}, {"k": 0}, {"k": "5"}, {"query": " "}, {"language": "fr"}, {"token": "x"}):
        with pytest.raises(ValueError):
            ask(**bad)
    with pytest.raises(ValueError):
        service.request({"query": "q", "k": 5, "token": service.token})
    assert service.count == 2 and not service.failed.is_set()
    events = list(rows(tmp_path / "searches.jsonl"))
    assert [(e["ordinal"], e["k"], len(e["results"])) for e in events] == [(1, LIMIT, LIMIT), (2, 10, 10)]
    assert "follow up" not in (tmp_path / "searches.jsonl").read_text()
    assert len(json.dumps(events[0]["results"])) < 65536 // 2


def changed(reply, **updates):
    return {**reply, **updates}


@pytest.mark.parametrize(
    "damage",
    [
        lambda r: r["hits"],
        lambda r: {"error": "ValueError"},
        lambda r: changed(r, channel="late_page"),
        lambda r: changed(r, freeze_sha256="0" * 64),
        lambda r: changed(r, extra=1),
        lambda r: changed(r, hits=r["hits"] + r["hits"][:1]),
        lambda r: changed(r, hits=[r["hits"][1], r["hits"][0], *r["hits"][2:]]),
        lambda r: changed(r, hits=[changed(r["hits"][0], page_id="unknown"), *r["hits"][1:]]),
        lambda r: changed(r, hits=[changed(r["hits"][0], image_sha256="0" * 64), *r["hits"][1:]]),
        lambda r: changed(r, hits=[changed(r["hits"][0], score=float("nan")), *r["hits"][1:]]),
        lambda r: changed(r, hits=[changed(r["hits"][0], score=-1.0), *r["hits"][1:]]),
        lambda r: changed(r, hits=[changed(r["hits"][0], text="x"), *r["hits"][1:]]),
    ],
)
def test_foreign_or_malformed_reply_ends_the_session(tmp_path, damage):
    service = service_for(tmp_path, None)
    honest = worker_backend(frozen_search(), service.freeze_sha256)
    service.backend = lambda payload, timeout: damage(honest(payload, timeout))
    request = {"query": "q", "k": 5, "language": "en", "token": service.token}
    with pytest.raises(ValueError):
        service.request(request)
    assert service.failed.is_set() and service.count == 1
    service.backend = honest
    with pytest.raises(ValueError, match="stopping"):
        service.request(request)
    assert [e.get("abort") for e in rows(tmp_path / "searches.jsonl")] == ["ValueError"]


def test_slow_worker_ends_the_session(tmp_path):
    def backend(_payload, timeout):
        assert timeout == wide_live.REPLY_SECONDS == 110
        raise TimeoutError("Search worker output timed out")

    service = service_for(tmp_path, backend)
    with pytest.raises(TimeoutError):
        service.request({"query": "q", "k": 5, "language": None, "token": service.token})
    assert service.failed.is_set()


def test_unchanged_client_reaches_one_hundred_pages(tmp_path):
    (tmp_path / "build").mkdir()
    service = service_for(tmp_path, None)
    service.backend = worker_backend(frozen_search(), service.freeze_sha256)
    with endpoint(service, tmp_path) as connection:
        hits = client_search("q", LIMIT, connection=connection)
        assert len(hits) == LIMIT and client_search("q", 10, connection=connection) == hits[:10]
        with pytest.raises(RuntimeError, match="failed"):
            client_search("q", LIMIT + 1, connection=connection)
    assert service.count == 2


def test_worker_start_reuses_the_sealed_environment(tmp_path):
    args = wide_live.worker_args(SimpleNamespace(ssh=["ssh", "host"], workspace="/workspace/w"))
    assert args[:2] == ["ssh", "host"] and len(args) == 3
    assert args[2].startswith("cd /workspace/w && printf '\\nCC_STREAM_READY\\n' && exec env -i ")
    assert "python3 -m infra.refine.wide_worker" in args[2] and "retrieval serve" not in args[2]
    sealed = (GPU_INFRA / "worker.sh").read_text()
    exports = [line for line in sealed.splitlines() if line.startswith("export ")]
    assert len(exports) == sealed.count("export ") >= 7 and not any(line.endswith("\\") for line in exports)
    probe = wide_live.worker_environment() + '\necho "$HF_HOME|$PATH|$OMP_NUM_THREADS"'
    out = subprocess.check_output(
        ["env", "-i", "PATH=/usr/bin:/bin", "/bin/bash", "-euc", probe], cwd=tmp_path, text=True
    )
    home, path, threads = out.strip().split("|")
    assert home == f"{tmp_path}/hf-cache" and path.startswith(f"{tmp_path}/.venv/bin:") and threads == "4"


STAND_IN = """
import importlib.util, json, os, sys, threading
from types import SimpleNamespace
assert "HOST_SECRET" not in os.environ
spec = importlib.util.spec_from_file_location("wide_worker", sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
from retrieval.channels.fusion import Hit
pages = json.loads(sys.argv[2])
unique = sorted({image: page for page, image in sorted(pages.items(), reverse=True)}.items())
hits = [Hit(page, image, float(len(unique) - n)) for n, (image, page) in enumerate(unique)]
search = SimpleNamespace(channels=(worker.CHANNEL,), lock=threading.Lock(), closed=False,
    gpu=SimpleNamespace(rankings=lambda query: {worker.CHANNEL: hits}))
print("CC_STREAM_READY", flush=True)
worker.serve(search, sys.argv[3], sys.stdin, sys.stdout)
"""

HARNESS = """
import json, os, subprocess, sys
from agent.harness.retrieval import RetrievalClient, RetrievalError
from infra.retrieval_gpu.client import COMMAND, CONNECTION, search
assert sys.argv[1] == os.environ[COMMAND] and os.environ[CONNECTION]
client = RetrievalClient(sys.argv[1], pass_env=(CONNECTION,))
wide = client.search("first follow-up", 100)
assert len(wide) == int(sys.argv[2]) > 10
direct = search("first follow-up", 100)
assert [hit.page_id for hit in wide] == [hit["page_id"] for hit in direct]
assert search("first follow-up", 10) == direct[:10]
try:
    client.search("too wide", 101)
except RetrievalError:
    raise SystemExit(0)
raise SystemExit(5)
"""


@pytest.fixture
def leased(fixtures, locked, monkeypatch):  # noqa: F811
    site = fixtures  # noqa: F811
    locked(CHANNEL)
    log = SimpleNamespace(site=site, leases=[], released=[], uploads=[], stand_in=STAND_IN)
    pages = wide_live.wide_plan(site.root).pages
    freeze = digest(site.root / wide_live.FREEZE)

    @contextmanager
    def lease(folder, name, **parameters):
        log.leases.append((name, parameters))
        try:
            yield ["unused"]
        finally:
            log.released.append(name)

    class Remote:
        def __init__(self, _ssh, _folder):
            pass

        def bootstrap(self, files):
            log.uploads.append(files)

    def worker_args(_remote):
        script = str(wide_worker.__file__)
        return [sys.executable, "-B", "-c", log.stand_in, script, json.dumps(pages), freeze]

    monkeypatch.setattr(vast, "lease", lease)
    monkeypatch.setattr(wide_live, "Remote", Remote)
    monkeypatch.setattr(wide_live, "worker_args", worker_args)
    monkeypatch.setenv("HOST_SECRET", "synthetic")
    log.pages = pages
    return log


def test_harness_command_searches_wide_on_one_finite_lease(leased):
    root = leased.site.root
    images = len(set(leased.pages.values()))
    command = [sys.executable, "-B", "-c", HARNESS, "{retrieval_cmd}", str(images)]
    folder = wide_live.live(command, root=root, seconds=60)
    assert read(folder / "work.json") == {
        "channel": CHANNEL,
        "models": ["late"],
        "page_limit": LIMIT,
        "requests": 3,
    }
    events = list(rows(folder / "searches.jsonl"))
    # The request for 101 pages is refused before it is counted or reaches the worker.
    assert [(e["ordinal"], e["k"], len(e["results"])) for e in events] == [
        (1, 100, images),
        (2, 100, images),
        (3, 10, 10),
    ]
    assert "follow-up" not in (folder / "searches.jsonl").read_text()
    assert leased.leases == [
        ("retrieval-wide-live", {"seconds": 60, "disk": 140, "mem": 45000, "skip": ()})
    ]
    assert leased.released == ["retrieval-wide-live"]
    uploaded = leased.uploads[0]
    assert uploaded[wide_live.REMOTE_WORKER] == Path(wide_worker.__file__)
    assert any(name.endswith("late-image/corpus/tokens.npy") for name in uploaded)
    assert not any(
        name.startswith(("benchmark/", "runs/", "data/", "agent/"))
        or "late-text" in name
        or "dense-" in name
        or name.endswith(
            ("queries.jsonl", "rankings.jsonl", "image.jsonl", "text.jsonl", ".env", ".sqlite")
        )
        for name in uploaded
    )
    manifest = read(folder / "manifest.json")
    assert manifest["abort"] is None and manifest["parameters"]["page_limit"] == LIMIT
    assert not list((root / "build").glob("retrieval-socket-*"))


@pytest.mark.parametrize("failure", ["harness", "worker", "freeze", "deadline"])
def test_lease_is_released_on_abort(leased, failure):
    root = leased.site.root
    command = [sys.executable, "-c", "raise SystemExit(4)"]
    seconds = 60
    if failure == "worker":
        leased.stand_in = 'print("CC_STREAM_READY", flush=True)'
    elif failure == "freeze":
        leased.stand_in = STAND_IN.replace("sys.argv[3]", "'0' * 64")
    elif failure == "deadline":
        command = [sys.executable, "-c", "import time; time.sleep(30)"]
        seconds = 0.5
    with pytest.raises((RuntimeError, ValueError, OSError)) as error:
        if failure == "deadline":
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(wide_live, "require", lambda *_: None)
                wide_live.live(command, root=root, seconds=seconds)
        else:
            wide_live.live(command, root=root, seconds=seconds)
    assert isinstance(error.value, TimeoutError) == (failure == "deadline")
    assert leased.released == ["retrieval-wide-live"]
    assert not list((root / "build").glob("retrieval-socket-*"))
    manifest = next((root / "runs").glob("*-retrieval-wide-live-*/manifest.json"))
    assert read(manifest)["abort"]


def test_other_selection_never_requests_a_lease(fixtures, locked, monkeypatch):  # noqa: F811
    locked("late_page")
    with pytest.raises(ValueError, match="only for the frozen late-image"):
        wide_live.live([sys.executable, "-c", "pass"], root=fixtures.root, seconds=60)
    for seconds in (59, 21601):
        with pytest.raises(ValueError, match="finite"):
            wide_live.live([sys.executable, "-c", "pass"], root=fixtures.root, seconds=seconds)
    assert not list((fixtures.root / "runs").glob("*-retrieval-wide-live-*"))


def test_cli_requires_a_command_and_passes_limits(monkeypatch):
    seen = []
    monkeypatch.setattr(wide_live, "live", lambda command, **options: seen.append((command, options)))
    wide_live.main(["--seconds", "3600", "--", "tool", "--k", "100"])
    assert seen == [(["tool", "--k", "100"], {"seconds": 3600, "disk": 140, "mem": 45000, "skip": []})]
    with pytest.raises(SystemExit):
        wide_live.main(["--seconds", "3600", "--"])
