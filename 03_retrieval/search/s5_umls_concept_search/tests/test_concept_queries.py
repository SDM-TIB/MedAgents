"""Question isolation, index identity, candidate integrity and the order of GPU and host steps."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import pytest

from step2.s5_umls_concept_search import link_questions as q
from step2.s5_umls_concept_search.link_resolve import assemble, neighbors
from step2.shared.records import write

REQUESTS = [{"id": "1", "text": "ABC β Πα"}, {"id": "2", "text": "A"}]
SPANS = [[[0, 3, {"d": 0.7}], [4, 5, {"d": 0.85}], [6, 8, {"d": 0.9}]], []]


def test_projection_and_deduplication():
    assert q.requests({"hidden-1": "ABC β Πα", "hidden-2": "A"}) == REQUESTS
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table term(surface text, cui text)")
        db.execute("insert into term values ('β',null)")
        assert q.partition(db, REQUESTS, SPANS, {"d"}) == ["abc", "πα"]
    decisions = {"abc": {"cui": "C1"}, "β": {"cui": None}, "πα": {"cui": "C1"}}
    one, two = assemble(REQUESTS, SPANS, decisions, "digest")
    assert one["cuis"] == ["C1"]
    assert one["mentions"][1]["text"] == "β" and one["mentions"][1]["cui"] is None
    assert two["cuis"] == [] and two["mentions"] == []


@pytest.mark.parametrize(
    "row",
    [
        [[-1, 3, {"d": 0.4}]],
        [[1, 99, {"d": 0.5}]],
        [[1, 1, {"d": 0.4}]],
        [[2, 4, {"d": 0.4}], [2, 4, {"d": 0.5}]],
        [[0, 1, {"other": 1.0}]],
        [[0, 1, {"d": float("nan")}]],
        [[0, 1, {}]],
        [[3, 4, {"d": 1.0}]],
    ],
)
def test_bad_intervals(row):
    with pytest.raises(ValueError):
        q.partition(None, REQUESTS, [row, []], {"d"})


def test_catalogue_and_edition():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table page(page_id,doc_id,family_id,page_num,image_sha256)")
        db.execute("insert into page values ('p','d','f',1,'x')")
        pages = {"p": {"doc_id": "d", "family_id": "f", "page_num": 1, "image_sha256": "x"}}
        q.check_pages(db, pages)
        pages["p"]["family_id"] = "elsewhere"
        with pytest.raises(ValueError):
            q.check_pages(db, pages)


def test_lexicographic_ties():
    row = {"ids": list(range(32)), "scores": [0.9] * 32, "truncated": False}
    assert neighbors(row, 32)[31] == (31, 0.9)
    for replacement in [
        {"ids": [0] * 32},
        {"ids": [1, 0, *range(2, 32)]},
        {"ids": [*range(31), 32]},
        {"scores": [0.9] * 31},
        {"scores": [0.9] * 31 + [1.0]},
        {"scores": [float("nan")] * 32},
        {"truncated": 1},
    ]:
        with pytest.raises(ValueError):
            neighbors({**row, **replacement}, 32)


def test_gpu_boundary(tmp_path, monkeypatch):
    """Inputs are checked first; the GPU phases run only with --live, then linking runs on the host."""
    state = []
    worker = tmp_path / "Daten"
    worker.mkdir()
    write(worker / "worker.json", {"fields": [["d"]]})
    monkeypatch.setattr(q, "EDITION", tmp_path)
    monkeypatch.setattr(q, "inputs", lambda *_: {})
    monkeypatch.setattr(q, "checked_dir", lambda *a: tmp_path)
    monkeypatch.setattr(q, "_load", lambda *_: (None, None, {"private-id": "ABC"}, None, None))
    monkeypatch.setattr(q, "manifest", lambda *_: {"index.sqlite": "db"})
    monkeypatch.setattr(q, "assets", lambda *_: ({}, {}, {}))
    monkeypatch.setattr(q, "verify", lambda *_: None)
    monkeypatch.setattr(q, "database", lambda: closing(sqlite3.connect(":memory:")))
    monkeypatch.setattr(q, "partition", lambda *_: ["abc"])

    @contextmanager
    def run(*a, **k):
        yield tmp_path

    class Local:
        def __init__(self, folder, python, models):
            state.append("open")

        def stage(self, phase, inputs):
            state.append((phase, set(inputs)))
            if phase == "detect":
                assert q.read(inputs["requests.json"]) == [{"id": "1", "text": "ABC"}]
            return []

        def close(self):
            state.append("close")

    monkeypatch.setattr(q.record, "run", run)
    monkeypatch.setattr(q, "Local", Local)
    monkeypatch.setattr(
        q.subprocess, "run", lambda cmd, **k: state.append("check" if "-c" in cmd else "link")
    )
    q.link(tmp_path, Path("python"), Path("python"), False)
    assert state == ["check"]
    q.link(tmp_path, Path("python"), Path("python"), True)
    assert state == [
        "check",
        "check",
        "open",
        ("detect", {"requests.json", "job.json"}),
        ("search", {"unknown.json", "kb.f16.npy"}),
        "close",
        "link",
    ]


@pytest.mark.parametrize("names", [[], ["abc"]])
def test_numerical_replay_restores_original_functions(tmp_path, names):
    from types import SimpleNamespace

    from step2.s5_umls_concept_search.link_replay import stages

    def prohibit(*args, **kwargs):
        raise AssertionError("Unexpected inference")

    enc = SimpleNamespace(
        pack=lambda t, values: ([1], [False]),
        load_model=prohibit,
        embed=prohibit,
        search=prohibit,
    )

    def link(edition, items, *, device, candidates):
        assert api.detect() == [{(0, 3): {"d": 0.7}}]
        if names:
            enc.pack(None, names)
            assert enc.load_model() is None and enc.embed() is None
            ids, scores = enc.search(None, None)
            assert ids.tolist() == [[42]] and scores.tolist() == [[0.75]]
        return items

    api = SimpleNamespace(read=q.read, detect=prohibit, link_texts=link)
    write(tmp_path / "requests.json", REQUESTS[:1])
    write(tmp_path / "detect.json", {"rows": [[SPANS[0][0]]]})
    write(tmp_path / "unknown.json", names)
    write(tmp_path / "search.json", {"rows": [{"ids": [42], "scores": [0.75], "truncated": False}]})
    assert stages(api, enc, None, tmp_path) == REQUESTS[:1]
    assert api.detect is prohibit and enc.load_model is prohibit
