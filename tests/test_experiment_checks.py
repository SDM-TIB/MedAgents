"""Local verification of the independent reference and native probe safeguards."""

from dataclasses import asdict

import pytest

from infra import lexical_check as check
from infra import route_probe as probe
from retrieval.channels.bm25 import BM25
from retrieval.channels.fusion import collapse
from retrieval.corpus import Gold
from retrieval.metrics import LEXICAL, measure


@pytest.mark.parametrize("query", ["term term other", "other", "none", "", "2,3% >= 4", "A &amp; B"])
def test_reference_matches_inverted_index(query):
    documents = {
        "one": "term other other",
        "two": "term other other",
        "three": "term 2.3% ≥ 4",
        "four": "term 2.3% ≥ 4",
        "empty": "",
        "text": "<strong>A</strong> &amp; B",
    }
    items = {
        key: {"image_sha256": image, "page_id": page}
        for key, image, page in zip(documents, "aacdfe", "214356", strict=True)
    }
    actual = dict(check.rank(documents, {"q": query}, items))["q"]
    expected = collapse(BM25(documents).score(query), items)
    assert actual == [asdict(hit) for hit in expected]
    targets = Gold("f", frozenset("aceg"), frozenset("ac"), frozenset("eg"), True)
    assert check.metrics(actual, targets) == measure(expected, targets)


def test_reference_empty_units_and_gap():
    assert list(check.rank({}, {"q": "word"}, {})) == [("q", [])]
    assert check.metrics([], Gold(None, set(), set(), set(), None)) == {}


def test_reference_macro_averages_and_keeps_misses():
    assert check.summary(
        [
            {"metrics": {}},
            {"metrics": {"all": {"r10": 1, "gold": 3}}},
            {"metrics": {"all": {"r10": 1, "gold": 1}}},
            {"metrics": {"all": {"r10": 0, "gold": 1}}},
        ]
    ) == {"queries": 4, "eligible": 3, "recall_10": 4 / 9, "recall_10_exact": "4/9", "complete_10": 1}


def test_compare_every_record_once_in_any_order():
    batch = [{"method": m, "question_id": q, "n_ranked": 10} for m in LEXICAL for q in ["a", "b"]]
    assert check.compare_records(batch, [*reversed(batch), {"method": "late_page"}]) == len(batch)
    for changed in [batch[:1], batch[:-1], [*batch, batch[0]], [*batch[1:], dict(batch[0], n_ranked=9)]]:
        with pytest.raises(ValueError):
            check.compare_records(batch, changed)
        if changed != [*batch[1:], dict(batch[0], n_ranked=9)]:
            with pytest.raises(ValueError):
                check.compare_records(changed, batch)


def test_probe_retains_format_error():
    base = {
        "stage": "s3",
        "model": "astra",
        "images_delivered": 1,
        "searches_used": 2,
        "elapsed_seconds": 3,
    }
    records = [
        dict(base, status="answered", question_id="a"),
        dict(base, status="error", question_id="b", error_type="format"),
    ]
    report = probe.summarize(records, "astra", ["b", "a"])
    assert report["errors"] == {"format": 1}
    assert report["with_image"] == 2
    with pytest.raises(ValueError):
        probe.summarize(records, "astra", ["a", "a"])
    with pytest.raises(ValueError):
        probe.summarize(records, "qwen4", ["a", "b"])


@pytest.mark.parametrize(
    "models,slots",
    [
        (["astra"], 0),
        (["astra"], 13),
        (["astra", "qwen4"], 7),
        (["astra", "astra"], 1),
        ([], 1),
        (["unknown"], 1),
    ],
)
def test_probe_limits_before_registry(monkeypatch, models, slots):
    monkeypatch.setattr(probe.generation, "registry", lambda: pytest.fail("unexpected provider call"))
    with pytest.raises(ValueError):
        probe.probe(models, slots)


@pytest.mark.parametrize(
    "argv", [["--slots", "1", "astra"], ["--help"], ["--live", "--slots", "1", "lfm3"]]
)
def test_probe_requires_live_and_supported_route(monkeypatch, argv):
    monkeypatch.setattr(probe, "probe", lambda *args: pytest.fail("unexpected probe"))
    with pytest.raises(SystemExit):
        probe.main(argv)
