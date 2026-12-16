"""Small exact examples for the retrieval and selection rules."""

from fractions import Fraction
from math import log
from types import SimpleNamespace

import numpy as np
import pytest

from step2.s1_search_models.bm25 import BM25, tokens
from step2.s4_combined_search.fusion import Hit, collapse, rrf
from step2.s4_combined_search.metrics import SINGLES, evaluate_rankings, measure, paired
from step2.s4_combined_search.search_jobs import LiveGPU, split_hits
from step2.shared.corpus import Gold, chunks


def test_bm25_and_tokenization():
    index = BM25({"a": "alpha alpha", "b": "beta beta"})
    assert index.score("alpha alpha") == pytest.approx({"a": log(2) * 2 * 2.2 / 3.2})
    assert index.score("missing") == {}
    assert tokens("![Label](secret.png) <td>STRAẞE 12,5 ≥ 4%</td>") == [
        "label",
        "strasse",
        "12.5",
        "≥",
        "4",
        "%",
    ]
    assert tokens("α-β 2.5 &lt;= 50") == ["α", "β", "2.5", "≤", "50"]


def test_table_is_atomic_and_chunks_stay_in_order():
    table = "<table><tr><td>" + "x" * 1500 + "</td></tr></table>"
    assert chunks("Before\n\n" + table + "\n\n## Heading\nParagraph") == [
        "Before",
        table,
        "## Heading\nParagraph",
    ]
    assert chunks("a" * 1201) == ["a" * 1200, "a"]
    assert chunks("  ") == []
    nested = "<table><td>" + table + "</td></table>"
    assert chunks("before" + nested + "after") == ["before", nested, "after"]


def test_max_pooling_and_rrf():
    items = {
        "a": {"page_id": "p4", "image_sha256": "a"},
        "b": {"page_id": "p1", "image_sha256": "a"},
        "c": {"page_id": "p3", "image_sha256": "c"},
    }
    left = collapse({"a": 2, "c": 1, "b": 2}, items)
    assert left == [Hit("p1", "a", 2), Hit("p3", "c", 1)]
    right = collapse({"a": 0.5, "c": 2}, items)
    result = rrf([left, right])
    assert [r.image_sha256 for r in result] == ["a", "c"]
    assert result[0].page_id == "p1"
    assert result[0].score == pytest.approx(1 / 61 + 1 / 62)
    with pytest.raises(ValueError, match="Duplicate"):
        rrf([left + left])


def test_relevant_pages_are_not_replaced_by_hit_rate():
    gold = Gold("f", frozenset({"a", "b"}), frozenset({"a"}), frozenset({"b"}), True)
    observations = measure([Hit("p1", "a", 1)], gold)
    assert observations["all"]["r10"] == 1 and observations["all"]["gold"] == 2
    assert observations["figure"]["first"] is None
    assert observations["text"]["first"] == 1


def test_positive_fusion_needs_supported_family_comparison():
    # The relevant image is rank eleven in each channel. Only the supporting
    # image is shared between the two distractor lists, so RRF places it first.
    gold = {}
    rankings = {name: {} for name in SINGLES}
    for i in range(2):
        q = str(i)
        gold[q] = Gold(q, frozenset({"target"}), frozenset({"target"}), frozenset(), False)
        for name in SINGLES:
            prefix = "A" if name.startswith("bm25") else "B"
            rankings[name][q] = [Hit(str(x), prefix + str(x), 15 - x) for x in range(10)] + [
                Hit("p", "target", 0)
            ]
    decision, reports, paired_results = evaluate_rankings(rankings, gold, lambda _: None)
    assert decision["selected"].startswith("rrf+")
    assert len(paired_results) == 15
    assert all(r["n"] == 0 and r["delta_10"] is None for r in paired_results if r["stratum"] == "figure")
    assert len(decision["fusions"]) == 1
    assert decision["roles"]["figure"] is None
    assert next(r for r in reports if r["method"] == decision["single"])["mrr"] == Fraction(1, 11)
    assert next(r for r in reports if r["method"] == decision["selected"])["adjusted_low"] == 1
    one_family = {qid: gold["0"] for qid in gold}
    limited, _, _ = evaluate_rankings(rankings, one_family, lambda _: None)
    assert limited["selected"] == limited["single"]


def test_family_draws_keep_unequal_question_counts_paired():
    groups = {"a": "x", "b": "x", "c": "y"}
    gold = {q: Gold(f, frozenset({"g"}), frozenset({"g"}), frozenset(), False) for q, f in groups.items()}
    yes = {q: measure([Hit("p", "g", 1)], g) for q, g in gold.items()}
    no = {q: measure([], g) for q, g in gold.items()}
    yes["c"], no["c"] = no["c"], yes["c"]
    result = paired(yes, no, "all", gold)
    assert result["delta_10"] == Fraction(1, 3)
    assert result["ci_low"] == -1 and result["ci_high"] == 1


@pytest.mark.parametrize(
    "hits",
    [
        [],
        [{"rank": 1, "id": "a", "score": 1}, {"rank": 2, "id": "a", "score": 0}],
        [{"rank": 1, "id": "x", "score": 1}, {"rank": 2, "id": "b", "score": 0}],
        [{"rank": 2, "id": "a", "score": 1}, {"rank": 1, "id": "b", "score": 0}],
        [{"rank": 1, "id": "a", "score": float("inf")}, {"rank": 2, "id": "b", "score": 0}],
        [{"rank": 1, "id": "a", "score": 1}, {"rank": 2, "id": "b", "score": 2}],
    ],
)
def test_bad_ranking_rejected(hits):
    with pytest.raises(ValueError):
        split_hits(hits, {"a", "b"}, "dense", "text", {"a": {"unit": "page"}, "b": {"unit": "page"}})


def test_one_query_encoder_per_model_across_modalities():
    gpu = LiveGPU(None, {}, [], {})
    gpu.channels = ("late_page", "late_image", "dense_page")
    counts = {}

    class Fake:
        def __init__(self, group, item):
            self.group, self.ids = group, [item]

        def encode_query(self, query):
            counts[self.group] = counts.get(self.group, 0) + 1
            return np.array([1.0], dtype=np.float32)

        def search_by_vector(self, vector, *, top_k, use_cuda):
            assert use_cuda and top_k == 0
            assert vector.dtype == (np.float16 if self.group == "late" else np.float32)
            return [SimpleNamespace(to_dict=lambda: {"rank": 1, "id": self.ids[0], "score": 1.0})]

        def close(self):
            pass

    gpu.items = {u: {"page_id": "p", "image_sha256": "h", "unit": u} for u in ("page", "image")}
    gpu.indices = {
        "late-text": Fake("late", "page"),
        "late-image": Fake("late", "image"),
        "dense-text": Fake("dense", "page"),
    }
    for query in ("one", "two"):
        assert set(gpu.rankings(query)) == set(gpu.channels)
    assert counts == {"late": 2, "dense": 2}
    gpu.close()
