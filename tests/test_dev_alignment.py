"""Fictional page lists. Include gap rows for ordering but exclude them from recall."""

import pytest

from infra.dev_alignment import compare, observed


def hits(keys):
    return [{"image_sha256": key, "page_id": "p" + key, "rank": i} for i, key in enumerate(keys, 1)]


def test_reorders_and_membership_changes_need_not_affect_recall():
    gold = {"p": {"A", "B"}, "q": {"C"}, "gap": set()}
    before = {"p": hits("ABD"), "q": hits("BDA"), "gap": hits("ABC")}
    after = {"p": hits("BAD"), "q": hits("ADE"), "gap": hits("ABC")}
    report = compare(gold, before, after, 3)
    assert report["orders"] == {"identical": 1, "reordered": 1, "changed": 1}
    assert report["answerable"] == 2 and report["n"] == 3
    assert report["stored_mean_recall"] == report["live_mean_recall"] == 0.5
    assert not report["recall_decreased"] and not report["recall_increased"]


def test_equal_means_do_not_imply_equal_recall_per_question():
    gold = {"q": {"A", "B"}, "r": {"C", "D"}}
    left = {"q": hits("AB"), "r": hits("AD")}
    right = {"q": hits("AC"), "r": hits("CD")}
    report = compare(gold, left, right, 2)
    assert report["stored_mean_recall"] == report["live_mean_recall"] == 0.75
    assert report["recall_increased"] == report["recall_decreased"] == 1


def test_all_four_occurrences_must_match():
    row = {"query_sha256": "q", "k": 10, "results": hits("0123456789")}
    query = {"q": "id"}
    assert observed([row] * 4 + [{"query_sha256": "probe"}], query) == {"id": row["results"]}
    with pytest.raises(ValueError, match="Missing fixed"):
        observed([row] * 3, query)
    with pytest.raises(ValueError, match="Unequal"):
        observed([row] * 3 + [{**row, "results": hits("1123456789")}], query)
    with pytest.raises(ValueError, match="repeated hit"):
        compare({"id": {"2"}}, {"id": hits("1123456789")}, {"id": row["results"]}, 10)
