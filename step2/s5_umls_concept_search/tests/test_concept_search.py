"""Independent small examples for the supplementary development-only channel."""

import math
import sqlite3
from contextlib import closing

import pytest

from step2.s4_combined_search.fusion import Hit
from step2.s5_umls_concept_search import concept_search as c
from step2.shared.corpus import Gold

MATCHES = {"A": {"img1": "a", "img2": "b"}, "B": {"img2": "a2"}, "C": {"img0": "c0"}}


def test_deduplicate_by_image_before_weighting():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
        create table page(image_sha256 text);
        insert into page values ('img1'),('img2'),('img1'),('img0');
        create table posting(cui, image_sha256);
        insert into posting values ('A','img1'),('A','img2'),('B','img2'),('C','img0');
        create table links(cui,image_sha256,page_id);
        insert into links values ('A','img1','z'), ('A','img1','a'), ('A','img1','a'),
              ('A','img2','b'), ('B','img2','a2'), ('C','img0','c0'), (null,'img2','b');
        """)
        assert c.postings(db) == (3, MATCHES)
        db.execute("delete from posting where cui = 'C'")
        with pytest.raises(ValueError):
            c.postings(db)


def test_one_vote_and_representative():
    hits = c.rank(["B", "A", None, "A", "B", "absent"], 3, MATCHES)
    expected = math.log(4 / 2.5)
    assert hits == [Hit("a2", "img2", expected + math.log(4 / 1.5)), Hit("a", "img1", expected)]
    assert [r.image_sha256 for r in c.rank(["C", "B"], 3, MATCHES)] == ["img0", "img2"]
    assert c.rank([None, "absent"], 3, MATCHES) == []


def test_reciprocal_rank_fusion_and_denominators():
    gold = {
        "q1": Gold("x", frozenset(["img1"]), frozenset(["img1"]), frozenset(), False),
        "q2": Gold("y", frozenset(["img2"]), frozenset(), frozenset(["img2"]), False),
        "q3": Gold("z", frozenset(), frozenset(), frozenset(), None),
    }
    linked = {q: {"cuis": cuis, "mentions": []} for q, cuis in zip(gold, [["A"], [], ["C"]], strict=True)}
    baseline = [
        ("q1", [Hit("b", "img2", 1.0), Hit("a", "img1", 0.9)]),
        ("q2", [Hit("a", "img1", 1.0)]),
        ("q3", []),
    ]
    records = list(c.evaluate(baseline, linked, gold, 3, MATCHES))
    assert len(records) == 9
    assert records[2]["hits"][0]["score"] == 1 / 61 + 1 / 62
    assert records[2]["hits"][0]["image_sha256"] == "img1"
    assert records[4]["hits"] == []
    assert records[4]["metrics"]["all"]["ranks"] == [None]
    assert records[5]["metrics"] == records[3]["metrics"]
    assert all(not row["metrics"] for row in records[6:])
    scores = {
        name: {r["question_id"]: r["metrics"] for r in records if r["method"] == name} for name in c.ARMS
    }
    summary = list(c.table_rows(scores, gold, "primary"))
    assert [r["n"] for r in summary if r["stratum"] == "all"] == [2, 2, 2]
    assert [r["recall_10"] for r in summary if r["stratum"] == "all"] == [0.5, 0.5, 0.5]
    assert all("adjusted_low" not in row for row in summary)
    stats = c.coverage(linked, scores, gold, MATCHES)
    assert stats["all"]["with_posting"] == 2
    assert stats["answerable"]["with_posting"] == 1
    assert stats["gap"]["questions"] == 1


def test_invalid_linker_path_never_opens_data():
    from pathlib import Path

    with pytest.raises(ValueError, match="original development"):
        c.checked_links(Path("runs/unexpected"), None, None, None)
