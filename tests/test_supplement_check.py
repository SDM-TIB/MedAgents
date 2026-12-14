"""Independent supplemental replay on invented concepts, pages and cell values."""

import math
import sqlite3

import pytest

from infra import supplement_check as check


def test_repeated_placements_and_mentions_are_not_extra_votes(monkeypatch):
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
        create table page (page_id text, image_sha256 text);
        create table page_concepts (page_id text, cui text);
        insert into page values ('p3','a'), ('p1','a'), ('p2','b'), ('p4','c');
        insert into page_concepts values ('p3','x'),('p1','x'),('p1','y'),('p2','x');
        """)
        monkeypatch.setattr(check.concept_queries, "database", lambda: db)
        found = dict(
            check.independent_concepts(
                {
                    "matched": {"mentions": [{"cui": c} for c in ("x", "x", "y", None)]},
                    "empty": {"mentions": [{"cui": "z"}]},
                }
            )
        )
        assert found["empty"] == []
        assert [x[1:] for x in found["matched"]] == [("a", "p1"), ("b", "p2")]
        assert found["matched"][0][0] == pytest.approx(-math.log(4 / 2.5) - math.log(4 / 1.5))
        assert found["matched"][1][0] == pytest.approx(-math.log(4 / 2.5))
    db.close()


def test_table_guard_rejects_repeated_strata_or_changed_values(tmp_path, monkeypatch):
    values = {"new": {}, "frozen": {}}
    monkeypatch.setattr(check.stats, "summarize", lambda *a: {"n": 1})
    monkeypatch.setattr(check.stats, "compare", lambda *a: {"delta": 0.5, "adjusted_low": 0.1})
    table = tmp_path / "fiction.tsv"
    head = "reference\tmethod\tstratum\tn\tdelta\n"
    row = "base\tnew\tall\t1\t0.5\n"
    table.write_text(head + row)
    assert check.check_table(table, values, {}, "base") == (2, 1)
    table.write_text(head + row + row)
    with pytest.raises(ValueError, match="Duplicate stratum"):
        check.check_table(table, values, {}, "base")
    table.write_text(head + row.replace("0.5", "0.4"))
    with pytest.raises(ValueError, match="Different delta"):
        check.check_table(table, values, {}, "base")
