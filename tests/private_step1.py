"""Private custodian check. Explicitly invoked only by make check-step1."""

import csv
import json
from collections import Counter

from benchmark.construct import split
from benchmark.resolve_brink import EXPECTED, TSV_PATH, sha256_file
from infra.step1_notes import ROOT


def test_locked_totals_and_origin_counts():
    # Keep one representative per pair only after validating both audiences
    # and ruling out overlapping source families and evidence images.
    records = []
    for side in split.SPLITS:
        path = ROOT / f"benchmark/{side}.jsonl"
        with path.open(encoding="utf-8") as file:
            rows = list(map(json.loads, file))
        assert all(r["split"] == side and r["language"] == "en" for r in rows)
        records.extend(rows)
    groups = split.validate(records)
    expected = {"dev": (26, 7, 8, 10), "test": (31, 8, 8, 10)}
    for side, group in groups.items():
        stats = split.totals(group)
        assert stats["families"] == 9
        assert stats["pairs_by_origin"] == dict(
            zip(("brink", "kg_multihop", "kg_figure", "gap"), expected[side], strict=True)
        )
    stats = split.totals(records)
    assert (stats["pairs"], stats["primary_pairs"], stats["distinct_evidence_images"]) == (108, 88, 90)
    brink = [r for r in records if r["origin"] == "brink" and r["audience"] == "expert"]
    assert sum(r["derived"] == "retasked_from_direction" for r in brink) == 19
    assert len({s for r in brink for s in r["statement_ids"]}) == 54

    with (ROOT / "benchmark/verification.tsv").open(encoding="utf-8") as file:
        ledger = list(csv.DictReader(file, delimiter="\t"))
    assert len(ledger) == len({row["seed_id"] for row in ledger}) == 157
    assert Counter(row["origin"] for row in ledger) == {
        "brink": 68,
        "kg_multihop": 29,
        "kg_figure": 35,
        "gap": 25,
    }
    assert {row["seed_id"]: row["split"] for row in ledger if row["split"]} == {
        row["seed_id"]: row["split"] for row in records
    }
    assert sha256_file(TSV_PATH) == EXPECTED["input_tsv_sha256"]
