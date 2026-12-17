"""Cross-check the public inputs and the test roster across study stages."""
import csv
import hashlib
import json
from collections import Counter

from reproduce import AUDIT, TEST, source


def test_audit_inputs():
    manifest = json.loads((AUDIT / "inputs.json").read_text())
    assert len(manifest) == 10
    for name, digest in manifest.items():
        assert hashlib.sha256(source(name).read_bytes()).hexdigest() == digest, name


def test_rankings_cover_exactly_the_eligible_questions():
    audit = json.loads(source("step5/s1_inputs/audit.json").read_text())
    roster = [json.loads(line) for line in source("step1/s6_question_set/test.jsonl").read_text().splitlines()]
    assert len(roster) == audit["source_count"] == 114
    eligible = {q["question_id"]: q for q in roster if q["question_id"] not in audit["excluded"]}
    assert len(eligible) == audit["eligible_count"] == 112
    assert sum(q["answerable"] for q in eligible.values()) == 92
    with (TEST / "outputs/per_question.csv").open(newline="") as stream:
        counts = Counter()
        for row in csv.DictReader(stream):
            q = eligible[row["question_id"]]
            assert all(row[k] == q[k] for k in ("seed_id", "family_id", "audience"))
            counts[row["question_id"], row["method"]] += 1
    methods = {method for _, method in counts}
    assert len(methods) == 12
    assert counts == Counter((qid, method) for qid in eligible for method in methods)
