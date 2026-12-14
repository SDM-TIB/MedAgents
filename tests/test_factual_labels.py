"""Verify the paired synthetic pilot without any model or account access."""

from collections import defaultdict

import pytest

from infra import factual_labels as pilot

V1_ONLY = pytest.mark.skip(reason="v1-only pilot; no_factual_error removed in P5 v2 (protocols/P5-v2.md)")


def test_disjoint_timetable_entries_are_balanced():
    cases = pilot.exercises()
    assert len(cases) == 64 and cases == pilot.exercises()
    by_id = defaultdict(list)
    for c in cases:
        assert all(atom["text"] in c["question"]["reference"] for atom in c["atoms"]) == c["expected"]
        by_id[c["id"]].append({k: v for k, v in c.items() if k != "variant"})
    assert len(by_id) == 32 and all(len(pair) == 2 and pair[0] == pair[1] for pair in by_id.values())


@V1_ONLY
def test_criteria_and_factual_consistency_are_separate():
    def judge(kind, instruction, data, schema):
        assert kind == "content"
        assert set(data) == {
            "question",
            "reference",
            "criteria",
            "response",
            "submitted_statements",
            "atoms",
        }
        facts = [t in data["reference"] for t in data["atoms"].values()]
        response = {
            "criteria": {"K1": {"verdict": "met" if facts[0] else "wrong", "reason": "Fiction"}},
            "faithful_atoms": True,
            "reason": "Fiction",
        }
        assert set(schema["required"]) == set(schema["properties"])
        if "no_factual_error" in schema["required"]:
            assert pilot.ORIGINAL in instruction
            return {**response, "no_factual_error": not all(facts)}
        assert "factual_consistency" in schema["required"] and pilot.ALTERNATIVE in instruction
        return {**response, "factual_consistency": "consistent" if all(facts) else "conflict"}

    rows = [pilot.evaluate(case, judge) for case in pilot.exercises()]
    s = pilot.summarize(rows)
    assert s["by_variant"]["registered"]["flag_agrees"] == 0
    assert s["by_variant"]["categorical"]["pass_agrees"] == 32
    assert s["agreement_transitions"] == {"gained": 24, "unchanged": 8}
    with pytest.raises(ValueError, match="Unpaired"):
        pilot.summarize(rows[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        pilot.summarize([*rows, rows[0]])


def test_pilot_needs_explicit_mode():
    with pytest.raises(ValueError, match="Select"):
        pilot.measure()


@pytest.mark.parametrize(
    "event", [{"label": "unresolved", "flag": False, "pass": False}, {"error": "invalid_judgment"}]
)
def test_unresolved_or_unavailable_cannot_be_a_success_or_a_transition(event):
    case = {"id": "pair", "expected": False, "flag": False, "pass": False, "error": None}
    result = pilot.summarize(
        [{**case, "variant": "registered"}, {**case, "variant": "categorical", **event}]
    )
    counts = result["by_variant"]["categorical"]
    assert counts["n"] == 1 and not counts["negative_correct"] and not counts["flag_agrees"]
    assert result["agreement_transitions"] == {"unassessed": 1}
