"""Fictional P5 control design and verdict processing. No service access."""

import json
from collections import Counter

import pytest

from eval import content
from eval.judge import JudgeFailure
from infra import factual_probe as probe

V1_ONLY = pytest.mark.skip(reason="v1-only pilot; no_factual_error removed in P5 v2 (protocols/P5-v2.md)")


def test_balanced_reproducible_controls():
    items = probe.fixtures()
    assert items == probe.fixtures()
    assert len({c["id"] for c in items}) == len(items) == 48
    assert Counter((i["form"], i["expected_clear"]) for i in items) == {
        (form, correct): 8 for form in ("short", "joined", "split") for correct in (True, False)
    }
    for case in items:
        facts = [a["text"] for a in case["atoms"]]
        ref = case["question"]["reference"]
        assert all(f in ref for f in facts) == case["expected_clear"]
        assert (facts[0] in ref) == case["expected_color"]
        assert len(case["response"]["claims"]) == (2 if case["form"] == "split" else 1)
        assert " ".join(facts) == " ".join(c["text"] for c in case["response"]["claims"])


@V1_ONLY
def test_locked_content_schema_and_no_answer_key():
    def judge(kind, instruction, data, schema):
        assert kind == "content" and instruction.startswith(content.CONTENT)
        assert set(data) == {
            "question",
            "reference",
            "criteria",
            "response",
            "submitted_statements",
            "atoms",
        }
        assert "expected_" not in json.dumps(data)
        assert set(schema["properties"]["criteria"]["properties"]) == {"K1"}
        matches = [a in data["reference"] for a in data["atoms"].values()]
        return {
            "criteria": {"K1": {"verdict": "met" if matches[0] else "wrong", "reason": "Color."}},
            "no_factual_error": all(matches),
            "faithful_atoms": True,
            "reason": "Control.",
        }

    totals = probe.counts([probe.evaluate(c, judge) for c in probe.fixtures()])
    assert totals["all"] == {
        "n": 48,
        "assessed": 48,
        "flag_agrees": 48,
        "pass_agrees": 48,
        "accepted": 24,
        "criterion_agrees": 48,
        "decomposition_agrees": 48,
    }
    assert totals["joined_conflict"]["accepted"] == 0


@V1_ONLY
def test_detect_inverted_flag_and_keep_missing_in_total():
    def judge(*args):
        return {
            "criteria": {"K1": {"verdict": "met", "reason": "Test."}},
            "no_factual_error": False,
            "faithful_atoms": True,
            "reason": "Test.",
        }

    def unavailable(*args):
        raise JudgeFailure("invalid_judgment")

    item = next(i for i in probe.fixtures() if i["expected_clear"])
    total = probe.counts([probe.evaluate(item, j) for j in (judge, unavailable)])["all"]
    assert total["n"] == 2 and total["assessed"] == total["unavailable"] == 1
    assert total["criterion_agrees"] == 1 and total["pass_agrees"] == total["flag_agrees"] == 0


def test_no_implicit_live_run():
    with pytest.raises(ValueError, match="explicitly live"):
        probe.measure()
