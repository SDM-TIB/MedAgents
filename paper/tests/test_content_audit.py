"""Verify flag polarity, attribution, gap separation and one-to-one task mapping."""

import json

import pytest

from paper import content_audit as audit


def cases():
    scores = []
    raw = []
    for i, (met, clear) in enumerate(((True, False), (False, True), (True, True))):
        item = {"verdict": "met" if met else "wrong", "reason": "Fiction"}
        reply = {
            "criteria": {"K1": item},
            "reason": "Fiction",
            "no_factual_error": clear,
            "faithful_atoms": True,
        }
        task = {"kind": "content", "error": None, "local_task": 0}
        raw.append({**task, "task": i, "question_index": i, "candidate": json.dumps(reply)})
        scores.append(
            {
                "status": "answered",
                "answerable": True,
                "strict": met and clear,
                "judge_tasks": [i],
                "judge_assignments": [task],
                "decision": True,
                "evidence_pass": True,
                "content_result": {**reply, "criteria": [{"id": "K1", **item}], "pass": met and clear},
            }
        )
    scores.append(
        {
            "status": "insufficient",
            "answerable": False,
            "strict": True,
            "judge_tasks": [],
            "judge_assignments": [],
            "content_result": None,
        }
    )
    return scores, raw


def test_counts_keep_failures_and_gaps_separate():
    scores, raw = cases()
    result = audit.inspect(scores, raw)
    assert result == {
        "questions": 4,
        "answerable": 3,
        "gaps": 1,
        "gap_strict": 1,
        "answerable_strict": 1,
        "content_tasks": 3,
        "assessed": 3,
        "all_criteria_met": 2,
        "flag_clear": 2,
        "all_met_flag_false": 1,
        "wrong_criterion_flag_true": 1,
        "flag_only_barrier": 1,
    }
    scores[0]["evidence_pass"] = False
    assert audit.inspect(scores, raw)["flag_only_barrier"] == 0


def test_missing_assessment_is_counted():
    scores, raw = cases()
    scores[0].update(content_result=None, judge_errors={"content": "error"})
    scores[0]["judge_assignments"][0]["error"] = "error"
    raw[0].update(error="error", candidate=None)
    result = audit.inspect(scores, raw)
    assert (result["assessed"], result["answerable"], result["questions"]) == (2, 3, 4)


@pytest.mark.parametrize(
    "change",
    [
        lambda s, r: s[0]["content_result"].update(no_factual_error=True),
        lambda s, r: s[1]["content_result"]["criteria"][0].update(verdict="met"),
        lambda s, r: r[0].update(error="failed"),
        lambda s, r: r.pop(),
        lambda s, r: r.append(r[1]),
        lambda s, r: r[0].update(question_index=3),
        lambda s, r: s[2].update(judge_tasks=[0]),
        lambda s, r: s[0].update(strict=True),
    ],
)
def test_mutations_fail(change):
    scores, raw = cases()
    change(scores, raw)
    with pytest.raises(ValueError):
        audit.inspect(scores, raw)
