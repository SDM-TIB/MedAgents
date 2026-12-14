"""Synthetic checks of the independent P3 and P5 statistics control.

Every run, question identifier, family and outcome in this file is fictional. The rows follow P5-v2
(protocols/P5-v2.md: primary endpoint ``correct``) unless a test builds the retained P5-v1 schema
(``strict`` and ``evidence_pass``), which the P3 selection record and the phase receipts still use. No real run, question,
answer or judgment is read. The statistics are tested against hand calculations, direct simulation and
exhaustive enumeration. The run fixtures then write the summaries that the control computes, so that
those tests cover the file handling, the comparison and the detection of changes. The existing evaluator
is not imported here. ``test_p5_statistics_crosscheck.py`` compares both implementations separately.
"""

import csv
import importlib.util
import io
import itertools
import json
import shutil
import subprocess
import sys
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "infra" / "p5_statistics_check.py"
_spec = importlib.util.spec_from_file_location("p5_statistics_check", SCRIPT)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

CANARY = "FICTIONAL FREE TEXT THAT MUST NEVER BE SHOWN"
ROUTE, FALLBACK = "judge-first", "judge-second"
JUDGE = {"seed": 20261213, "bootstrap_replicates": 10000, "minimum_families": 20}
JUDGE["noninferiority_margin"] = 0.05
ANSWERS = {  # content_pass and evidence_pass of an answer. evidence and fidelity exist under P5-v1 only.
    "success": (True, True),
    "content": (False, True),
    "evidence": (True, False),
    "fidelity": (True, True),
    "unjudged": (None, True),
}
V1_ONLY = ("evidence", "fidelity")


def item(qid, family, audience="expert", answerable=True, outcome="success", schema="v2", **changes):
    """One fictional score row with the judgment bodies that the control must never show."""
    if schema == "v2":
        return v2_item(qid, family, audience, answerable, outcome, **changes)
    return v1_item(qid, family, audience, answerable, outcome, **changes)


def v2_item(qid, family, audience, answerable, outcome, **changes):
    """P5-v2: correct is a correct decision with every criterion met, or a genuine abstention on a gap."""
    assert outcome not in V1_ONLY, "no evidence or fidelity outcome under P5-v2"
    row = {
        "question_id": qid,
        "family_id": family,
        "audience": audience,
        "answerable": answerable,
        "model": None if outcome in ("missing", "duplicate") else "qwen4",
        "status": outcome,
        "decision": False,
        "decision_reason": outcome,
        "content_pass": None,
        "audience_pass": None,
        "skill_correct": None,
        "correct": False,
        "elapsed_seconds": 1.0,
        "judge_errors": {},
        "judge_group": "no_judge",
        "content_result": None,
        "audience_result": None,
    }
    if outcome == "abstained":
        reason = "unnecessary_abstention" if answerable else "correct"
        row.update(status="insufficient", decision=not answerable, decision_reason=reason)
        row["correct"] = not answerable
    elif outcome == "unverified":
        row.update(status="invalid_abstention", decision_reason="unverified_abstention", judge_group=ROUTE)
        row["judge_errors"] = {"abstention": "http_503"}
    elif outcome in ANSWERS:
        content = ANSWERS[outcome][0] if answerable else None
        row.update(
            status="answered",
            decision=answerable,
            decision_reason="correct" if answerable else "gap_answer",
            content_pass=content,
            audience_pass=True,
            correct=answerable and content is True,
            judge_group=ROUTE,
            audience_result={"pass": True, "reason": CANARY},
        )
        if answerable and outcome == "unjudged":
            row["judge_errors"] = {"content": "http_429"}
        elif answerable:
            criteria = [{"verdict": "met" if content else "missing", "reason": CANARY}]
            row["content_result"] = {"pass": content, "criteria": criteria, "reason": CANARY}
    else:
        assert outcome in check.FAILED_STATUS
    row.update(changes)
    return row


def v1_item(qid, family, audience, answerable, outcome, **changes):
    """P5-v1 (protocols/P5.md 1.3.1), retained for the original sealed runs."""
    row = {
        "question_id": qid,
        "family_id": family,
        "audience": audience,
        "answerable": answerable,
        "model": None if outcome in ("missing", "duplicate") else "qwen4",
        "status": outcome,
        "decision": False,
        "decision_reason": outcome,
        "content_pass": None,
        "evidence_pass": None,
        "audience_pass": None,
        "skill_correct": None,
        "strict": False,
        "elapsed_seconds": 1.0,
        "judge_errors": {},
        "judge_group": "no_judge",
        "content_result": None,
        "evidence_result": None,
        "audience_result": None,
        "atoms": None,
    }
    if outcome == "abstained":
        reason = "unnecessary_abstention" if answerable else "correct"
        row.update(status="insufficient", decision=not answerable, decision_reason=reason)
        row["strict"] = not answerable
    elif outcome == "unverified":
        row.update(status="invalid_abstention", decision_reason="unverified_abstention", judge_group=ROUTE)
        row["judge_errors"] = {"abstention": "http_503"}
    elif outcome in ANSWERS:
        content, evidence = ANSWERS[outcome]
        row.update(
            status="answered",
            decision=answerable,
            decision_reason="correct" if answerable else "gap_answer",
            content_pass=content if answerable else None,
            evidence_pass=evidence,
            audience_pass=True,
            strict=answerable and outcome == "success",
            judge_group=ROUTE,
            atoms=[{"claim_id": "C1", "text": CANARY}],
            evidence_result={"pass": evidence, "atoms": [{"verdict": "supported", "reason": CANARY}]},
            audience_result={"pass": True, "reason": CANARY},
        )
        if outcome == "unjudged":
            row["judge_errors"] = {"content": "http_429"}
        elif answerable:
            criteria = [{"verdict": "met" if content else "missing", "reason": CANARY}]
            faithful = outcome != "fidelity"
            row["content_result"] = {"pass": content, "faithful_atoms": faithful, "criteria": criteria}
    else:
        assert outcome in check.FAILED_STATUS
    row.update(changes)
    return row


def typed(rows):
    return [check.score_row(row, "fixture") for row in rows]


def fictional(meta_seed, outcome_seed, questions=72, families=24, model="qwen4", schema="v2"):
    """Rows with a fixed fictional question list and outcomes that depend on a second seed.

    Under P5-v2 a drawn evidence or fidelity failure is scored as what P5-v2 makes of it: a success.
    """
    meta, draw = Random(meta_seed), Random(outcome_seed)
    names = ("success", "content", "evidence", "fidelity", "unjudged", "abstained", "format", "abort")
    names += ("error", "missing", "unverified")
    weights = (40, 10, 10, 3, 4, 8, 3, 2, 1, 1, 0)
    rows = []
    for number in range(questions):
        family = f"fam-{meta.randrange(families):02d}"
        audience = meta.choice(("expert", "patient"))
        answerable = meta.random() < 0.8
        outcome = draw.choices(names, weights)[0]
        if not answerable and outcome in ("success", "unjudged"):
            outcome = draw.choice(("abstained", "abstained", "unverified", "content"))
        seconds = None if draw.random() < 0.1 else round(draw.uniform(2, 400), 3)
        group = FALLBACK if draw.random() < 0.15 else ROUTE
        if schema == "v2" and outcome in V1_ONLY:
            outcome = "success"
        row = item(f"q{number:03d}", family, audience, answerable, outcome, schema, elapsed_seconds=seconds)
        row["model"] = row["model"] and model
        if row["judge_group"] != "no_judge":
            row["judge_group"] = group
        if row["status"] == "answered" and draw.random() < 0.05:
            row["judge_errors"]["audience"] = "malformed_json"
            row["audience_pass"] = None
        rows.append(row)
    return rows


# Hand-calculated statistics


def test_family_bootstrap_weights_questions_and_keeps_whole_families():
    values = [("a", 1), ("b", 0), ("a", 1), ("a", 1)]  # Family means average to 1/2, questions to 3/4.
    result = check.family_bootstrap(values)
    assert result == {
        "estimate": F(3, 4),
        "n": 4,
        "families": 2,
        "ci95": [0, 1],  # Two draws of b give 0, two draws of a give 1, each in about a quarter of 10,000.
        "replicates": 10000,
        "seed": 20261213,
        "descriptive_only": True,
        "degenerate": False,
    }
    assert check.family_bootstrap(reversed(values)) == result
    tally = {}
    for pick in check.draws(2):
        tally[pick] = tally.get(pick, 0) + 1
    assert sum(tally.values()) == 10000 and set(tally) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert all(2300 < count < 2700 for count in tally.values())


def test_interval_equals_direct_simulation_with_linear_interpolation():
    maker = Random(4)
    groups = {
        f"f{i:02d}": [F(maker.choice((-1, 0, 0, 1, 1))) for _ in range(maker.randrange(1, 8))]
        for i in range(23)
    }
    observations = [(name, value) for name, values in groups.items() for value in values]
    maker.shuffle(observations)
    result = check.family_bootstrap(observations)
    total = sum(map(len, groups.values()))
    assert result["estimate"] == F(sum(map(sum, groups.values())), total)
    assert (result["n"], result["families"], result["replicates"]) == (total, 23, 10000)
    assert result["descriptive_only"] is False and result["degenerate"] is False

    units = [groups[name] for name in sorted(groups)]
    generator = Random(20261213)
    values = []
    for _ in range(10000):
        drawn = generator.choices(units, k=23)  # The reading of the protocol, written without the control.
        values.append(F(sum(map(sum, drawn)), sum(map(len, drawn))))
    values.sort()
    low = values[249] + (values[250] - values[249]) * F(975, 1000)  # Position 9999 * 0.025 = 249.975
    high = values[9749] + (values[9750] - values[9749]) * F(25, 1000)  # Position 9999 * 0.975 = 9749.025
    assert result["ci95"] == [low, high] and low < result["estimate"] < high
    # The example separates the registered interval from its neighbours.
    assert values[239] < values[249] < values[259] and values[9739] < values[9749] < values[9759]
    assert len(set(values)) > 1000

    # Every interval restarts the stream: a second interval with the same number of families reuses the draws.
    doubled = check.family_bootstrap((name, value * 2) for name, value in observations)
    assert doubled["ci95"] == [low * 2, high * 2]
    other = Random(20261213)
    again = [other.choices(range(7), k=7) for _ in range(3)]
    assert [list(pick) for pick in check.draws(7)[:3]] == again
    assert check.quantile([0, 1, 2, 3], F(1, 2)) == F(3, 2)
    assert check.quantile(list(range(10000)), F(25, 1000)) == F(249975, 1000)
    assert check.quantile(list(range(10000)), F(975, 1000)) == F(9749025, 1000)
    assert check.quantile([F(7)], F(95, 100)) == 7


def test_no_interval_below_two_families_and_descriptive_labels():
    single = check.family_bootstrap([("a", 1), ("a", 0)])
    assert (single["estimate"], single["ci95"], single["replicates"]) == (F(1, 2), None, 0)
    assert single["descriptive_only"] is True and single["degenerate"] is None
    empty = check.family_bootstrap([])
    assert (empty["estimate"], empty["n"], empty["families"], empty["ci95"]) == (None, 0, 0, None)
    constant = check.family_bootstrap([(name, 1) for name in "abc"])
    assert constant["ci95"] == [1, 1] and constant["degenerate"] is True
    assert constant["descriptive_only"] is True

    def varied(families):
        return check.family_bootstrap((f"f{i:02d}", i % 2) for i in range(families))

    assert varied(19)["descriptive_only"] is True and varied(20)["descriptive_only"] is False
    constant_many = check.family_bootstrap((f"f{i:02d}", 0) for i in range(25))
    assert constant_many["degenerate"] is True and constant_many["descriptive_only"] is True


def hand_rows():
    """Ten questions in three families. Every expected number below is calculated by hand."""
    return [
        item("q01", "fa", "expert", True, "success", elapsed_seconds=2.0),
        item("q02", "fa", "expert", True, "content", elapsed_seconds=4.0),
        item("q03", "fa", "patient", True, "abstained", elapsed_seconds=None),
        item("q04", "fb", "patient", True, "success", elapsed_seconds=6.0),
        item("q05", "fb", "patient", True, "format", elapsed_seconds=None),
        item("q06", "fb", "expert", False, "abstained", elapsed_seconds=1),
        item("q07", "fc", "expert", False, "content", elapsed_seconds=3.0),
        item("q08", "fc", "patient", True, "unjudged", elapsed_seconds=8.0),
        item("q09", "fc", "expert", True, "missing", elapsed_seconds=None),
        item("q10", "fc", "patient", False, "unverified", elapsed_seconds=None),
    ]


def test_every_question_stays_in_its_denominator():
    summary = check.summarize(typed(hand_rows()), ROUTE)

    def rate(count, total):
        return {"count": count, "denominator": total, "rate": F(count, total)}

    # correct: q01 and q04 (decision with every criterion met) and q06 (genuine abstention on a gap).
    assert (summary["n"], summary["families"], summary["correct_count"]) == (10, 3, 3)
    assert summary["correct"]["estimate"] == F(3, 10) and summary["correct"]["n"] == 10
    assert summary["correct_answerable"]["estimate"] == F(2, 7) and summary["correct_answerable"]["n"] == 7
    assert summary["decision"] == rate(5, 10)  # A judge error or wrong content is still a correct decision.
    assert summary["gap_answer"] == rate(1, 3) and summary["correct_abstention"] == rate(1, 3)
    assert summary["unnecessary_abstention"] == rate(1, 7)
    assert summary["content_success"] == rate(2, 7) and "evidence_success" not in summary
    assert summary["decision_counts"] == {
        "correct": 5,
        "unnecessary_abstention": 1,
        "format": 1,
        "gap_answer": 1,
        "missing": 1,
        "unverified_abstention": 1,
    }
    failures = {"format", "missing", "unverified_abstention", "gap_answer", "unnecessary_abstention"}
    assert summary["error_counts"] == {r: int(r in failures) for r in check.REPORTED_REASONS}
    assert summary["judge_errors"] == {"content/http_429": 1, "abstention/http_503": 1}
    assert summary["judge_error_questions"] == 2
    expert, patient = (summary["answerable_by_audience"][name] for name in ("expert", "patient"))
    assert (expert["correct"]["estimate"], expert["correct"]["n"]) == (F(1, 3), 3)
    assert (patient["correct"]["estimate"], patient["correct"]["n"]) == (F(1, 4), 4)
    assert expert["audience_success"] == rate(2, 3) and patient["audience_success"] == rate(2, 4)
    assert expert["skill_correct"] == {"count": 0, "denominator": 0, "rate": None}
    assert summary["elapsed_seconds"] == {
        "n": 6,
        "missing": 4,
        "median": F(7, 2),  # 1 2 3 4 6 8
        "p95": F(15, 2),  # Position 4.75 between 6 and 8.
        "total_observed": 24,
    }
    routes = summary["route_sensitivity"]
    assert set(routes["by_group"]) == {ROUTE, "no_judge"} and routes["endpoint"] == "correct"
    assert routes["by_group"][ROUTE]["questions"] == 6 and routes["by_group"][ROUTE]["unrated"] == 0
    assert routes["by_group"][ROUTE]["estimate"]["estimate"] == F(2, 6)
    assert routes["excluding_fallback"]["estimate"]["estimate"] == F(3, 10)
    assert [check.still_possible(row) for row in typed(hand_rows())] == [False] * 7 + [True, False, True]


def test_only_a_failed_abstention_or_content_call_leaves_a_success_possible():
    """P5-v2: only the abstention and content judgments can still change correct."""
    cases = {
        "content was never judged": (item("q1", "fa", outcome="unjudged"), True),
        "content was judged as failed": (
            item("q2", "fa", outcome="content", judge_errors={"audience": "http_503"}),
            False,
        ),
        "a retired atomization error decides nothing": (
            item("q3", "fa", outcome="content", judge_errors={"atomize": "http_503"}),
            False,
        ),
        "already correct": (item("q4", "fa", outcome="success", judge_errors={"audience": "x"}), False),
        "technical failure": (item("q5", "fa", outcome="format"), False),
        "unverified abstention on a gap": (item("q6", "fa", answerable=False, outcome="unverified"), True),
        "unverified abstention on an answerable question": (item("q7", "fa", outcome="unverified"), False),
        "abstention without judge error": (item("q8", "fa", outcome="abstained"), False),
    }
    rows = typed([row for row, _ in cases.values()])
    assert [check.still_possible(row) for row in rows] == [expected for _, expected in cases.values()]


def test_p5_v1_only_a_failed_deciding_judge_call_leaves_a_success_possible():
    error = {"evidence": "http_503"}
    cases = {
        "content was never judged": (item(schema="v1", qid="q1", family="fa", outcome="unjudged"), True),
        "content failed": (
            item(
                schema="v1",
                qid="q2",
                family="fa",
                outcome="content",
                judge_errors=error,
                evidence_pass=None,
            ),
            False,
        ),
        "evidence failed": (
            item(
                schema="v1", qid="q3", family="fa", outcome="evidence", judge_errors={"atomize": "http_503"}
            ),
            False,
        ),
        "no deciding layer": (
            item(
                schema="v1", qid="q4", family="fa", outcome="content", judge_errors={"audience": "http_503"}
            ),
            False,
        ),
        "already a success": (
            item(
                schema="v1", qid="q5", family="fa", outcome="success", judge_errors={"audience": "http_503"}
            ),
            False,
        ),
        "technical failure": (item(schema="v1", qid="q6", family="fa", outcome="format"), False),
        "unverified abstention on a gap": (
            item(schema="v1", qid="q7", family="fa", answerable=False, outcome="unverified"),
            True,
        ),
        "answered gap": (
            item(
                schema="v1", qid="q8", family="fa", answerable=False, outcome="content", judge_errors=error
            ),
            False,
        ),
        "abstention without judge error": (
            item(schema="v1", qid="q9", family="fa", outcome="abstained"),
            False,
        ),
    }
    rows = typed([row for row, _ in cases.values()])
    assert [check.still_possible(row) for row in rows] == [expected for _, expected in cases.values()]
    runs = as_runs(
        **{name: [dict(row, model=name) for row, _ in cases.values()] for name in check.CANDIDATES}
    )
    record = check.selection_report(runs)["candidates"]["qwen4"]
    # One success. The registered bound adds all six failures with a judge error, the heuristic only two.
    assert (record["strict_count"], record["upper_count"], record["reachable_count"]) == (1, 7, 3)


def test_values_are_compared_by_type_and_measured_values_by_tolerance():
    agree = check.agree
    assert agree(3, 3) and agree("format", "format") and agree(None, None) and agree(True, True)
    assert not agree(3.0, 3) and not agree(True, 1) and not agree(1, True) and not agree("3", 3)
    assert not agree(None, 0) and not agree(0, None) and not agree(0, False)
    assert agree(0.5, F(1, 2)) and agree(1, F(1)) and agree(1 / 3, F(1, 3))
    assert not agree(True, F(1)) and not agree("0.5", F(1, 2)) and not agree(None, F(0))
    assert not agree(float("nan"), F(0)) and not agree(float("inf"), F(1))
    assert agree(0.3 + 1e-11, F(3, 10)) and not agree(0.3 + 1e-9, F(3, 10))
    assert agree(1e-13, F(0)) and not agree(1e-11, F(0))


def test_skill_routing_counts_only_observed_rows():
    rows = hand_rows()
    rows[0]["skill_correct"], rows[1]["skill_correct"] = True, False
    expert = check.summarize(typed(rows), ROUTE)["answerable_by_audience"]["expert"]
    assert expert["skill_correct"] == {"count": 1, "denominator": 2, "rate": F(1, 2)}


@pytest.mark.parametrize(
    ("index", "change", "message"),
    [
        (
            1,
            {"correct": True},
            "correct differs from a correct decision with every criterion met: 1 questions (q02)",
        ),
        (
            0,
            {"correct": False},
            "correct differs from a correct decision with every criterion met: 1 questions (q01)",
        ),
        (5, {"correct": False}, "correct differs from a correct abstention on a gap"),
        (2, {"decision_reason": "correct"}, "status and decision_reason contradict each other"),
        (0, {"decision": False, "correct": False}, "decision is not exactly the reason correct"),
        (7, {"judge_errors": {}}, "content verdict and content judge error contradict each other"),
        (
            1,
            {"judge_errors": {"content": "http_429"}},
            "content verdict and content judge error contradict each other",
        ),
        (4, {"content_pass": True}, "judged layers on an answer that was never assessed"),
        (6, {"content_pass": False}, "content judged on a gap"),
        (9, {"judge_errors": {}}, "unverified abstention without a recorded abstention judge error"),
        (8, {"status": "vanished", "decision_reason": "vanished"}, "status and decision_reason contradict"),
    ],
)
def test_contradictions_within_a_row_are_found(index, change, message):
    rows = hand_rows()
    assert check.row_findings(typed(rows)) == ([], 0)
    rows[index].update(change)
    findings, _ = check.row_findings(typed(rows))
    assert any(message in text for text in findings), findings


def v1_hand_rows():
    """The hand rows under P5-v1, where q08 to q10 keep their outcomes and nothing else changes."""
    return [
        item(r["question_id"], r["family_id"], r["audience"], r["answerable"], outcome, "v1")
        for r, outcome in zip(
            hand_rows(),
            ("success", "content", "abstained", "success", "format", "abstained", "content", "unjudged")
            + ("missing", "unverified"),
            strict=True,
        )
    ]


def test_p5_v1_failures_by_decomposition_fidelity_are_counted_not_judged():
    rows = v1_hand_rows() + [item("q11", "fa", "expert", True, "fidelity", "v1")]
    assert check.row_findings(typed(rows)) == ([], 1)
    rows[1]["strict"] = True
    findings, _ = check.row_findings(typed(rows))
    assert any("strict success without correct decision, content and evidence" in t for t in findings)
    summary = check.summarize(typed(v1_hand_rows()), ROUTE)
    assert summary["strict_count"] == 3 and summary["evidence_success"]["count"] == 4
    assert "correct" not in summary and summary["route_sensitivity"]["endpoint"] == "strict"


def test_p5_v2_has_no_decomposition_slack():
    """P5-v2 defines correct exactly, so a correct decision with every criterion met must be correct."""
    rows = hand_rows()
    assert check.row_findings(typed(rows)) == ([], 0)


def test_schemas_are_recognized_and_never_mixed():
    assert check.schema_of(check.COLUMNS) == "P5-v2" and check.schema_of(check.COLUMNS_V1) == "P5-v1"
    assert typed([item("q1", "fa")])[0]["schema"] == "P5-v2"
    assert typed([item("q1", "fa", schema="v1")])[0]["schema"] == "P5-v1"
    with pytest.raises(check.Rejected, match="neither"):
        check.score_row({**item("q1", "fa"), "strict": True}, "fixture")
    mixed = typed([item("q1", "fa"), item("q2", "fa", schema="v1")])
    with pytest.raises(check.Rejected, match="mixed"):
        check.summarize(mixed, ROUTE)
    with pytest.raises(check.Rejected, match="mixed"):
        check.pair_rows(typed([item("q1", "fa")]), typed([item("q1", "fa", schema="v1")]))


def test_paired_difference_is_candidate_minus_baseline_per_question():
    baseline = [
        item("q1", "fa", outcome="content", elapsed_seconds=10.0),
        item("q2", "fa", outcome="success", elapsed_seconds=20.0),
        item("q3", "fb", outcome="success", elapsed_seconds=None),
        item("q4", "fb", "patient", False, "content", elapsed_seconds=5.5),
        item("q5", "fc", "patient", outcome="format", elapsed_seconds=1.0),
        item("q6", "fc", "patient", outcome="content", elapsed_seconds=2.0, judge_group=FALLBACK),
    ]
    candidate = [
        item("q6", "fc", "patient", outcome="success", elapsed_seconds=4.5),
        item("q5", "fc", "patient", outcome="success", elapsed_seconds=3.0),
        item("q4", "fb", "patient", False, "abstained", elapsed_seconds=7.5),
        item("q3", "fb", outcome="abstained", elapsed_seconds=9.0),
        item("q2", "fa", outcome="success", elapsed_seconds=18.0),
        item("q1", "fa", outcome="success", elapsed_seconds=16.0),
    ]
    pairs = check.pair_rows(typed(baseline), typed(candidate))
    assert [x["question_id"] for x, _ in pairs] == [f"q{i}" for i in range(1, 7)]
    result = check.comparison(pairs, ROUTE)
    delta = result["correct_delta"]  # +1 0 -1 +1 +1 +1
    assert (delta["estimate"], delta["n"], delta["families"]) == (F(3, 6), 6, 3)
    assert (delta["baseline"], delta["candidate"], delta["improved"], delta["worsened"]) == (2, 5, 4, 1)
    assert result["answerable"]["estimate"] == F(2, 5) and result["gaps"]["estimate"] == 1
    assert result["gaps"]["ci95"] is None and result["direction"] == "candidate_minus_baseline"
    assert result["missing_latency_pairs"] == 1
    assert result["elapsed_seconds_delta_observed"]["estimate"] == F(6 - 2 + 2 + 2 + F(5, 2), 5)
    assert result["decision_transitions"] == {
        "answered_to_answered": 3,
        "answered_to_insufficient": 2,
        "format_to_answered": 1,
    }
    groups = result["route_sensitivity"]["by_group"]
    assert [(g["baseline_route"], g["candidate_route"], g["delta"]["n"]) for g in groups] == [
        (ROUTE, ROUTE, 2),
        (ROUTE, "no_judge", 2),
        (FALLBACK, ROUTE, 1),
        ("no_judge", ROUTE, 1),
    ]
    assert result["route_sensitivity"]["excluding_fallback"]["n"] == 5
    assert result["route_sensitivity"]["excluding_fallback"]["estimate"] == F(2, 5)
    with pytest.raises(check.Rejected, match="different questions"):
        check.pair_rows(typed(baseline), typed(candidate[1:]))
    candidate[0]["family_id"] = "fa"
    with pytest.raises(check.Rejected, match="family, audience or answerability"):
        check.pair_rows(typed(baseline), typed(candidate))


# P3 selection


def screen_rows(model, strict, technical=0, judge=0, audience_only=0, questions=20):
    """One candidate on the shared fictional question list: successes first, then the named failures.

    The P3 selection is registered on P5-v1 strict success, so the screen rows use the P5-v1 schema.
    """
    outcomes = ["success"] * strict + ["format"] * technical + ["unjudged"] * judge
    outcomes += ["content"] * (questions - len(outcomes))
    rows = []
    for number, outcome in enumerate(outcomes):
        audience = "expert" if number % 2 else "patient"
        row = item(f"q{number:02d}", f"fam-{number % 7}", audience, True, outcome, "v1")
        row["model"] = model
        rows.append(row)
    for row in rows[len(rows) - audience_only :] if audience_only else ():
        row["judge_errors"] = {"audience": "malformed_json"}  # Failed on content, so never a success.
        row["audience_pass"] = None
    return rows


def as_runs(**rows):
    def run(name):
        parameters = {"split": "dev", "judge": JUDGE, "judge_provider": ROUTE, "judge_fallback": FALLBACK}
        return {
            "name": "score-" + name,
            "parameters": {**parameters, "max_calls": 3000},
            "rows": typed(rows[name]),
            "summary": {"generator": name},
            "audit": {},
            "digests": {"summary.json": "0" * 64},
        }

    return {name: run(name) for name in check.CANDIDATES}


def test_selection_ranks_by_strict_count_then_failures_then_fixed_order():
    report = check.selection_report(
        as_runs(
            qwen4=screen_rows("qwen4", 9), inkling2=screen_rows("inkling2", 10), lfm3=screen_rows("lfm3", 5)
        )
    )
    assert report["ranking"] == ["inkling2", "qwen4", "lfm3"] and report["selected"] == "inkling2"
    assert report["decided_by_tie_break"] is False and report["ranking_invariant"] is True
    assert report["candidates"]["inkling2"]["strict"] == F(10, 20)
    assert report["overtake"]["qwen4"] == {"successes_needed": 1, "unresolved": 0, "still_possible": 0}

    tied = check.selection_report(
        as_runs(
            qwen4=screen_rows("qwen4", 8, technical=2),
            inkling2=screen_rows("inkling2", 8, technical=1),
            lfm3=screen_rows("lfm3", 8, technical=1),
        )
    )
    assert tied["ranking"] == ["inkling2", "lfm3", "qwen4"] and tied["decided_by_tie_break"] is True
    assert tied["candidates"]["qwen4"]["errors"] == 2 and tied["ranking_invariant"] is True


def test_judge_errors_decide_whether_the_selection_is_invariant():
    # qwen4 has 9 successes and one failure with a deciding judge error: its upper bound ties inkling2.
    close = as_runs(
        qwen4=screen_rows("qwen4", 9, judge=1),
        inkling2=screen_rows("inkling2", 10),
        lfm3=screen_rows("lfm3", 5),
    )
    report = check.selection_report(close)
    assert report["selected"] == "inkling2" and report["candidates"]["qwen4"]["upper_bound"] == F(10, 20)
    assert report["ranking_invariant"] is False  # A tie would fall to qwen4 by the fixed order.
    assert report["sensitivity"]["registered"] == {"ranking_invariant": False, "winner_invariant": False}
    assert report["overtake"]["qwen4"] == {"successes_needed": 1, "unresolved": 1, "still_possible": 1}
    assert "another candidate could be selected" in " ".join(report["notes"])

    # The same counts with the leader first in the fixed order: a tie stays with the leader.
    mirrored = as_runs(
        qwen4=screen_rows("qwen4", 10),
        inkling2=screen_rows("inkling2", 9, judge=1),
        lfm3=screen_rows("lfm3", 5),
    )
    report = check.selection_report(mirrored)
    assert report["ranking_invariant"] is True
    assert report["overtake"]["inkling2"]["successes_needed"] == 2

    # An audience-only judge error on a content failure enters the registered bound, not the reachable one.
    loose = as_runs(
        qwen4=screen_rows("qwen4", 9, audience_only=2),
        inkling2=screen_rows("inkling2", 10),
        lfm3=screen_rows("lfm3", 5, judge=3),
    )
    report = check.selection_report(loose)
    assert report["candidates"]["qwen4"]["upper_count"] == 11
    assert report["candidates"]["qwen4"]["reachable_count"] == 9
    assert report["sensitivity"]["registered"] == {"ranking_invariant": False, "winner_invariant": False}
    assert report["sensitivity"]["reachable"] == {"ranking_invariant": True, "winner_invariant": True}
    # Only the pair below the winner is unstable here: lfm3 can reach 8, qwen4 stays below inkling2.
    lower = as_runs(
        qwen4=screen_rows("qwen4", 7),
        inkling2=screen_rows("inkling2", 12),
        lfm3=screen_rows("lfm3", 5, judge=3),
    )
    report = check.selection_report(lower)
    assert report["sensitivity"]["registered"] == {"ranking_invariant": False, "winner_invariant": True}


def order(counts, errors):
    """The registered rule on plain counts, written without the control."""
    names = check.CANDIDATES
    return sorted(names, key=lambda name: (-counts[name], errors[name], names.index(name)))


def test_invariance_equals_exhaustive_enumeration_of_judge_outcomes():
    generator = Random(7)
    seen = set()
    for _ in range(300):
        strict = {name: generator.randrange(4, 9) for name in check.CANDIDATES}
        judge = {name: generator.randrange(0, 4) for name in check.CANDIDATES}
        technical = {name: generator.randrange(0, 3) for name in check.CANDIDATES}
        rows = {
            n: screen_rows(n, strict[n], technical[n], judge[n], questions=16) for n in check.CANDIDATES
        }
        report = check.selection_report(as_runs(**rows))
        observed = order(strict, technical)
        assert report["ranking"] == observed
        ranges = [range(strict[name], strict[name] + judge[name] + 1) for name in check.CANDIDATES]
        outcomes = [
            order(dict(zip(check.CANDIDATES, counts, strict=True)), technical)
            for counts in itertools.product(*ranges)
        ]
        expected = {
            "ranking_invariant": all(result == observed for result in outcomes),
            "winner_invariant": all(result[0] == observed[0] for result in outcomes),
        }
        assert report["sensitivity"]["registered"] == expected
        assert report["sensitivity"]["reachable"] == expected  # Every judge error here can decide.
        for rival, entry in report["overtake"].items():
            needed = min(
                (
                    extra
                    for extra in range(17)
                    if order({**strict, rival: strict[rival] + extra}, technical)[0] == rival
                ),
            )
            assert entry["successes_needed"] == needed
        seen.add((expected["ranking_invariant"], expected["winner_invariant"]))
    assert seen == {(True, True), (False, True), (False, False)}


def test_selection_refuses_test_scores_and_unequal_question_lists():
    runs = as_runs(
        qwen4=screen_rows("qwen4", 3), inkling2=screen_rows("inkling2", 2), lfm3=screen_rows("lfm3", 1)
    )
    runs["lfm3"]["parameters"]["split"] = "test"
    with pytest.raises(check.Rejected, match="never reads a test score"):
        check.selection_report(runs)
    runs = as_runs(
        qwen4=screen_rows("qwen4", 3),
        inkling2=screen_rows("inkling2", 2, questions=19),
        lfm3=screen_rows("lfm3", 1),
    )
    with pytest.raises(check.Rejected, match="not scored on the same questions"):
        check.selection_report(runs)
    runs = as_runs(
        qwen4=screen_rows("lfm3", 3), inkling2=screen_rows("inkling2", 2), lfm3=screen_rows("lfm3", 1)
    )
    runs["inkling2"]["parameters"]["max_calls"] = 10
    report = check.selection_report(runs)
    assert "qwen4: the score run belongs to another generator" in report["deviations"]
    assert any("different judge settings or call limits" in text for text in report["deviations"])


def test_selection_refuses_p5_v2_scores():
    rows = {name: fictional(1, 2, 20, 7, model=name) for name in check.CANDIDATES}
    with pytest.raises(check.Rejected, match="registered on P5-v1 strict"):
        check.selection_report(as_runs(**rows))


# Writing comparison


def writing_pairs(families, improved=lambda i: i % 2 == 0, worsened=lambda i: False):
    baseline, candidate = [], []
    for i in range(families):
        audience = "expert" if i % 2 else "patient"
        before = "success" if worsened(i) else "content"
        after = "success" if improved(i) and not worsened(i) else "content"
        baseline.append(item(f"q{i:02d}", f"fam-{i:02d}", audience, True, before))
        candidate.append(item(f"q{i:02d}", f"fam-{i:02d}", audience, True, after, skill_correct=True))
    return check.pair_rows(typed(baseline), typed(candidate))


def rating(pair, preference=1.0, reason=None, eligible=True, routing="correct"):
    x, _ = pair
    return {
        **{key: x[key] for key in ("question_id", "family_id", "audience", "answerable")},
        "equal_input_protocol": eligible,
        "candidate_side": "A",
        "preference": preference,
        "reason": reason,
        "skill_correct": routing == "correct",
        "routing": routing,
        "judgment": None if preference is None else {"preference": "A", "reason": CANARY},
        "judge_task": None,
        "judge_group": ROUTE if preference is not None else "no_judge",
    }


def ratings_for(pairs, **changes):
    return [dict(rating(pair), preference=F(1), **changes) for pair in pairs]


def test_noninferiority_needs_inputs_audit_families_and_variation():
    pairs = writing_pairs(25)
    met = check.noninferiority(pairs, ratings_for(pairs), True)
    assert met["result"] == "criterion_met" and met["limitations"] == [] and met["margin"] == F(1, 20)
    assert met["delta"]["estimate"] == F(13, 25) and met["delta"]["ci95"][0] > F(-1, 20)

    few = check.noninferiority(pairs[:19], ratings_for(pairs[:19]), True)
    assert (few["result"], few["limitations"]) == ("inconclusive", ["few_families"])
    same = writing_pairs(25, improved=lambda i: False)
    flat = check.noninferiority(same, ratings_for(same), True)
    assert (flat["result"], flat["limitations"]) == ("inconclusive", ["uninformative_interval"])
    assert flat["delta"]["degenerate"] is True

    unverified = check.noninferiority(pairs, ratings_for(pairs)[:-1], True)
    assert unverified["limitations"] == ["unverified_inputs"]
    unequal = ratings_for(pairs)
    unequal[3]["equal_input_protocol"] = False
    assert check.noninferiority(pairs, unequal, True)["limitations"] == ["unverified_inputs"]
    assert check.noninferiority(pairs, ratings_for(pairs), False)["limitations"] == ["incomplete_audit"]
    pairs[4][1]["judge_errors"]["audience"] = (
        "http_429"  # Audience alone leaves the factual audit complete.
    )
    assert check.noninferiority(pairs, ratings_for(pairs), True)["limitations"] == []
    pairs[4][1]["judge_errors"]["content"] = "http_429"
    everything = check.noninferiority(pairs[:10], ratings_for(pairs)[:9], True)
    assert everything["limitations"] == ["incomplete_audit", "unverified_inputs", "few_families"]

    worse = writing_pairs(25, improved=lambda i: False, worsened=lambda i: i < 6)
    lost = check.noninferiority(worse, ratings_for(worse), True)
    assert lost["delta"]["estimate"] == F(-6, 25) and lost["delta"]["ci95"][1] < F(-1, 20)
    assert (lost["result"], lost["limitations"]) == ("criterion_not_met", [])


def test_a_lower_limit_on_the_margin_does_not_meet_the_criterion(monkeypatch):
    pairs = writing_pairs(25)
    for low, result in ((F(-1, 20), "criterion_not_met"), (F(-1, 20) + F(1, 10**12), "criterion_met")):
        delta = {**check.paired(pairs), "ci95": [low, F(1, 2)], "degenerate": False}
        monkeypatch.setattr(check, "paired", lambda _, delta=delta: delta)
        assert check.noninferiority(pairs, ratings_for(pairs), True)["result"] == result
        monkeypatch.undo()


def test_writing_summary_separates_rated_unrated_and_blocked_pairs():
    pairs = writing_pairs(8)
    ratings = [
        dict(rating(pairs[0]), preference=F(1)),
        dict(rating(pairs[1]), preference=F(1, 2)),
        dict(rating(pairs[2]), preference=F(0), routing="wrong", skill_correct=False),
        dict(rating(pairs[3], None, "unassessable")),
        dict(rating(pairs[4], None, "judge_error/http_429")),
        dict(
            rating(pairs[5], None, "unverified_pair", eligible=False, routing="absent"), skill_correct=False
        ),
        dict(
            rating(pairs[6], None, "source_not_completed", eligible=False, routing="unobservable"),
            skill_correct=False,
            source_error_type="timeout",
        ),
        dict(rating(pairs[7]), preference=F(1)),
    ]
    summary = check.skill_summary(pairs, ratings, True)
    pooled = summary["all"]
    assert (pooled["wins"], pooled["ties"], pooled["losses"]) == (2, 1, 1)
    assert (
        pooled["candidate_preference"]["estimate"] == F(5, 8) and pooled["candidate_preference"]["n"] == 4
    )
    assert pooled["coverage"] == F(4, 8)
    assert pooled["unrated"] == {
        "unassessable": 1,
        "judge_error/http_429": 1,
        "unverified_pair": 1,
        "source_not_completed": 1,
    }
    assert (pooled["unverified_pairs"], pooled["source_not_completed"]) == (1, 1)
    assert pooled["routing"] == {"correct": 5, "wrong": 1, "absent": 1, "unobservable": 1}
    assert pooled["skill_correct"]["estimate"] == F(5, 8)
    assert pooled["skill_correct_observed"]["estimate"] == F(5, 7)
    assert summary["source_errors_all_questions"] == {"timeout": 1}
    assert summary["source_not_completed_all_questions"] == 1
    assert summary["expert"]["candidate_preference"]["n"] == 2  # q01 and q07
    # Patient pairs are the even ones: all four improve, so their interval has no width.
    assert summary["patient"]["noninferiority"]["limitations"] == [
        "unverified_inputs",
        "few_families",
        "uninformative_interval",
    ]
    assert summary["both_audiences_meet_criterion"] is False


# Selection record reader


RECORD = """selected: inkling2
model_id: fictional/model-2
split: dev
rule: 'highest pooled strict success on the development split; ties: fewer technical
  failures, then the fixed order'
screen: runs/screen/screen.json
decided_by_tie_break: false
ranking:
- inkling2
- qwen4
- lfm3
ranking_invariant: true
candidates:
  qwen4:
    score_run: runs/eval-score-a
    summary_sha256: 0a1b2c
    strict: 0.45
    strict_ci95:
    - 0.25
    - 1.0e-05
    upper_bound: 1.0
    judge_errors: {}
    audience:
      expert:
        n: 10
        strict: 4
    config:
      judge_fallback: null
      max_calls: 3000
  lfm3:
    strict_ci95: null
    judge_errors:
      content/http_429: 2
      'evidence/odd: key': 1
    version: 1.3.1
selected_utc: '2026-12-14T03:10:00+00:00'
note: Development measurement; judge-error upper bounds are sensitivity bounds, not
  confidence intervals.
quoted: "tab\\there \\
  \\ and \\"more\\""
apostrophe: 'it''s'
unresolved:
- question: q001
  layers:
  - content
  - evidence
  detail:
    code: http_429
- question: q002
  layers: []
- 'odd: key': 1
- plain
"""


def test_selection_record_reader_reads_the_block_layout():
    assert check.BlockYaml(RECORD).mapping(0) == {
        "selected": "inkling2",
        "model_id": "fictional/model-2",
        "split": "dev",
        "rule": "highest pooled strict success on the development split; ties: fewer technical "
        "failures, then the fixed order",
        "screen": "runs/screen/screen.json",
        "decided_by_tie_break": False,
        "ranking": ["inkling2", "qwen4", "lfm3"],
        "ranking_invariant": True,
        "candidates": {
            "qwen4": {
                "score_run": "runs/eval-score-a",
                "summary_sha256": "0a1b2c",
                "strict": 0.45,
                "strict_ci95": [0.25, 1e-05],
                "upper_bound": 1.0,
                "judge_errors": {},
                "audience": {"expert": {"n": 10, "strict": 4}},
                "config": {"judge_fallback": None, "max_calls": 3000},
            },
            "lfm3": {
                "strict_ci95": None,
                "judge_errors": {"content/http_429": 2, "evidence/odd: key": 1},
                "version": "1.3.1",
            },
        },
        "selected_utc": "2026-12-14T03:10:00+00:00",
        "note": "Development measurement; judge-error upper bounds are sensitivity bounds, not "
        "confidence intervals.",
        "quoted": 'tab\there  and "more"',
        "apostrophe": "it's",
        "unresolved": [
            {"question": "q001", "layers": ["content", "evidence"], "detail": {"code": "http_429"}},
            {"question": "q002", "layers": []},
            {"odd: key": 1},
            "plain",
        ],
    }


@pytest.mark.parametrize(
    "text",
    [
        "a: [1, 2]",
        "a: {b: 1}",
        "a: &anchor 1",
        "a: |\n  block",
        "a:\n- - 1",
        "a: 1\na: 2",
        "a: yes",
        "a: 0123",
        "a: 2026-12-14",
        "a: 1_000",
        "a: .nan",
        "a:\nb: 1",
        "a: 'open",
        "a: 1 # comment",
        "\ta: 1",
        "a: 1\n\nb: 2",
        "- a",
        "? a\n: 1",
        'a: "\\q"',
        "1: a",
        "a: b: c",
    ],
)
def test_selection_record_reader_rejects_what_it_does_not_support(text, tmp_path):
    path = tmp_path / "SELECTED.yaml"
    path.write_text(text + "\n", encoding="utf-8")
    with pytest.raises(check.Rejected):
        check.BlockYaml.read(path)


# Fictional run folders. The summaries are the control's own numbers. See the module text.


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def seal(folder, kind, parameters, inputs=None, **changes):
    outputs = {
        str(path.relative_to(folder)): digest(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    manifest = {
        "version": "P5-1.3.1",
        "run_id": folder.name,
        "kind": kind,
        "commit": "c" * 40,
        "dirty": False,
        "seed": 20261213,
        "parameters": parameters,
        "inputs_sha256": inputs or {},
        "abort": None,
        "finished": "2026-01-01T00:00:00+00:00",
        "outputs_sha256": outputs,
        **changes,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def reseal(folder, **changes):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    kept = {key: manifest[key] for key in ("version", "commit", "dirty", "seed", "abort", "finished")}
    seal(folder, manifest["kind"], manifest["parameters"], manifest["inputs_sha256"], **{**kept, **changes})


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def columns_of(rows):
    return check.SCHEMAS[check.schema_of(rows[0])]["columns"]


def endpoint_of(rows):
    return check.SCHEMAS[check.schema_of(rows[0])]["endpoint"]


def write_table(path, rows):
    columns = columns_of(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            cells = {}
            for column in columns:
                value = row[column]
                if isinstance(value, dict):
                    value = json.dumps(value, sort_keys=True, separators=(",", ":"))
                cells[column] = int(value) if isinstance(value, bool) else value
            writer.writerow(cells)


def own_summary(rows, audit=()):
    summary = check.plain(check.summarize(typed(rows), ROUTE))
    models = sorted({row["model"] for row in rows if row["model"]})
    summary.update(
        generator=models[0] if models else None,
        response_audit_entries=len(audit),
        complete_judgments=not audit and not summary["judge_errors"],
        criterion_counts={"met": 1},
        human_calibration="pending",
        judge_calls=17,
    )
    if endpoint_of(rows) == "strict":
        summary["changed_decomposition"] = check.row_findings(typed(rows))[1]
    return summary


SWITCHED = {"judge_switch": {"from": ROUTE, "to": FALLBACK, "reason": "http_503"}, "provider": FALLBACK}


def score_parameters(responses="runs/generation-a/responses.jsonl", **changes):
    parameters = {"split": "dev", "judge": JUDGE, "judge_provider": ROUTE, "judge_fallback": FALLBACK}
    parameters.update(judge_switch=None, provider=ROUTE, max_calls=3000, responses=responses)
    return {**parameters, **changes}


def write_score(runs, name, rows, *, audit=(), summary=None, **parameters):
    folder = runs / name
    (folder / "journals").mkdir(parents=True)
    write_lines(folder / "scores.jsonl", rows)
    write_table(folder / "scores.tsv", rows)
    write_lines(folder / "response_audit.jsonl", audit)
    summary = own_summary(rows, audit) if summary is None else summary
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for decoy in ("raw.jsonl", "inspected_images.json", "journals/00000000.jsonl"):
        (folder / decoy).write_text(json.dumps({"private": CANARY}) + "\n", encoding="utf-8")
    if any(row["judge_group"] == FALLBACK for row in rows):
        parameters = {**SWITCHED, **parameters}
    seal(folder, "score", score_parameters(**parameters))
    return folder


def own_comparison(baseline, candidate, ratings=None, switches=(None, None)):
    pairs = check.pair_rows(typed(baseline), typed(candidate))
    summary = check.comparison(pairs, ROUTE)
    complete = not any(row["judge_errors"] for row in baseline + candidate)
    if ratings is not None:
        rated = [dict(entry) for entry in ratings]
        for entry in rated:
            entry["preference"] = None if entry["preference"] is None else F(entry["preference"])
        summary["skills"] = check.skill_summary(pairs, rated, True)
        summary["preference_route_sensitivity"] = check.by_route(
            [entry for entry in rated if entry["answerable"]], ROUTE, "preference"
        )
        complete = complete and not any(
            (entry["reason"] or "").startswith("judge_error/") for entry in rated
        )
    summary.update(
        arm_judge_switches=dict(zip(("baseline", "candidate"), switches, strict=True)),
        complete_judgments=complete,
        human_calibration="pending",
    )
    return pairs, check.plain(summary)


def write_compare(runs, name, baseline, candidate, *, ratings=None, summary=None):
    """A comparison of two written score runs, given as (folder, rows)."""
    folder = runs / name
    folder.mkdir(parents=True)
    switches = [
        json.loads((arm / "manifest.json").read_text(encoding="utf-8"))["parameters"]["judge_switch"]
        for arm, _ in (baseline, candidate)
    ]
    pairs, computed = own_comparison(baseline[1], candidate[1], ratings, switches)
    field = endpoint_of(baseline[1])
    deltas = [
        {
            **{key: x[key] for key in ("question_id", "family_id", "audience", "answerable")},
            "baseline_route": x["judge_group"],
            "candidate_route": y["judge_group"],
            "baseline": x[field],
            "candidate": y[field],
            "delta": int(y[field]) - int(x[field]),
        }
        for x, y in pairs
    ]
    write_lines(folder / "deltas.jsonl", deltas)
    write_lines(folder / "raw.jsonl", [{"private": CANARY}])
    if ratings is not None:
        write_lines(folder / "preferences.jsonl", [check.plain(entry) for entry in ratings])
    (folder / "summary.json").write_text(json.dumps(summary or computed, indent=2), encoding="utf-8")
    inputs = {
        f"runs/{arm.name}/{file}": digest(arm / file)
        for arm, _ in (baseline, candidate)
        for file in ("manifest.json", "scores.jsonl", "summary.json")
    }
    parameters = {
        "baseline": baseline[0].name,
        "candidate": candidate[0].name,
        "skills": ratings is not None,
    }
    parameters.update(split="dev", judge_provider=ROUTE, judge_fallback=FALLBACK, judge_switch=None)
    seal(folder, "compare", parameters, inputs)
    return folder


def edit_json(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def edit_rows(folder, change, files=("scores.jsonl", "scores.tsv")):
    rows = [json.loads(line) for line in (folder / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    change(rows)
    if "scores.jsonl" in files:
        write_lines(folder / "scores.jsonl", rows)
    if "scores.tsv" in files:
        write_table(folder / "scores.tsv", rows)


@pytest.fixture
def runs(tmp_path):
    folder = tmp_path / "runs"
    folder.mkdir()
    return folder


def test_score_run_agrees_and_shows_no_text(runs, monkeypatch):
    rows = fictional(1, 2)
    folder = write_score(runs, "eval-score-a", rows)
    opened = []
    original = io.open

    def spy(file, *args, **kwargs):
        opened.append(Path(str(file)).name)
        return original(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", spy)
    report = check.score_report(check.load_score(folder), expect_questions=72)
    monkeypatch.undo()
    assert set(opened) == {
        "manifest.json",
        "summary.json",
        "scores.tsv",
        "scores.jsonl",
        "response_audit.jsonl",
    }
    assert report["verdict"] == "agreement" and report["deviations"] == []
    assert report["checked"]["rows"] == 72 and report["checked"]["summary_values"] > 120
    assert report["counts"]["questions"] == 72 == report["counts"]["answerable"] + report["counts"]["gaps"]
    assert report["schema"] == "P5-v2" and report["endpoint"] == "correct"
    assert report["counts"]["correct"] == sum(row["correct"] for row in rows)
    assert report["counts"]["failed_only_by_decomposition"] == 0
    assert report["primary"]["correct"]["descriptive_only"] is False
    for text in (check.render(report), json.dumps(check.plain(report))):
        assert CANARY not in text and "FICTIONAL" not in text
    assert "Verdict: AGREEMENT (0 deviations)" in check.render(report)

    opened.clear()
    monkeypatch.setattr(io, "open", spy)
    tabular = check.score_report(check.load_score(folder, tabular_only=True))
    monkeypatch.undo()
    assert set(opened) == {"manifest.json", "summary.json", "scores.tsv", "response_audit.jsonl"}
    assert tabular["verdict"] == "agreement" and "scores.jsonl was not opened" in " ".join(tabular["notes"])
    assert tabular["primary"] == report["primary"] and tabular["counts"] == report["counts"]


def test_p5_v1_score_run_agrees_under_its_own_schema(runs):
    rows = fictional(1, 2, schema="v1")
    folder = write_score(runs, "eval-score-v1", rows)
    report = check.score_report(check.load_score(folder), expect_questions=72)
    assert report["verdict"] == "agreement", report["deviations"]
    assert (report["schema"], report["endpoint"]) == ("P5-v1", "strict")
    assert report["counts"]["strict"] == sum(row["strict"] for row in rows)
    assert report["counts"]["failed_only_by_decomposition"] == sum(
        row["content_result"] is not None and not row["content_result"]["faithful_atoms"] for row in rows
    )
    assert "Strict success, all questions" in check.render(report)
    assert any("P5-v1 columns" in note for note in report["notes"])


def test_schema_must_match_the_recorded_rescore_and_the_json_lines(runs):
    v1 = write_score(runs, "eval-score-v1", fictional(1, 2, schema="v1"), rescore_protocol="P5-v2")
    with pytest.raises(check.Rejected, match="rescore_protocol P5-v2 but scores.tsv has the P5-v1"):
        check.load_score(v1)
    v2 = write_score(runs, "eval-score-v2", fictional(1, 2), rescore_protocol="P5-v2")
    report = check.score_report(check.load_score(v2))
    assert report["verdict"] == "agreement"
    assert any("Offline P5-v2 rescore" in note for note in report["notes"])
    edit_rows(v2, lambda rows: rows[0].update(strict=False), files=("scores.jsonl",))
    reseal(v2)
    with pytest.raises(check.Rejected, match="scores.jsonl carries fields of another schema"):
        check.load_score(v2)
    assert check.score_report(check.load_score(v2, tabular_only=True))["verdict"] == "agreement"


def set_path(*path, value):
    def apply(data):
        for key in path[:-1]:
            data = data[key]
        data[path[-1]] = value

    return apply


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            set_path("correct", "estimate", value=0.9),
            "summary.json.correct.estimate: reported 0.9, recomputed",
        ),
        (set_path("correct_count", value=1), "summary.json.correct_count: reported 1, recomputed"),
        (set_path("correct", "n", value=71), "summary.json.correct.n: reported 71, recomputed 72"),
        (set_path("correct", "families", value=3), "summary.json.correct.families: reported 3"),
        (set_path("correct", "descriptive_only", value=True), "summary.json.correct.descriptive_only"),
        (set_path("correct_answerable", "ci95", value=None), "summary.json.correct_answerable.ci95"),
        (set_path("correct_abstention", "denominator", value=99), "correct_abstention.denominator"),
        (set_path("error_counts", "format", value=0), "summary.json.error_counts.format: reported 0"),
        (set_path("decision_counts", "invented", value=2), "decision_counts.invented: reported but not"),
        (set_path("judge_error_questions", value=0), "summary.json.judge_error_questions"),
        (set_path("complete_judgments", value=True), "summary.json.complete_judgments: reported true"),
        (set_path("elapsed_seconds", "p95", value=1.0), "summary.json.elapsed_seconds.p95"),
        (
            set_path("answerable_by_audience", "patient", "correct", "estimate", value=0.5),
            "patient.correct",
        ),
        (set_path("route_sensitivity", "excluding_fallback", "questions", value=1), "excluding_fallback"),
        (set_path("generator", value="lfm3"), "summary.json.generator: reported lfm3, recomputed qwen4"),
        (set_path("response_audit_entries", value=4), "summary.json.response_audit_entries"),
        (set_path("correct", "estimate", value=CANARY), "reported <withheld>, recomputed"),
        (lambda data: data.pop("correct_answerable"), "correct_answerable: reported nothing, recomputed"),
    ],
)
def test_changed_summaries_are_reported_as_deviations(runs, change, message):
    folder = write_score(runs, "eval-score-a", fictional(1, 2))
    edit_json(folder / "summary.json", change)
    reseal(folder)
    report = check.score_report(check.load_score(folder))
    assert report["verdict"] == "deviations"
    assert any(message in text for text in report["deviations"]), report["deviations"]
    assert CANARY not in check.render(report)


def test_interval_bounds_are_compared_to_nine_digits(runs):
    folder = write_score(runs, "eval-score-a", fictional(1, 2))
    low = json.loads((folder / "summary.json").read_text())["correct"]["ci95"][0]
    edit_json(folder / "summary.json", set_path("correct", "ci95", 0, value=low * (1 + 1e-13)))
    reseal(folder)
    assert check.score_report(check.load_score(folder))["verdict"] == "agreement"
    edit_json(folder / "summary.json", set_path("correct", "ci95", 0, value=low + 1e-6))
    reseal(folder)
    report = check.score_report(check.load_score(folder))
    assert [text.split(":")[0] for text in report["deviations"]] == ["summary.json.correct.ci95[0]"]


def test_changed_rows_are_rejected_or_reported(runs):
    folder = write_score(runs, "eval-score-a", fictional(1, 2))

    def flip(rows):
        first = next(row for row in rows if row["answerable"] and row["content_pass"] is False)
        first["correct"] = True

    edit_rows(folder, flip, files=("scores.tsv",))
    with pytest.raises(check.Rejected, match="scores.tsv is missing or was changed after the run"):
        check.load_score(folder)
    reseal(folder)
    report = check.score_report(check.load_score(folder))
    assert any(
        "scores.tsv and scores.jsonl differ in correct: 1 questions" in t for t in report["deviations"]
    )
    edit_rows(folder, flip)
    reseal(folder)
    report = check.score_report(check.load_score(folder))
    assert any(
        "correct differs from a correct decision with every criterion met" in t
        for t in report["deviations"]
    )
    assert any(t.startswith("summary.json.correct.estimate") for t in report["deviations"])
    assert any(t.startswith("summary.json.correct_count") for t in report["deviations"])

    # Without the JSON lines the table alone carries the check, and the changed JSON lines stay unopened.
    other = write_score(runs, "eval-score-b", fictional(1, 2))
    (other / "scores.jsonl").write_text(CANARY, encoding="utf-8")
    with pytest.raises(check.Rejected, match="scores.jsonl is missing or was changed"):
        check.load_score(other)
    assert check.score_report(check.load_score(other, tabular_only=True))["verdict"] == "agreement"


def test_counts_outside_the_rows_are_checked(runs):
    rows = fictional(1, 2)
    folder = write_score(runs, "eval-score-a", rows)
    report = check.score_report(check.load_score(folder), expect_questions=80)
    assert report["deviations"] == ["rows: 72 questions scored, 80 expected"]

    v1 = write_score(runs, "eval-score-v1", fictional(1, 2, schema="v1"))
    edit_json(v1 / "summary.json", set_path("changed_decomposition", value=0))
    reseal(v1)
    report = check.score_report(check.load_score(v1))
    assert (
        len(report["deviations"]) == 1
        and "more than changed_decomposition = 0 can explain" in report["deviations"][0]
    )

    duplicated = [dict(row) for row in rows]
    duplicated[5] = item("q005", duplicated[5]["family_id"], duplicated[5]["audience"], True, "duplicate")
    audit = [
        {"question_id": "q005", "reason": "duplicate", "count": 2},
        {"line": 9, "reason": "unattributable_row"},
    ]
    folder = write_score(runs, "eval-score-b", duplicated, audit=audit)
    report = check.score_report(check.load_score(folder))
    assert report["verdict"] == "agreement" and report["counts"]["technical_failures"]["duplicate"] == 1
    write_lines(folder / "response_audit.jsonl", audit[1:] * 2)
    reseal(folder)
    report = check.score_report(check.load_score(folder))
    assert report["deviations"] == [
        "response_audit.jsonl: duplicate entries differ from the duplicate rows"
    ]


def test_judge_routes_must_be_registered(runs):
    rows = fictional(1, 2)
    assert any(row["judge_group"] == FALLBACK for row in rows)
    folder = write_score(runs, "eval-score-a", rows, judge_switch=None)
    report = check.score_report(check.load_score(folder))
    assert len(report["deviations"]) == 1
    assert report["deviations"][0].startswith("rows: judge route outside the recorded registration: ")
    folder = write_score(runs, "eval-score-b", rows)
    assert check.score_report(check.load_score(folder))["verdict"] == "agreement"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"abort": "TransportInterrupted"}, "did not finish"),
        ({"finished": None}, "did not finish"),
        ({"seed": 1}, "Seed differs from P5"),
    ],
)
def test_unfinished_or_foreign_runs_are_rejected(runs, change, message):
    folder = write_score(runs, "eval-score-a", fictional(1, 2))
    reseal(folder, **change)
    with pytest.raises(check.Rejected, match=message):
        check.load_score(folder)


def test_run_identity_kind_and_registered_constants_are_required(runs):
    folder = write_score(runs, "eval-score-a", fictional(1, 2))
    moved = runs / "eval-score-moved"
    shutil.copytree(folder, moved)
    with pytest.raises(check.Rejected, match="Run identity differs from its folder"):
        check.load_score(moved)
    edit_json(folder / "manifest.json", set_path("kind", value="replay"))
    with pytest.raises(check.Rejected, match="is not a score run. Pass the original run"):
        check.load_score(folder)
    for key, value in (
        ("bootstrap_replicates", 1000),
        ("minimum_families", 2),
        ("noninferiority_margin", 0.1),
    ):
        other = write_score(runs, f"eval-score-{key}", fictional(1, 2), judge={**JUDGE, key: value})
        with pytest.raises(check.Rejected, match="differ from P5"):
            check.load_score(other)
    with pytest.raises(check.Rejected, match="No finished run"):
        check.load_score(runs / "absent")
    (folder / "scores.tsv").unlink()
    edit_json(folder / "manifest.json", set_path("kind", value="score"))
    with pytest.raises(check.Rejected, match="scores.tsv is missing"):
        check.load_score(folder)


def arms(runs, seeds=(2, 3)):
    first, second = (fictional(1, seed) for seed in seeds)
    return (
        (write_score(runs, "eval-score-a", first, responses="runs/generation-a/responses.jsonl"), first),
        (write_score(runs, "eval-score-b", second, responses="runs/generation-b/responses.jsonl"), second),
    )


def test_comparison_agrees_and_reports_changes(runs):
    baseline, candidate = arms(runs)
    folder = write_compare(runs, "eval-compare-a", baseline, candidate)
    report = check.check_compare(folder)
    assert report["verdict"] == "agreement" and report["deviations"] == []
    assert report["schema"] == "P5-v2" and report["endpoint"] == "correct"
    assert (report["baseline"], report["candidate"], report["skills"]) == (
        "eval-score-a",
        "eval-score-b",
        False,
    )
    assert report["counts"]["pairs"] == 72 and report["checked"]["summary_values"] > 100
    assert report["counts"]["improved"] - report["counts"]["worsened"] == (
        report["counts"]["candidate_correct"] - report["counts"]["baseline_correct"]
    )
    assert report["primary"]["correct_delta"]["ci95"][0] < report["primary"]["correct_delta"]["estimate"]
    text = check.render(report)
    assert "Paired difference, all" in text and CANARY not in text
    assert check.check_compare(folder, tabular_only=True)["verdict"] == "agreement"
    assert check.check_compare(folder, baseline[0], candidate[0])["verdict"] == "agreement"

    edit_json(folder / "summary.json", set_path("correct_delta", "ci95", 1, value=0.75))
    edit_json(folder / "summary.json", set_path("answerable", "improved", value=0))
    edit_json(folder / "summary.json", set_path("missing_latency_pairs", value=0))
    edit_json(folder / "summary.json", set_path("arm_judge_switches", "baseline", value={"to": "x"}))
    lines = (folder / "deltas.jsonl").read_text(encoding="utf-8").splitlines()
    changed = json.loads(lines[3])
    changed["delta"] = 5
    (folder / "deltas.jsonl").write_text("\n".join([*lines[:3], json.dumps(changed), *lines[4:]]) + "\n")
    reseal(folder)
    report = check.check_compare(folder)
    found = sorted(text.split(":")[0] for text in report["deviations"])
    assert found == [
        "deltas.jsonl",
        "summary.json.answerable.improved",
        "summary.json.arm_judge_switches",
        "summary.json.correct_delta.ci95[1]",
        "summary.json.missing_latency_pairs",
    ]
    assert "deltas.jsonl: rows differ from the matched arms: 1 questions (q003)" in report["deviations"]


def test_comparison_is_bound_to_its_two_score_runs(runs):
    baseline, candidate = arms(runs)
    folder = write_compare(runs, "eval-compare-a", baseline, candidate)
    with pytest.raises(check.Rejected, match="baseline is not the score run named by the comparison"):
        check.check_compare(folder, candidate[0], baseline[0])
    edit_json(candidate[0] / "summary.json", set_path("human_calibration", value="done"))
    reseal(candidate[0])
    with pytest.raises(check.Rejected, match="candidate manifest.json is not bound by the comparison"):
        check.check_compare(folder)
    other = write_score(runs, "eval-score-c", fictional(9, 3))
    unpaired = write_compare(runs, "eval-compare-b", baseline, (other, fictional(1, 3)))
    with pytest.raises(check.Rejected, match="family, audience or answerability|different questions"):
        check.check_compare(unpaired)
    with pytest.raises(check.Rejected, match="is not a compare run"):
        check.check_compare(baseline[0])


def test_comparison_accepts_a_summary_bound_through_the_arm_manifest(runs):
    """The offline P5-v2 rescore lists the arm manifests and score rows, not the arm summaries."""
    baseline, candidate = arms(runs)
    folder = write_compare(runs, "eval-compare-a", baseline, candidate)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    inputs = {k: v for k, v in manifest["inputs_sha256"].items() if not k.endswith("summary.json")}
    reseal(folder, inputs_sha256=inputs)
    edit_json(folder / "manifest.json", set_path("inputs_sha256", value=inputs))
    report = check.check_compare(folder)
    assert report["verdict"] == "agreement", report["deviations"]
    assert any("bound through the arm manifest only" in note for note in report["notes"])
    inputs.pop(next(k for k in inputs if k.endswith("eval-score-a/manifest.json")))
    edit_json(folder / "manifest.json", set_path("inputs_sha256", value=inputs))
    with pytest.raises(check.Rejected, match="baseline manifest.json is not bound"):
        check.check_compare(folder)


def test_comparison_of_a_p5_v1_and_a_p5_v2_arm_is_rejected(runs):
    first = write_score(runs, "eval-score-a", fictional(1, 2, schema="v1"))
    rows = fictional(1, 3)
    second = write_score(runs, "eval-score-b", rows, responses="runs/generation-b/responses.jsonl")
    pairs_rows = (first, fictional(1, 2, schema="v1")), (second, rows)
    with pytest.raises(check.Rejected, match="mixed"):
        write_compare(runs, "eval-compare-a", *pairs_rows)


def writing_runs(runs, families=24):
    without, with_skill, ratings = [], [], []
    draw = Random(5)
    for i in range(families * 2):
        audience = "expert" if i % 2 else "patient"
        answerable = i % 9 != 0
        before = draw.choice(("success", "success", "content", "abstained", "format"))
        after = before if draw.random() < 0.7 else draw.choice(("success", "content"))
        if not answerable:
            before = after = "abstained"
        family = f"fam-{i // 2:02d}"  # One patient and one expert question per family.
        x = item(f"q{i:02d}", family, audience, answerable, before)
        y = item(f"q{i:02d}", family, audience, answerable, after, skill_correct=i % 5 != 0)
        without.append(x)
        with_skill.append(y)
    for x, y in check.pair_rows(typed(without), typed(with_skill)):
        routing = "correct" if y["skill_correct"] else "wrong"
        if not x["answerable"]:
            entry = rating((x, y), None, "gap", routing=routing)
        elif x["status"] != "answered" or y["status"] != "answered":
            entry = rating((x, y), None, "missing_answer", routing=routing)
        else:
            value = draw.choice((1.0, 1.0, 0.5, 0.0, None))
            entry = rating((x, y), value, None if value is not None else "unassessable", routing=routing)
        ratings.append(entry)
    first = write_score(
        runs, "eval-score-without", without, responses="runs/render-without/responses.jsonl"
    )
    second = write_score(runs, "eval-score-with", with_skill, responses="runs/render-with/responses.jsonl")
    return (first, without), (second, with_skill), ratings


def test_writing_comparison_agrees_and_reports_changes(runs):
    baseline, candidate, ratings = writing_runs(runs)
    folder = write_compare(runs, "eval-compare-skills", baseline, candidate, ratings=ratings)
    report = check.check_compare(folder)
    assert report["verdict"] == "agreement", report["deviations"]
    assert report["skills"] is True and set(report["writing"]) == {"all", "expert", "patient"}
    rated = sum(entry["preference"] is not None and entry["answerable"] for entry in ratings)
    assert report["writing"]["all"]["rated"] == rated
    assert report["writing"]["expert"]["delta"]["families"] == sum(
        row["audience"] == "expert" and row["answerable"] for row in baseline[1]
    )
    text = check.render(report)
    assert (
        "Writing, expert:" in text and CANARY not in text and CANARY not in json.dumps(check.plain(report))
    )
    tabular = check.check_compare(folder, tabular_only=True)
    assert tabular["verdict"] == "agreement" and tabular["writing"] is None
    assert "preferences.jsonl was not opened" in " ".join(tabular["notes"])

    lines = [json.loads(line) for line in (folder / "preferences.jsonl").read_text().splitlines()]
    target = next(entry for entry in lines if entry["preference"] == 1.0)
    target["preference"] = 0.0
    write_lines(folder / "preferences.jsonl", lines)
    with pytest.raises(check.Rejected, match="preferences.jsonl is missing or was changed"):
        check.check_compare(folder)
    reseal(folder)
    report = check.check_compare(folder)
    found = {text.split(":")[0] for text in report["deviations"]}
    assert "summary.json.skills.all.wins" in found and "summary.json.skills.all.losses" in found
    assert "summary.json.skills.all.candidate_preference.estimate" in found

    target.update(preference=None, reason=None)
    gap = next(entry for entry in lines if entry["reason"] == "gap")
    gap.update(preference=1.0, reason=None, skill_correct=not gap["skill_correct"])
    write_lines(folder / "preferences.jsonl", lines)
    reseal(folder)
    problems = [
        text for text in check.check_compare(folder)["deviations"] if text.startswith("preferences: ")
    ]
    assert sorted(text.split(":")[1].strip() for text in problems) == [
        "a rated pair needs equal inputs, an answerable question and two answers",
        "exactly one of preference and reason must be set",
        "reason contradicts inputs, answerability or answer status",
        "skill_correct differs from routing",
    ]


# Selection record and study phase


def scalar(value):
    if value is None or isinstance(value, bool):
        return {None: "null", True: "true", False: "false"}[value]
    if isinstance(value, (int, float)):
        return repr(value)
    if value in ({}, []):
        return "{}" if value == {} else "[]"
    plain = value.replace("-", "").replace("_", "").replace("/", "").replace(".", "").isalnum()
    return value if plain and value[0].isalpha() else "'" + value.replace("'", "''") + "'"


def block(record, indent=0):
    """A fictional selection record in the layout of a plain block dump."""
    lines = []
    for key, value in record.items():
        name = " " * indent + scalar(key)
        if isinstance(value, dict) and value:
            lines += [name + ":", *block(value, indent + 2)]
        elif isinstance(value, list) and value:
            lines += [name + ":", *(" " * indent + "- " + scalar(entry) for entry in value)]
        else:
            lines.append(f"{name}: {scalar(value)}")
    return lines


def recorded_selection(folders, rows):
    """The registered rule in floating point, written without the control."""
    names = check.CANDIDATES
    candidates = {}
    for name in names:
        summary = json.loads((folders[name] / "summary.json").read_text(encoding="utf-8"))
        lower = sum(row["strict"] for row in rows[name])
        uncertain = sum(not row["strict"] and bool(row["judge_errors"]) for row in rows[name])
        candidates[name] = {
            "score_run": f"runs/{folders[name].name}",
            "summary_sha256": digest(folders[name] / "summary.json"),
            "n": len(rows[name]),
            "strict": lower / len(rows[name]),
            "strict_ci95": summary["strict"]["ci95"],
            "strict_count": lower,
            "upper_bound": (lower + uncertain) / len(rows[name]),
            "judge_error_questions": summary["judge_error_questions"],
            "judge_errors": summary["judge_errors"],
            "errors": sum(row["decision_reason"] in check.TECHNICAL for row in rows[name]),
            "audience": {
                audience: {
                    "n": sum(row["audience"] == audience for row in rows[name]),
                    "strict": sum(row["strict"] for row in rows[name] if row["audience"] == audience),
                    "judge_error_questions": sum(
                        bool(row["judge_errors"]) for row in rows[name] if row["audience"] == audience
                    ),
                }
                for audience in ("expert", "patient")
            },
            "config": {"judge_provider": ROUTE, "max_calls": 3000},
        }

    def key(name):
        return candidates[name]["errors"], names.index(name)

    ranked = sorted(names, key=lambda name: (-candidates[name]["strict"], *key(name)))
    invariant = all(
        candidates[a]["strict"] > candidates[b]["upper_bound"]
        or (candidates[a]["strict"] == candidates[b]["upper_bound"] and key(a) < key(b))
        for a, b in itertools.pairwise(ranked)
    )
    return {
        "selected": ranked[0],
        "split": "dev",
        "stage": "s3",
        "rule": "highest pooled strict success; ties: fewer technical failures, then the fixed order",
        "screen_sha256": "0" * 64,
        "decided_by_tie_break": any(
            candidates[name]["strict"] == candidates[ranked[0]]["strict"] for name in ranked[1:]
        ),
        "ranking": ranked,
        "ranking_invariant": invariant,
        "candidates": candidates,
        "selected_utc": "2026-01-01T00:00:00+00:00",
    }


def screening(runs, seeds=(11, 12, 13)):
    rows = {  # The P3 selection reads P5-v1 screen scores.
        name: fictional(1, seed, model=name, schema="v1")
        for name, seed in zip(check.CANDIDATES, seeds, strict=True)
    }
    for values in rows.values():
        for row in values:
            if row["judge_group"] == FALLBACK:
                row["judge_group"] = ROUTE
    folders = {
        name: write_score(
            runs, f"eval-score-{name}", rows[name], responses=f"runs/screen-{name}/responses.jsonl"
        )
        for name in check.CANDIDATES
    }
    return folders, rows


def write_selection(path, folders, rows, change=None):
    record = recorded_selection(folders, rows)
    if change:
        change(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(block(record)) + "\n", encoding="utf-8")
    return record


def test_selection_agrees_with_its_record_and_reports_changes(runs, tmp_path):
    folders, rows = screening(runs)
    selected = tmp_path / "SELECTED.yaml"
    record = write_selection(selected, folders, rows)
    screen = tmp_path / "screen.json"
    screen.write_text(json.dumps({"ids": [row["question_id"] for row in rows["qwen4"]], "runs": CANARY}))
    report = check.check_select(folders, selected, None)
    assert report["verdict"] == "agreement", [item["deviations"] for item in report["items"]]
    assert [entry["check"] for entry in report["items"]] == ["score"] * 3 + ["selection"]
    selection = report["items"][-1]
    assert selection["ranking"] == record["ranking"] and selection["selected"] == record["selected"]
    assert selection["ranking_invariant"] is record["ranking_invariant"]
    assert selection["checked"]["selection_values"] > 50 and len(selection["paired"]) == 3
    first, second = selection["ranking"][:2]
    contrast = selection["paired"][0]
    assert (contrast["candidate"], contrast["baseline"], contrast["n"]) == (first, second, 72)
    difference = selection["candidates"][first]["strict"] - selection["candidates"][second]["strict"]
    assert contrast["estimate"] == difference
    text = check.render(report)
    assert "P5 statistics check · P3 selection" in text and CANARY not in text

    def changed(apply, screen_file=None):
        write_selection(selected, folders, rows, apply)
        return check.check_select(folders, selected, screen_file)["items"][-1]["deviations"]

    assert changed(None, screen) == ["SELECTED.screen_sha256: not the supplied screen"]
    other = next(name for name in check.CANDIDATES if name != record["selected"])
    assert changed(set_path("selected", value=other)) == [
        f"SELECTED.selected: reported {other}, recomputed {record['selected']}"
    ]
    flipped = changed(set_path("ranking_invariant", value=not record["ranking_invariant"]))
    assert len(flipped) == 1 and flipped[0].startswith("SELECTED.ranking_invariant: reported")
    assert changed(set_path("candidates", "lfm3", "upper_bound", value=1.0))[0].startswith(
        "SELECTED.candidates.lfm3.upper_bound: reported 1.0, recomputed"
    )
    assert changed(set_path("candidates", "qwen4", "errors", value=99))[0].startswith(
        "SELECTED.candidates.qwen4.errors: reported 99"
    )
    assert changed(set_path("candidates", "qwen4", "summary_sha256", value="f" * 64)) == [
        "SELECTED.candidates.qwen4.summary_sha256: not this score run"
    ]
    assert changed(set_path("candidates", "qwen4", "audience", "expert", "strict", value=0))[0].startswith(
        "SELECTED.candidates.qwen4.audience.expert.strict"
    )
    screen.write_text(json.dumps({"ids": ["q000"]}))
    assert "The scores do not cover exactly the sealed question list" in changed(None, screen)
    with pytest.raises(check.Rejected, match="exactly one --score"):
        check.check_select({"qwen4": folders["qwen4"]}, None, None)


def copy_as_replay(run):
    replay = run.with_name(run.name.replace("eval-", "eval-replay-"))
    shutil.copytree(run, replay)
    reseal(replay)
    edit_json(replay / "manifest.json", set_path("kind", value="replay"))
    return replay


def write_receipt(area, kind, key, run):
    replay = copy_as_replay(run)
    receipt = {"run_id": run.name, "manifest_sha256": digest(run / "manifest.json")}
    receipt.update(replay=replay.name, replay_sha256=digest(replay / "manifest.json"))
    (area / f"{kind}-{key}.json").write_text(json.dumps(receipt), encoding="utf-8")


def development_phase(root):
    """A fictional registered phase: three arms, one of them reused, and two comparisons."""
    runs = root / "runs"
    runs.mkdir()
    area = root / "build" / "study" / ("a" * 64) / "dev"
    area.mkdir(parents=True)
    arms = {
        "open_s2": {"model": "qwen4", "run_id": "generation-s2"},
        "open_s3": {"model": "qwen4", "run_id": "generation-s3", "reuse_sha256": "b" * 64},
        "open_no_image": {"model": "qwen4", "run_id": "generation-no-image"},
    }
    rows = {key: fictional(1, seed) for key, seed in zip(arms, (21, 22, 23), strict=True)}
    folders = {
        key: write_score(
            runs, f"eval-score-{key}", rows[key], responses=f"runs/{arm['run_id']}/responses.jsonl"
        )
        for key, arm in arms.items()
    }
    comparisons = {
        "open_step3": {"baseline": "open_s2", "candidate": "open_s3", "skills": False},
        "open_images": {"baseline": "open_no_image", "candidate": "open_s3", "skills": False},
    }
    design = {"version": 1, "phase": "dev", "split": "dev", "commit": "c" * 40, "seed": 20261213}
    design.update(judge_provider=ROUTE, judge_fallback=FALLBACK, arms=arms, comparisons=comparisons)
    (area / "design.json").write_text(json.dumps(design), encoding="utf-8")
    for key in ("open_s2", "open_no_image"):
        write_receipt(area, "score", key, folders[key])
    for key, pair in comparisons.items():
        members = [(folders[pair[role]], rows[pair[role]]) for role in ("baseline", "candidate")]
        write_receipt(area, "compare", key, write_compare(runs, f"eval-compare-{key}", *members))
    selected = root / "agent" / "models" / "SELECTED.yaml"
    entry = {
        "score_run": "runs/eval-score-open_s3",
        "summary_sha256": digest(folders["open_s3"] / "summary.json"),
    }
    selected.parent.mkdir(parents=True)
    selected.write_text("\n".join(block({"selected": "qwen4", "candidates": {"qwen4": entry}})) + "\n")
    return area, folders


def close(area):
    receipts = {path.stem: digest(path) for path in sorted(area.glob("*-*.json"))}
    closure = {"phase": "dev", "design_sha256": digest(area / "design.json"), "receipts": receipts}
    (area / "complete.json").write_text(json.dumps(closure), encoding="utf-8")


def test_phase_pass_follows_the_receipts(tmp_path):
    area, _ = development_phase(tmp_path)
    close(area)
    report = check.check_phase(area, None, None)
    assert report["verdict"] == "agreement", [entry["deviations"] for entry in report["items"]]
    assert report["closed"] is True and report["pending"] == [] and report["phase"] == "dev"
    assert [entry.get("arm") or entry["comparison"] for entry in report["items"]] == [
        "open_s2",
        "open_s3",
        "open_no_image",
        "open_step3",
        "open_images",
    ]
    assert "P5 statistics check · phase dev" in check.render(report)
    assert check.check_phase(area, None, None, tabular_only=True)["verdict"] == "agreement"

    (area / "complete.json").unlink()
    (area / "compare-open_images.json").unlink()
    (area / "score-open_s2.json").unlink()
    report = check.check_phase(area, None, None)
    assert report["verdict"] == "incomplete" and report["closed"] is False
    assert report["pending"] == ["score open_s2", "compare open_step3", "compare open_images"]
    assert [entry["arm"] for entry in report["items"]] == ["open_s3", "open_no_image"]


def test_phase_pass_rejects_changed_receipts_runs_and_designs(tmp_path):
    area, folders = development_phase(tmp_path)
    close(area)
    receipt = area / "score-open_s2.json"
    original = receipt.read_text()
    edit_json(receipt, set_path("replay_sha256", value="0" * 64))
    with pytest.raises(check.Rejected, match="Receipt score-open_s2 changed after closure"):
        check.check_phase(area, None, None)
    (area / "complete.json").unlink()
    with pytest.raises(
        check.Rejected, match="score open_s2: the run or its replay changed after the receipt"
    ):
        check.check_phase(area, None, None)
    receipt.write_text(original)

    replay = folders["open_s2"].with_name("eval-replay-score-open_s2")
    edit_json(replay / "summary.json", set_path("correct_count", value=0))
    with pytest.raises(check.Rejected, match="score open_s2: the replayed summary differs"):
        check.check_phase(area, None, None)
    shutil.copy(folders["open_s2"] / "summary.json", replay / "summary.json")

    edit_json(area / "design.json", set_path("arms", "open_s2", "run_id", value="generation-other"))
    with pytest.raises(check.Rejected, match="score open_s2: split, responses or judge registration"):
        check.check_phase(area, None, None)
    edit_json(area / "design.json", set_path("arms", "open_s2", "run_id", value="generation-s2"))
    edit_json(area / "design.json", set_path("comparisons", "open_images", "skills", value=True))
    with pytest.raises(check.Rejected, match="compare open_images: skills flag differs from the design"):
        check.check_phase(area, None, None)
    edit_json(area / "design.json", set_path("comparisons", "open_images", "skills", value=False))
    edit_json(area / "design.json", set_path("commit", value="d" * 40))
    with pytest.raises(check.Rejected, match="score open_s2: another commit"):
        check.check_phase(area, None, None)
    edit_json(area / "design.json", set_path("commit", value="c" * 40))

    selected = tmp_path / "agent" / "models" / "SELECTED.yaml"
    selected.write_text(selected.read_text().replace("summary_sha256: ", "summary_sha256: 0"))
    with pytest.raises(check.Rejected, match="score open_s3: the screening score changed"):
        check.check_phase(area, None, None)
    selected.unlink()
    with pytest.raises(check.Rejected, match="open_s3 reuses the screening score"):
        check.check_phase(area, None, None)
    with pytest.raises(check.Rejected, match="Phase and folder differ"):
        check.check_phase(shutil.copytree(area, area.with_name("test")), None, None)


def test_screen_phase_includes_the_selection(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    folders, rows = screening(runs)
    area = tmp_path / "build" / "study" / ("a" * 64) / "screen"
    area.mkdir(parents=True)
    arms = {name: {"model": name, "run_id": f"screen-{name}"} for name in check.CANDIDATES}
    design = {"phase": "screen", "split": "dev", "commit": "c" * 40, "seed": 20261213, "arms": arms}
    design.update(judge_provider=ROUTE, judge_fallback=FALLBACK, comparisons={})
    (area / "design.json").write_text(json.dumps(design), encoding="utf-8")
    for name in check.CANDIDATES[:2]:
        write_receipt(area, "score", name, folders[name])
    report = check.check_phase(area, None, None)
    assert report["verdict"] == "incomplete" and report["pending"] == ["score lfm3"]
    assert [entry["check"] for entry in report["items"]] == ["score", "score"]
    write_receipt(area, "score", "lfm3", folders["lfm3"])
    (area / "screen.json").write_text(json.dumps({"ids": [row["question_id"] for row in rows["qwen4"]]}))
    report = check.check_phase(area, None, None)
    assert report["verdict"] == "agreement" and report["items"][-1]["check"] == "selection"
    assert "No selection record was supplied" in " ".join(report["items"][-1]["notes"])
    record = write_selection(tmp_path / "agent/models/SELECTED.yaml", folders, rows)
    edit_json(area / "screen.json", lambda data: data["ids"].pop())
    report = check.check_phase(area, None, None)
    assert report["verdict"] == "deviations" and report["items"][-1]["selected"] == record["selected"]
    assert sorted(report["items"][-1]["deviations"]) == [
        "SELECTED.screen_sha256: not the supplied screen",
        "The scores do not cover exactly the sealed question list",
    ]


def test_arms_of_a_phase_must_share_one_question_list(tmp_path):
    area, folders = development_phase(tmp_path)
    other = fictional(1, 23)
    other[0]["family_id"] = "fam-moved"
    shutil.rmtree(folders["open_no_image"])
    shutil.rmtree(folders["open_no_image"].with_name("eval-replay-score-open_no_image"))
    run = write_score(
        tmp_path / "runs",
        "eval-score-open_no_image",
        other,
        responses="runs/generation-no-image/responses.jsonl",
    )
    write_receipt(area, "score", "open_no_image", run)
    (area / "compare-open_images.json").unlink()
    report = check.check_phase(area, None, None)
    moved = next(entry for entry in report["items"] if entry.get("arm") == "open_no_image")
    assert moved["deviations"] == [
        "rows: questions, families, audiences or answerability differ from the first arm"
    ]
    assert report["verdict"] == "deviations"


def test_command_line_uses_relative_paths_and_exit_codes(tmp_path):
    area, _ = development_phase(tmp_path)

    def call(*arguments):
        command = [sys.executable, "-B", str(SCRIPT), *arguments]
        return subprocess.run(
            command, check=False, cwd=tmp_path, capture_output=True, text=True, timeout=300
        )

    agreed = call("score", "runs/eval-score-open_s2", "--expect-questions", "72")
    assert agreed.returncode == 0 and agreed.stderr == ""
    assert "Verdict: AGREEMENT (0 deviations)" in agreed.stdout and "Not verifiable: 7" in agreed.stdout
    assert "scores.jsonl was not opened" in agreed.stdout
    complete = call("score", "runs/eval-score-open_s2", "--json-rows")
    assert complete.returncode == 0 and "scores.jsonl was not opened" not in complete.stdout
    as_json = json.loads(call("score", "runs/eval-score-open_s2", "--json").stdout)
    assert as_json["verdict"] == "agreement" and isinstance(
        as_json["primary"]["correct"]["estimate"], float
    )
    compared = call("compare", "runs/eval-compare-open_step3")
    assert (
        compared.returncode == 0
        and "Candidate eval-score-open_s3 minus baseline eval-score-open_s2" in compared.stdout
    )
    phase = call("phase", "build/study/" + "a" * 64 + "/dev")
    assert phase.returncode == 0 and "Verdict: AGREEMENT (0 deviations in 5 checks)" in phase.stdout
    (area / "compare-open_images.json").unlink()
    pending = call("phase", "build/study/" + "a" * 64 + "/dev", "--json")
    assert pending.returncode == 3 and json.loads(pending.stdout)["pending"] == ["compare open_images"]

    deviating = call("score", "runs/eval-score-open_s2", "--expect-questions", "70")
    assert deviating.returncode == 1 and "rows: 72 questions scored, 70 expected" in deviating.stdout
    refused = call("score", "runs/eval-replay-score-open_s2")
    assert refused.returncode == 2 and refused.stdout == ""
    assert refused.stderr.startswith("REJECTED: eval-replay-score-open_s2 is not a score run")
    missing = call("select", "--score", "qwen4=runs/eval-score-open_s2")
    assert missing.returncode == 2 and missing.stderr.startswith(
        "REJECTED: Give --score NAME=RUN three times"
    )
    for output in (agreed, compared, phase, pending, deviating, refused):
        assert CANARY not in output.stdout + output.stderr
    assert not list(tmp_path.rglob("__pycache__"))


def test_a_defect_of_the_check_gives_no_verdict(runs, monkeypatch, capsys):
    folder = write_score(runs, "eval-score-a", fictional(1, 2))
    assert check.main(["score", str(folder)]) == 0
    capsys.readouterr()

    def broken(*_):
        raise KeyError(CANARY)

    monkeypatch.setattr(check, "score_report", broken)
    assert check.main(["score", str(folder)]) == 2
    output = capsys.readouterr()
    assert output.out == "" and output.err.startswith("REJECTED: unexpected KeyError at line ")
    assert CANARY not in output.err
