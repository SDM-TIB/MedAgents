"""Fictional checks of the independent P5 v2 level control.

No run, question, reference, response or image is read. The evaluator appears only in this test file,
where it scores invented answers with a scripted judge double and writes the two reference files.
Every free text carries the marker ZEBRA so that a report can be searched for leaked prose.
The expected outcomes in CASES restate protocols/P5-v2.md, not the evaluator.
"""

import copy
import importlib.util
import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
ROOT = next(folder for folder in HERE.parents if (folder / "eval" / "score.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import score
from eval.judge import JudgeFailure

SPEC = importlib.util.spec_from_file_location("p5_level_check", HERE.parents[1] / "infra/p5_level_check.py")
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)

TEXT = "ZEBRA invented wording"
KNOWN = ("page-a", "page-b")


class Pages:
    """Catalogue double with two invented pages. No file is opened."""

    catalogue = dict.fromkeys(KNOWN)

    def load(self, page):
        return {"page_id": page, "width_px": 1237, "height_px": 1751, "mime": "image/png"}, b"invented"


class Judge:
    """Scripted double for the P5 v2 judge tasks. A string in the plan is the failure code of that kind."""

    def __init__(self, plan):
        self.plan, self.calls = plan, []

    def __call__(self, kind, instruction, data, schema, images=()):
        call = {"local_task": len(self.calls), "kind": kind, "provider": "double", "error": None}
        self.calls.append(call)
        planned = self.plan.get(kind, {})
        if isinstance(planned, str):
            call["error"] = planned
            raise JudgeFailure(planned)
        if kind == "abstention":
            return {"genuine": planned.get("genuine", True), "reason": TEXT}
        if kind == "content":
            verdicts = planned.get("verdicts", ["met"] * len(data["criteria"]))
            return {
                "criteria": {f"K{n}": {"verdict": v, "reason": TEXT} for n, v in enumerate(verdicts, 1)},
                "reason": TEXT,
            }
        assert kind == "audience", kind  # P5 v2 has no atomize or evidence task.
        ratings = {key: planned.get(key, True) for key in ("language", "clarity", "framing")}
        return {**ratings, "reason": TEXT}


def claim(*pages):
    return {"text": TEXT, "pages": list(pages)}


def answered(*claims, **extra):
    return {"model": "qwen4", "status": "answered", "claims": list(claims or [claim("page-a")]), **extra}


ABSTAIN = {"model": "qwen4", "status": "insufficient", "claims": []}
EXPLAINED = {**ABSTAIN, "answer": TEXT}
# name: (answerable, response, judge plan, expected decision_reason, expected correct)
# The expectations restate protocols/P5-v2.md section 2: content_pass iff every criterion is met,
# correct = decision on a gap and decision and content_pass on an answerable question.
CASES = {
    "pass": (True, answered(claim("page-a"), claim("page-a", "page-b")), {}, "correct", True),
    "criterion-missing": (
        True,
        answered(),
        {"content": {"verdicts": ["met", "missing"]}},
        "correct",
        False,
    ),
    "criterion-wrong": (True, answered(), {"content": {"verdicts": ["wrong", "met"]}}, "correct", False),
    "criterion-uncertain": (
        True,
        answered(),
        {"content": {"verdicts": ["met", "uncertain"]}},
        "correct",
        False,
    ),
    # Citations no longer gate correctness in P5 v2: unknown, uncited or unseen pages leave it to content.
    "unknown-page": (True, answered(claim("page-x")), {}, "correct", True),
    "uncited": (True, answered(claim()), {}, "correct", True),
    "unseen": (True, answered(pages_unseen=["page-a"]), {}, "correct", True),
    "poor-style": (True, answered(), {"audience": {"clarity": False}}, "correct", True),
    "no-content": (True, answered(), {"content": "malformed_json"}, "correct", False),
    "no-audience": (True, answered(), {"audience": "http_429"}, "correct", True),
    "abstained": (True, ABSTAIN, {}, "unnecessary_abstention", False),
    "hidden-answer": (True, EXPLAINED, {"abstention": {"genuine": False}}, "invalid_abstention", False),
    "unverified": (True, EXPLAINED, {"abstention": "http_500"}, "unverified_abstention", False),
    "gap": (False, ABSTAIN, {}, "correct", True),
    "gap-explained": (False, EXPLAINED, {}, "correct", True),
    "gap-hidden-answer": (False, EXPLAINED, {"abstention": {"genuine": False}}, "gap_answer", False),
    "gap-unverified": (False, EXPLAINED, {"abstention": "http_500"}, "unverified_abstention", False),
    "gap-answered": (False, answered(), {}, "gap_answer", False),
    "missing": (True, {"_failure": "missing"}, {}, "missing", False),
    "duplicate": (False, {"_failure": "duplicate"}, {}, "duplicate", False),
    "timeout": (True, {"model": "qwen4", "status": "error", "error_type": "timeout"}, {}, "abort", False),
    "crash": (False, {"model": "qwen4", "status": "error", "error_type": "other"}, {}, "error", False),
    "no-claims": (True, {"model": "qwen4", "status": "answered", "claims": []}, {}, "format", False),
    "breach": (True, answered(foreign_tool_calls=1), {}, "protocol_breach", False),
}


def scored():
    """The fictional cases as the evaluator scores them, with the fields its worker pool adds."""
    rows = []
    for number, (name, (answerable, response, plan, _, _)) in enumerate(CASES.items()):
        question = {
            "question_id": name,
            "family_id": f"family-{number % 5}",
            "audience": ("expert", "patient")[number % 2],
            "answerable": answerable,
            "question": TEXT,
            "criteria": [f"{TEXT} 1", f"{TEXT} 2"] if answerable else [],
            "reference": TEXT,
        }
        judge = Judge(plan)
        row = score.evaluate(question, {**response, "elapsed_seconds": number + 0.25}, Pages(), judge)
        row.update(judge_assignments=judge.calls, judge_group="double" if judge.calls else "no_judge")
        rows.append(row)
    return json.loads(json.dumps(rows))


@pytest.fixture(scope="module")
def reference():
    return scored()


def run(tmp_path, rows, capsys, *flags):
    """Write both score files with the evaluator and return exit status, report and printed text."""
    folder = tmp_path / "run"
    if rows is not None:
        folder.mkdir()
        score.save_scores(folder, rows)
    status = check.main([str(folder), "--json", *flags])
    printed = capsys.readouterr()
    return status, json.loads(printed.out) if printed.out else None, printed.out + printed.err


def edited(rows, name, change):
    rows = copy.deepcopy(rows)
    change(next(row for row in rows if row["question_id"] == name))
    return rows


def test_fictional_cases_cover_the_intended_outcomes(reference):
    outcome = {row["question_id"]: (row["decision_reason"], row["correct"]) for row in reference}
    assert outcome == {name: case[3:] for name, case in CASES.items()}
    assert {layer for row in reference for layer in row["judge_errors"]} == set(check.LAYERS)
    assert not any(field in row for row in reference for field in check.REMOVED)


def test_evaluator_output_agrees_and_counts_follow_from_the_rows(reference, tmp_path, capsys):
    status, report, _ = run(tmp_path, reference, capsys)
    assert status == 0 and report["agreement"] and report["deviations"] == {}
    gaps = [row for row in reference if not row["answerable"]]
    assert report["questions"] == len(CASES) and report["protocol"] == "P5-v2"
    assert report["correct"] == {
        "answerable questions": len(reference) - len(gaps),
        "answerable correct": sum(case[4] for case in CASES.values() if case[0]),
        "gap questions": len(gaps),
        "gap correct": sum(case[4] for case in CASES.values() if not case[0]),
    }
    for column, counts in report["levels"].items():
        assert counts.get("pass", 0) == sum(row[column] is True for row in reference)
        assert counts.get("fail", 0) == sum(row[column] is False for row in reference)
    # By hand: content, abstention and abstention judge failures (3) decide; the audience one does not.
    assert report["counts"] == {
        "incomplete_correct_measurement": 3,
        "judge_error_questions": 4,
        "retired_judge_calls": 0,
        "technical_failures": 5,
    }
    assert report["judge_errors"]["abstention/http_500"] == 2 and report["status"]["protocol_breach"] == 1
    assert sorted(path.name for path in (tmp_path / "run").iterdir()) == ["scores.jsonl", "scores.tsv"]


def drop_call(kind):
    def change(row):
        row["judge_assignments"] = [call for call in row["judge_assignments"] if call["kind"] != kind]

    return change


def add_call(kind, error=None):
    def change(row):
        row["judge_assignments"].append({"kind": kind, "provider": "double", "error": error})

    return change


# Each change keeps scores.jsonl and scores.tsv in step, so only the recomputation can find it.
CONSISTENT = {
    "correct despite failed content": ("criterion-missing", {"correct": True}, "correct differs"),
    "correct despite missing content": ("no-content", {"correct": True}, "correct differs"),
    "correct lost on a full success": ("pass", {"correct": False}, "correct differs"),
    "correct lost through citations": ("unknown-page", {"correct": False}, "correct differs"),
    "correct lost through style": ("poor-style", {"correct": False}, "correct differs"),
    "correct on an answered gap": ("gap-answered", {"correct": True}, "correct differs"),
    "correct on a missing response": ("missing", {"correct": True}, "correct differs"),
    "gap success withheld": ("gap", {"correct": False}, "correct differs"),
    "decision on a technical failure": ("timeout", {"decision": True}, "decision differs"),
    "unverified gap counted as correct": (
        "gap-unverified",
        {"decision": True, "decision_reason": "correct", "correct": True},
        "decision_reason differs",
    ),
    "hidden answer relabelled": (
        "hidden-answer",
        {"decision_reason": "gap_answer"},
        "decision_reason differs",
    ),
    "abstention kept although not genuine": (
        "gap-hidden-answer",
        {"status": "insufficient", "decision": True, "decision_reason": "correct", "correct": True},
        "abstention accepted without a genuine verdict",
    ),
    "content column raised": ("criterion-missing", {"content_pass": True}, "content_pass differs"),
    "content verdict raised with its column": (
        "criterion-missing",
        lambda row: (
            row.update(content_pass=True, correct=True),
            row["content_result"].update({"pass": True}),
        ),
        "content result differs from its criteria",
    ),
    "uncertain criterion passed": (
        "criterion-uncertain",
        lambda row: (
            row.update(content_pass=True, correct=True),
            row["content_result"].update({"pass": True}),
        ),
        "content result differs from its criteria",
    ),
    "criterion changed below a kept pass": (
        "pass",
        lambda row: row["content_result"]["criteria"][1].update(verdict="uncertain"),
        "content result differs from its criteria",
    ),
    "criterion removed": (
        "pass",
        lambda row: row["content_result"]["criteria"].pop(0),
        "criterion identifiers are not K1",
    ),
    "removed v1 flag in the content result": (
        "pass",
        lambda row: row["content_result"].update(no_factual_error=False),
        "content result carries a removed P5 v1 flag",
    ),
    "content on a gap": ("gap-answered", {"content_pass": True}, "content_pass differs"),
    "audience column raised": ("poor-style", {"audience_pass": True}, "audience_pass differs"),
    "audience rating changed below a kept pass": (
        "pass",
        lambda row: row["audience_result"].update(framing=False),
        "audience result differs from its three ratings",
    ),
    "judge error deleted": ("no-content", {"judge_errors": {}}, "judge errors do not match"),
    "judge error invented": (
        "pass",
        {"judge_errors": {"content": "http_500"}},
        "judge errors do not match",
    ),
    "judge error for a removed level": (
        "pass",
        {"judge_errors": {"evidence": "http_500"}},
        "judge errors do not match",
    ),
    "judge error on a technical failure": (
        "missing",
        {"judge_errors": {"content": "http_500"}},
        "judge errors do not match",
    ),
    "judge error code replaced": (
        "no-content",
        {"judge_errors": {"content": "http_429"}},
        "a failed judge call is not that level's error",
    ),
    "failed result filled in": (
        "no-audience",
        lambda row: row.update(
            audience_result={
                "language": True,
                "clarity": True,
                "framing": True,
                "pass": True,
                "reason": TEXT,
            },
            audience_pass=True,
            judge_errors={},
        ),
        "a failed judge call is not that level's error",
    ),
    "judge call removed": ("pass", drop_call("content"), "successful judge calls do not match"),
    "judge call repeated": ("pass", add_call("content"), "successful judge calls do not match"),
    "failed call repeated": ("no-content", add_call("content", "malformed_json"), "missing, excessive"),
    "judge call without a due level": (
        "gap",
        add_call("content"),
        "a judge call for a level that was not due",
    ),
    "retired call without an answer": (
        "gap",
        add_call("evidence"),
        "a retired P5 v1 judge call without an answer",
    ),
    "route without a call": ("gap", {"judge_group": "double"}, "judge_group names a route"),
    "malformed part": ("pass", {"content_result": {"criteria": 3}}, "criteria has an unexpected type"),
}


@pytest.mark.parametrize("name", CONSISTENT)
def test_consistent_but_wrong_values_are_found(name, reference, tmp_path, capsys):
    question, change, expected = CONSISTENT[name]
    rows = edited(reference, question, change if callable(change) else lambda row: row.update(change))
    status, report, printed = run(tmp_path, rows, capsys)
    assert status == 1 and not report["agreement"]
    hits = [names for text, names in report["deviations"].items() if expected in text]
    assert hits and all(names == [question] for names in report["deviations"].values()), report[
        "deviations"
    ]
    assert "ZEBRA" not in printed


def test_retired_calls_of_an_offline_rescore_are_counted_not_judged(reference, tmp_path, capsys):
    """A P5 v2 rescore keeps the original call list, including failed atomize or evidence calls."""

    def change(row):
        add_call("atomize", "invalid_judgment")(row)
        add_call("evidence")(row)
        add_call("evidence", "interrupted_candidate")(row)

    status, report, _ = run(tmp_path, edited(reference, "pass", change), capsys)
    assert status == 0 and report["counts"]["retired_judge_calls"] == 3


TABLE = {
    "correct": ("criterion-missing", "1"),
    "decision": ("gap-answered", "1"),
    "decision_reason": ("gap-unverified", "correct"),
    "content_pass": ("no-content", "0"),
    "audience_pass": ("poor-style", ""),
    "judge_errors": ("no-content", "{}"),
    "status": ("timeout", "insufficient"),
    "answerable": ("gap", "1"),
    "elapsed_seconds": ("pass", "0.3"),
    "skill_correct": ("pass", "1"),
    "family_id": ("pass", "family-9"),
}


@pytest.mark.parametrize("column", TABLE)
def test_changed_table_cells_are_found(column, reference, tmp_path, capsys):
    question, value = TABLE[column]
    folder = tmp_path / "run"
    folder.mkdir()
    score.save_scores(folder, reference)
    lines = (folder / "scores.tsv").read_text(encoding="utf-8").split("\n")
    at = next(n for n, line in enumerate(lines) if line.startswith(question + "\t"))
    cells = lines[at].split("\t")
    assert cells[check.COLUMNS.index(column)] != value
    cells[check.COLUMNS.index(column)] = value
    lines[at] = "\t".join(cells)
    (folder / "scores.tsv").write_text("\n".join(lines), encoding="utf-8")
    status, report, _ = run(tmp_path, None, capsys)
    assert status == 1
    assert report["deviations"] == {f"scores.tsv: {column} differs from scores.jsonl": [question]}


def rewrite(folder, name, change):
    path = folder / name
    path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8")


def swap_first_rows(text):
    head, first, second, *rest = text.split("\n")
    return "\n".join([head, second, first, *rest])


def with_v1_field(text):
    first, *rest = text.split("\n")
    row = json.loads(first)
    row.update(strict=row["correct"], evidence_pass=None)
    return "\n".join([json.dumps(row), *rest])


UNUSABLE = {
    "table rows reordered": ("scores.tsv", swap_first_rows),
    "table row removed": ("scores.tsv", lambda text: text.rsplit("\n", 2)[0] + "\n"),
    "table column renamed": ("scores.tsv", lambda text: text.replace("\tcorrect\t", "\tsuccess\t", 1)),
    "table with P5 v1 columns": ("scores.tsv", lambda text: text.replace("\tcorrect\t", "\tstrict\t", 1)),
    "table cell removed": ("scores.tsv", lambda text: text.replace("\tdouble\n", "\n", 1)),
    "record repeated": ("scores.jsonl", lambda text: text + text.split("\n")[0] + "\n"),
    "record truncated": ("scores.jsonl", lambda text: text[:-40]),
    "record without parts": ("scores.jsonl", lambda text: '{"question_id":"pass"}\n'),
    "P5 v1 record": ("scores.jsonl", with_v1_field),
    "no records": ("scores.jsonl", lambda text: ""),
}


@pytest.mark.parametrize("name", UNUSABLE)
def test_unusable_files_are_rejected(name, reference, tmp_path, capsys):
    folder = tmp_path / "run"
    folder.mkdir()
    score.save_scores(folder, reference)
    rewrite(folder, *UNUSABLE[name])
    status, report, printed = run(tmp_path, None, capsys)
    assert status == 2 and report is None and printed.startswith("REJECTED") and "ZEBRA" not in printed
    if "v1" in name:
        assert "P5 v1" in printed


def test_manifest_binds_both_files(reference, tmp_path, capsys):
    folder = tmp_path / "run"
    folder.mkdir()
    score.save_scores(folder, reference)
    digests = {path.name: sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}
    (folder / "manifest.json").write_text(json.dumps({"outputs_sha256": digests}), encoding="utf-8")
    status, report, _ = run(tmp_path, None, capsys)
    assert status == 0 and report["notes"] == [
        "scores.jsonl and scores.tsv match the digests in manifest.json."
    ]
    rewrite(folder, "scores.tsv", lambda text: text.replace("\t1\t", "\t0\t", 1))
    assert run(tmp_path, None, capsys)[0] == 2
    (folder / "manifest.json").write_text("{}", encoding="utf-8")
    assert run(tmp_path, None, capsys)[0] == 2
    assert run(tmp_path / "absent", None, capsys)[0] == 2


def test_plain_report_shows_identifiers_and_counts_only(reference, tmp_path, capsys):
    rows = edited(reference, "pass", lambda row: row.update(question_id=TEXT, correct=False))
    folder = tmp_path / "run"
    folder.mkdir()
    score.save_scores(folder, rows)
    assert check.main([str(folder)]) == 1
    printed = capsys.readouterr().out
    assert "DEVIATION" in printed and "<withheld>" in printed and "ZEBRA" not in printed
    assert "Limit: Judge verdicts are taken as recorded." in printed


def test_valid_transport_can_still_fail_the_identifier_check(reference):
    row = copy.deepcopy(next(r for r in reference if r["question_id"] == "no-content"))
    row["judge_errors"]["content"] = "missing_or_duplicate_item"
    call = next(c for c in row["judge_assignments"] if c["kind"] == "content")
    call["error"] = None
    assert check.recompute(row)[1] == []
    row["judge_assignments"].remove(call)
    assert any("missing, excessive" in e for e in check.recompute(row)[1])


def test_region_projection_kept_for_the_v1_evidence_chain():
    """infra/evidence_check.py still audits P5 v1 regions with this rule."""
    region = {"width_px": 1237, "height_px": 1751, "box_1000": [100, 205, 333, 407]}
    check.projected({**region, "box": [123, 358, 412, 713]})
    for box in ([123, 358, 411, 713], [124, 358, 412, 713]):
        with pytest.raises(check.Contradiction, match="registered projection"):
            check.projected({**region, "box": box})
    with pytest.raises(check.Contradiction, match="whole-page"):
        check.projected({**region, "box_1000": [0, 0, 1000, 1000], "box": [0, 0, 1237, 1751]})
