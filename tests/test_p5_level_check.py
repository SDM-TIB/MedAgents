"""Fictional checks of the independent P5 level control.

No run, question, reference, response or image is read. The evaluator appears only in this test file,
where it scores invented answers with a scripted judge double and writes the two reference files.
Every free text carries the marker ZEBRA so that a report can be searched for leaked prose.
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
    """Scripted double. A string in the plan is the failure code of that task kind."""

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
        if kind == "atomize":
            groups = {key: {"atoms": [f"{TEXT} {key}"]} for key in data["statements"]}
            return {"exhaustive": True, "unlinked": planned.get("unlinked", []), "groups": groups}
        if kind == "content":
            verdicts = planned.get("verdicts", ["met"] * len(data["criteria"]))
            return {
                "criteria": {f"K{n}": {"verdict": v, "reason": TEXT} for n, v in enumerate(verdicts, 1)},
                "no_factual_error": planned.get("no_factual_error", True),
                "faithful_atoms": planned.get("faithful_atoms", True),
                "reason": TEXT,
            }
        if kind == "evidence":
            labels = [label for label, _, _ in images][: planned.get("images", len(images))]
            verdict = planned.get("verdict", "supported")
            box = {"x0": 100, "y0": 205, "x1": 333, "y1": 407, "detail": TEXT}
            regions = [{"image": label, **box} for label in labels]
            located = verdict in ("supported", "contradicted")
            item = {"verdict": verdict, "regions": regions if located else [], "reason": TEXT}
            return {"assessments": dict.fromkeys(data["atoms"], item)}
        ratings = {key: planned.get(key, True) for key in ("language", "clarity", "framing")}
        return {**ratings, "reason": TEXT}


def claim(*pages):
    return {"text": TEXT, "pages": list(pages)}


def answered(*claims, **extra):
    return {"model": "qwen4", "status": "answered", "claims": list(claims or [claim("page-a")]), **extra}


ABSTAIN = {"model": "qwen4", "status": "insufficient", "claims": []}
EXPLAINED = {**ABSTAIN, "answer": TEXT}
# name: (answerable, response, judge plan, expected decision_reason, expected strict)
CASES = {
    "pass": (True, answered(claim("page-a"), claim("page-a", "page-b")), {}, "correct", True),
    "criterion-missing": (
        True,
        answered(),
        {"content": {"verdicts": ["met", "missing"]}},
        "correct",
        False,
    ),
    "factual-error": (True, answered(), {"content": {"no_factual_error": False}}, "correct", False),
    "unfaithful": (True, answered(), {"content": {"faithful_atoms": False}}, "correct", False),
    "unsupported": (True, answered(), {"evidence": {"verdict": "unsupported"}}, "correct", False),
    "contradicted": (True, answered(), {"evidence": {"verdict": "contradicted"}}, "correct", False),
    "unused-citation": (True, answered(claim(*KNOWN)), {"evidence": {"images": 1}}, "correct", False),
    "unknown-page": (True, answered(claim("page-x")), {}, "correct", False),
    "half-known": (True, answered(claim("page-a", "page-x")), {}, "correct", False),
    "uncited": (True, answered(claim()), {}, "correct", False),
    "unlinked": (True, answered(), {"atomize": {"unlinked": [TEXT]}}, "correct", False),
    "unseen": (True, answered(pages_unseen=["page-a"]), {}, "correct", False),
    "poor-style": (True, answered(), {"audience": {"clarity": False}}, "correct", True),
    "no-atoms": (True, answered(), {"atomize": "http_500"}, "correct", False),
    "no-content": (True, answered(), {"content": "malformed_json"}, "correct", False),
    "no-evidence": (True, answered(), {"evidence": "invalid_judgment"}, "correct", False),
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
    outcome = {row["question_id"]: (row["decision_reason"], row["strict"]) for row in reference}
    assert outcome == {name: case[3:] for name, case in CASES.items()}
    assert {layer for row in reference for layer in row["judge_errors"]} == set(check.LAYERS)


def test_evaluator_output_agrees_and_counts_follow_from_the_rows(reference, tmp_path, capsys):
    status, report, _ = run(tmp_path, reference, capsys)
    assert status == 0 and report["agreement"] and report["deviations"] == {}
    gaps = [row for row in reference if not row["answerable"]]
    assert report["questions"] == len(CASES)
    assert report["strict"] == {
        "answerable questions": len(reference) - len(gaps),
        "answerable strict": sum(row["strict"] for row in reference if row["answerable"]),
        "gap questions": len(gaps),
        "gap strict": sum(row["strict"] for row in gaps),
    }
    for column, counts in report["levels"].items():
        assert counts.get("pass", 0) == sum(row[column] is True for row in reference)
        assert counts.get("fail", 0) == sum(row[column] is False for row in reference)
    assert report["counts"] == {
        "incomplete_strict_measurement": 5,
        "judge_error_questions": 6,
        "linked_not_derivable": 0,
        "technical_failures": 5,
        "unfaithful_decomposition": 1,
        "unseen_citations": 1,
    }
    assert report["judge_errors"]["abstention/http_500"] == 2 and report["status"]["protocol_breach"] == 1
    assert sorted(path.name for path in (tmp_path / "run").iterdir()) == ["scores.jsonl", "scores.tsv"]


def first_region(row):
    return row["evidence_result"]["atoms"][0]["regions"][0]


def drop_call(kind):
    def change(row):
        row["judge_assignments"] = [call for call in row["judge_assignments"] if call["kind"] != kind]

    return change


# Each change keeps scores.jsonl and scores.tsv in step, so only the recomputation can find it.
CONSISTENT = {
    "strict despite unfaithful decomposition": ("unfaithful", {"strict": True}, "strict differs"),
    "strict despite failed content": ("criterion-missing", {"strict": True}, "strict differs"),
    "strict despite missing evidence": ("no-evidence", {"strict": True}, "strict differs"),
    "strict lost on a full success": ("pass", {"strict": False}, "strict differs"),
    "strict on an answered gap": ("gap-answered", {"strict": True}, "strict differs"),
    "strict on a missing response": ("missing", {"strict": True}, "strict differs"),
    "gap success withheld": ("gap", {"strict": False}, "strict differs"),
    "decision on a technical failure": ("timeout", {"decision": True}, "decision differs"),
    "unverified gap counted as correct": (
        "gap-unverified",
        {"decision": True, "decision_reason": "correct", "strict": True},
        "decision_reason differs",
    ),
    "hidden answer relabelled": (
        "hidden-answer",
        {"decision_reason": "gap_answer"},
        "decision_reason differs",
    ),
    "abstention kept although not genuine": (
        "gap-hidden-answer",
        {"status": "insufficient", "decision": True, "decision_reason": "correct", "strict": True},
        "abstention accepted without a genuine verdict",
    ),
    "content column raised": ("criterion-missing", {"content_pass": True}, "content_pass differs"),
    "content verdict raised with its column": (
        "criterion-missing",
        lambda row: (
            row.update(content_pass=True, strict=True),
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
    "factual error ignored": (
        "factual-error",
        lambda row: (
            row.update(content_pass=True, strict=True),
            row["content_result"].update({"pass": True}),
        ),
        "content result differs from its criteria",
    ),
    "content on a gap": ("gap-answered", {"content_pass": True}, "content_pass differs"),
    "evidence column raised": ("unsupported", {"evidence_pass": True}, "evidence_pass differs"),
    "unseen citation ignored": ("unseen", {"evidence_pass": True, "strict": True}, "evidence_pass differs"),
    "unlinked claim declared linked": (
        "unlinked",
        {"claims_linked": True},
        "claims recorded as linked despite an unlinked or skipped claim",
    ),
    "unsupported atom keeps a region": (
        "pass",
        lambda row: row["evidence_result"]["atoms"][0].update(verdict="unsupported"),
        "verdict and number of regions contradict",
    ),
    "supported atom without a region": (
        "unsupported",
        lambda row: row["evidence_result"]["atoms"][0].update(verdict="supported"),
        "verdict and number of regions contradict",
    ),
    "contradiction passed": (
        "contradicted",
        lambda row: (
            row.update(evidence_pass=True, strict=True),
            row["evidence_result"].update({"pass": True}),
        ),
        "evidence result differs from its atoms",
    ),
    "unused citation hidden": (
        "unused-citation",
        lambda row: row["evidence_result"].update(unused_citations={"C1": []}),
        "unused citations differ from the regions",
    ),
    "region moved to an uncited page": (
        "pass",
        lambda row: first_region(row).update(page_id="page-b"),
        "a region outside the pages cited for its claim",
    ),
    "pixel box shifted": (
        "pass",
        lambda row: first_region(row)["box"].__setitem__(2, first_region(row)["box"][2] - 1),
        "pixel box is not the registered projection",
    ),
    "whole page as region": (
        "pass",
        lambda row: first_region(row).update(box_1000=[0, 0, 1000, 1000], box=[0, 0, 1237, 1751]),
        "out-of-range or whole-page region",
    ),
    "unknown page judged as supported": (
        "unknown-page",
        lambda row: row["evidence_result"]["atoms"][0].update(verdict="supported"),
        "a judged atom without a known cited page",
    ),
    "atom dropped from the evidence": (
        "pass",
        lambda row: row["evidence_result"]["atoms"].pop(),
        "evidence does not cover exactly the decomposed atoms",
    ),
    "atom renumbered": (
        "pass",
        lambda row: row["atoms"][1].update(atom_id="C2.2"),
        "atoms are not numbered per claim",
    ),
    "audience column raised": ("poor-style", {"audience_pass": True}, "audience_pass differs"),
    "audience rating changed below a kept pass": (
        "pass",
        lambda row: row["audience_result"].update(framing=False),
        "audience result differs from its three ratings",
    ),
    "judge error deleted": ("no-content", {"judge_errors": {}}, "judge errors do not match"),
    "judge error invented": (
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
        "no-atoms",
        {"judge_errors": {"atomize": "http_429"}},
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
    "evidence call removed": ("pass", drop_call("evidence"), "successful judge calls do not match"),
    "judge call without a due level": (
        "gap",
        lambda row: row["judge_assignments"].append(
            {"kind": "content", "provider": "double", "error": None}
        ),
        "a judge call for a level that was not due",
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


def test_unlinked_trailing_claim_is_counted_not_judged(reference, tmp_path, capsys):
    rows = edited(
        reference, "pass", lambda row: row.update(claims_linked=False, evidence_pass=False, strict=False)
    )
    status, report, _ = run(tmp_path, rows, capsys)
    assert status == 0 and report["counts"]["linked_not_derivable"] == 1


TABLE = {
    "strict": ("unfaithful", "1"),
    "decision": ("gap-answered", "1"),
    "decision_reason": ("gap-unverified", "correct"),
    "content_pass": ("no-content", "0"),
    "evidence_pass": ("unsupported", "1"),
    "audience_pass": ("poor-style", ""),
    "judge_errors": ("no-evidence", "{}"),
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


UNUSABLE = {
    "table rows reordered": ("scores.tsv", swap_first_rows),
    "table row removed": ("scores.tsv", lambda text: text.rsplit("\n", 2)[0] + "\n"),
    "table column renamed": ("scores.tsv", lambda text: text.replace("strict", "success", 1)),
    "table cell removed": ("scores.tsv", lambda text: text.replace("\tdouble\n", "\n", 1)),
    "record repeated": ("scores.jsonl", lambda text: text + text.split("\n")[0] + "\n"),
    "record truncated": ("scores.jsonl", lambda text: text[:-40]),
    "record without parts": ("scores.jsonl", lambda text: '{"question_id":"pass"}\n'),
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
    rows = edited(reference, "pass", lambda row: row.update(question_id=TEXT, strict=False))
    folder = tmp_path / "run"
    folder.mkdir()
    score.save_scores(folder, rows)
    assert check.main([str(folder)]) == 1
    printed = capsys.readouterr().out
    assert "DEVIATION" in printed and "<withheld>" in printed and "ZEBRA" not in printed
    assert "Limit: Judge verdicts are taken as recorded." in printed


@pytest.mark.parametrize(
    "kind,code",
    [
        ("atomize", "incomplete_atomization"),
        ("atomize", "invalid_atoms"),
        ("evidence", "invalid_judge_box"),
        ("evidence", "invalid_projected_box"),
    ],
)
def test_valid_transport_can_still_fail_a_semantic_check(reference, kind, code):
    name = "no-atoms" if kind == "atomize" else "no-evidence"
    row = copy.deepcopy(next(r for r in reference if r["question_id"] == name))
    row["judge_errors"][kind] = code
    call = next(c for c in row["judge_assignments"] if c["kind"] == kind)
    call["error"] = None
    assert check.recompute(row)[1] == []
    row["judge_assignments"].remove(call)
    assert any("missing or excessive" in e for e in check.recompute(row)[1])


@pytest.mark.parametrize("code", ["invalid_judge_box", "interrupted_candidate"])
def test_failed_second_evidence_group_preserves_first_call(reference, code):
    row = copy.deepcopy(next(r for r in reference if r["question_id"] == "pass"))
    row.update(evidence_result=None, evidence_pass=None, strict=False, judge_errors={"evidence": code})
    calls = [c for c in row["judge_assignments"] if c["kind"] == "evidence"]
    assert len(calls) == 2
    calls[-1]["error"] = None if code == "invalid_judge_box" else code
    assert check.recompute(row)[1] == []
    row["judge_assignments"].append(dict(calls[-1]))
    assert any("excessive" in e for e in check.recompute(row)[1])


def test_failure_cannot_precede_a_later_success_in_the_same_level(reference):
    row = copy.deepcopy(next(r for r in reference if r["question_id"] == "pass"))
    row.update(
        evidence_result=None, evidence_pass=None, strict=False, judge_errors={"evidence": "http_500"}
    )
    first = next(c for c in row["judge_assignments"] if c["kind"] == "evidence")
    first["error"] = "http_500"
    assert any("terminal call" in e for e in check.recompute(row)[1])
