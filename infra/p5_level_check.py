"""Independent offline recomputation of the P5 v2 per-question levels.

The statistics check starts from the fifteen columns of ``scores.tsv`` and takes them as given. This check
runs before it and asks where those columns come from. For every question it reads the recorded parts in
``scores.jsonl`` (abstention verdict, per-criterion verdicts, audience ratings, judge call list) and derives
from them, with the rules of ``protocols/P5-v2.md`` (amending ``protocols/P5.md`` 1.3.1) restated here:

    decision, decision_reason   level 1, including the abstention check (P5 1.3.1, unchanged by v2)
    content_pass                level 2, true iff every required reference criterion is judged met
    audience_pass               level 4, language, clarity and framing, separate from correctness
    correct                     primary endpoint: a gap needs the correct decision (genuine abstention),
                                an answerable question the correct decision and content_pass
    judge_errors                exactly the levels that were due and have no result

P5 v2 removed the evidence level, the strict endpoint and the binary no_factual_error and faithful_atoms
flags. A record that still carries evidence_pass, strict, evidence_result, atoms, claims_linked or
unseen_citations is a P5 v1 record and is rejected as input; this check does not restate P5 v1.

The derived values are compared with the values stored in ``scores.jsonl``, and every cell of
``scores.tsv`` is compared with the cell the same ``scores.jsonl`` line must produce.

No verdict is repeated or re-judged and no rule is changed. Free text (reasons) is parsed as part of each
line but never inspected or printed; reports show identifiers, codes and counts only. Nothing is written.
Standard library only, no code shared with the evaluator.

    python3 -B infra/p5_level_check.py runs/eval-score-ID
    python3 -B infra/p5_level_check.py runs/eval-score-ID --json

Exit status: 0 agreement, 1 deviation found, 2 input rejected as unusable.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

COLUMNS = (
    "question_id",
    "family_id",
    "audience",
    "answerable",
    "model",
    "status",
    "decision",
    "decision_reason",
    "content_pass",
    "audience_pass",
    "skill_correct",
    "correct",
    "elapsed_seconds",
    "judge_errors",
    "judge_group",
)
DERIVED = ("decision", "decision_reason", "content_pass", "audience_pass", "correct")
REMOVED = ("evidence_pass", "strict", "evidence_result", "atoms", "claims_linked", "unseen_citations")
REMOVED_FLAGS = ("no_factual_error", "faithful_atoms")  # Former parts of the content verdict.
TECHNICAL = ("abort", "error", "format", "missing", "duplicate")
FAILED_STATUS = TECHNICAL + ("identity_disclosure", "protocol_breach")
LAYERS = ("abstention", "content", "audience")  # Also the judge task kinds of P5 v2.
DECIDING = LAYERS[:2]  # A failure here can change correctness, an audience failure cannot.
# Task kinds of the removed P5 v1 levels. An offline P5 v2 rescore keeps the call list of the original
# run, so these calls can appear on answered questions. They neither decide nor produce judge errors.
RETIRED = ("atomize", "evidence")
CRITERION = ("met", "missing", "wrong", "uncertain")
POSTCHECK = {"content": {"missing_or_duplicate_item"}}  # A returned object can fail identifier checks.
NONE = type(None)
ABSENT = object()
LIMITS = (
    "Judge verdicts are taken as recorded. Agreement validates neither the judge nor the answers.",
    (
        "status is taken as recorded: classifying a response (format, abort, identity disclosure, protocol "
        "breach, missing, duplicate) needs responses.jsonl, which is never opened."
    ),
    (
        "skill_correct comes from the response, answerable, audience and family_id from the locked questions. "
        "They are only compared between scores.jsonl and scores.tsv."
    ),
    (
        "The number and wording of the locked criteria and the completeness of the question set need the "
        "question file. Only the identifiers K1, K2, … of the recorded verdicts are checked."
    ),
    (
        "Calls of the removed atomize and evidence tasks are counted (retired_judge_calls) but not checked: "
        "P5 v2 derives no level from them."
    ),
    (
        "judge_assignments is the per-question extract of raw.jsonl. raw.jsonl, journals, providers and "
        "model versions are not opened. The P4 meaning audit (meaning_*) is outside the levels."
    ),
    "Summaries, intervals, paired contrasts and the selection are the task of p5_statistics_check.py.",
)


class Rejected(ValueError):
    """The input cannot be read as the two P5 v2 score files of one finished run."""


class Contradiction(ValueError):
    """The recorded parts of one question contradict each other or the registered rule."""


def need(condition, message: str) -> None:
    if not condition:
        raise Contradiction(message)


def part(record, key: str, *kinds):
    """One field of a recorded part with an exact type. A Boolean never passes as an integer."""
    need(isinstance(record, dict) and key in record, f"{key} is missing")
    need(type(record[key]) in kinds, f"{key} has an unexpected type")
    return record[key]


def code(text) -> str:
    """Show identifiers and codes only. Anything that could be prose is withheld."""
    if isinstance(text, str) and re.fullmatch(r"[A-Za-z0-9_.:/+@=-]{1,96}", text):
        return text
    return "<withheld>"


# The levels, each recomputed from the recorded parts of one scores.jsonl line


def decision_level(row: dict) -> tuple[bool, str]:
    """Level 1. An answer fits an answerable question, a genuine abstention fits a gap."""
    status, answerable = row["status"], row["answerable"]
    probe = row.get("abstention_result", ABSENT)  # Present only if an abstention text was judged.
    if status == "answered":
        need(probe is ABSENT, "an abstention verdict on an answer")
        return answerable, "correct" if answerable else "gap_answer"
    if status == "insufficient":
        genuine = probe is ABSENT or (probe is not None and part(probe, "genuine", bool))
        need(genuine, "abstention accepted without a genuine verdict")
        return not answerable, "unnecessary_abstention" if answerable else "correct"
    if status == "invalid_abstention":
        need(probe is not ABSENT, "invalid abstention without an abstention check")
        if probe is None:
            return False, "unverified_abstention"
        need(not part(probe, "genuine", bool), "genuine abstention recorded as invalid")
        return False, "invalid_abstention" if answerable else "gap_answer"
    need(status in FAILED_STATUS, "unknown status")
    need(probe is ABSENT, "an abstention verdict on a failed response")
    return False, status  # Technical and protocol failures are never a valid abstention.


def content_level(row: dict, answered: bool) -> bool | None:
    """Level 2. True iff every required criterion is met; None if not due or the judgment failed."""
    result = part(row, "content_result", dict, NONE)
    if not (answered and row["answerable"]):
        need(result is None, "content judged without an answer to an answerable question")
        return None
    if result is None:
        return None
    need(not any(flag in result for flag in REMOVED_FLAGS), "content result carries a removed P5 v1 flag")
    criteria = part(result, "criteria", list)
    need(criteria, "content judged without a criterion")
    for number, item in enumerate(criteria, start=1):
        need(part(item, "id", str) == f"K{number}", "criterion identifiers are not K1, K2, …")
        need(part(item, "verdict", str) in CRITERION, "unknown criterion verdict")
    passed = all(item["verdict"] == "met" for item in criteria)
    need(part(result, "pass", bool) == passed, "content result differs from its criteria")
    return passed


def projected(region: dict) -> None:
    """Normalized 0–1000 box to pixels: lower ends rounded down, upper ends rounded up (P5 1.3.1).

    P5 v2 no longer scores regions. The rule stays here for infra/evidence_check.py, which audits the
    evidence chain of the original P5 v1 records.
    """
    width, height = part(region, "width_px", int), part(region, "height_px", int)
    small = part(region, "box_1000", list)
    need(len(small) == 4 and all(type(n) is int for n in small), "malformed normalized region")
    x0, y0, x1, y1 = small
    tight = 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000 and small != [0, 0, 1000, 1000]
    need(tight and width > 0 and height > 0, "out-of-range or whole-page region")
    box = [x0 * width // 1000, y0 * height // 1000, -(-x1 * width // 1000), -(-y1 * height // 1000)]
    need(part(region, "box", list) == box, "pixel box is not the registered projection")


def audience_level(row: dict, answered: bool) -> bool | None:
    """Level 4. Rated on every answer, independent of correctness."""
    result = part(row, "audience_result", dict, NONE)
    if result is None:
        return None
    need(answered, "audience judged without an answer")
    ratings = [part(result, key, bool) for key in ("language", "clarity", "framing")]
    need(part(result, "pass", bool) == all(ratings), "audience result differs from its three ratings")
    return all(ratings)


def judge_failures(row: dict, answered: bool) -> int:
    """A level has a judge error exactly if it was due and left no result; calls must fit both.

    Returns the number of calls of retired P5 v1 task kinds.
    """
    errors = row["judge_errors"]
    result = {  # Per level: ABSENT if not due, None if due and failed, otherwise the recorded result.
        "abstention": row.get("abstention_result", ABSENT),
        "content": row["content_result"] if answered and row["answerable"] else ABSENT,
        "audience": row["audience_result"] if answered else ABSENT,
    }
    failed = {layer for layer, value in result.items() if value is None}
    need(errors.keys() - {"meaning"} == failed, "judge errors do not match the levels without a result")
    calls = part(row, "judge_assignments", list)
    attempts, retired = defaultdict(list), 0
    for call in calls:
        kind, error = part(call, "kind", str), part(call, "error", str, NONE)
        if kind in RETIRED:
            need(answered, "a retired P5 v1 judge call without an answer")
            retired += 1
        elif kind in LAYERS:
            need(result[kind] is not ABSENT, "a judge call for a level that was not due")
            need(
                error is None or errors.get(kind) == error, "a failed judge call is not that level's error"
            )
            attempts[kind].append(error)
    for kind in failed:  # One call per level; a returned object can still fail a later identifier check.
        outcomes = attempts.pop(kind, [])
        last = None if errors[kind] in POSTCHECK.get(kind, set()) else errors[kind]
        need(outcomes == [last], "missing, excessive or wrong calls for a failed level")
    succeeded = Counter({kind: len(values) for kind, values in attempts.items()})
    expected = {layer: 1 for layer, value in result.items() if value is not None and value is not ABSENT}
    need(+succeeded == +Counter(expected), "successful judge calls do not match the recorded results")
    group = row["judge_group"]
    providers = {call.get("provider") for call in calls}
    fits = group == "no_judge" or (len(providers) > 1 if group == "mixed" else group in providers)
    need(fits, "judge_group names a route without a judge call")
    return retired


def recompute(row: dict) -> tuple[dict, list[str], int]:
    """Derived columns of one question, the contradictions met on the way and the retired calls."""
    derived, problems = {}, []
    answered = row["status"] == "answered"

    def attempt(step, *arguments, default=None):
        try:
            return step(*arguments)
        except Contradiction as found:
            problems.append(str(found))
        except (LookupError, TypeError, AttributeError):
            problems.append(f"{step.__name__}: parts do not have the recorded shape")
        return default

    choice = attempt(decision_level, row)
    content = attempt(content_level, row, answered, default=ABSENT)
    audience = attempt(audience_level, row, answered, default=ABSENT)
    retired = 0
    if not problems:
        retired = attempt(judge_failures, row, answered, default=0)
    if choice:
        derived["decision"], derived["decision_reason"] = choice
    if content is not ABSENT:
        derived["content_pass"] = content
    if audience is not ABSENT:
        derived["audience_pass"] = audience
    if choice and content is not ABSENT:
        if row["answerable"]:  # The correct decision and every required criterion met.
            derived["correct"] = bool(choice[0] and content is True)
        else:  # A gap requires the correct decision, a genuine abstention, and nothing else.
            derived["correct"] = choice[0]
    return derived, problems, retired


# Inputs


def json_rows(path: Path) -> list[dict]:
    rows = []
    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, start=1):
                row = json.loads(line)
                usable = (
                    isinstance(row, dict)
                    and all(column in row for column in COLUMNS)
                    and isinstance(row["question_id"], str)
                    and isinstance(row["status"], str)
                    and type(row["answerable"]) is bool
                    and isinstance(row["judge_errors"], dict)
                    and all(isinstance(reason, str) and reason for reason in row["judge_errors"].values())
                )
                if not usable:
                    raise Rejected(f"{path.name} line {number}: not a score record")
                if any(field in row for field in REMOVED):
                    raise Rejected(
                        f"{path.name} line {number}: a P5 v1 record (evidence or strict fields); "
                        "this check restates P5 v2 only"
                    )
                rows.append(row)
    except (OSError, ValueError) as error:
        if isinstance(error, Rejected):
            raise
        raise Rejected(f"Unreadable {path.name} ({type(error).__name__})") from None
    if not rows or len({row["question_id"] for row in rows}) != len(rows):
        raise Rejected(f"{path.name} is empty or repeats a question")
    return rows


def table_rows(path: Path) -> list[list[str]]:
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            header, *rows = list(csv.reader(stream, delimiter="\t"))
    except (OSError, ValueError, csv.Error) as error:
        raise Rejected(f"Unreadable {path.name} ({type(error).__name__})") from None
    if {"strict", "evidence_pass"} & set(header):
        raise Rejected(f"{path.name} has the P5 v1 columns; this check restates P5 v2 only")
    if header != list(COLUMNS) or any(len(row) != len(COLUMNS) for row in rows):
        raise Rejected(f"{path.name} does not have the fifteen registered columns in every row")
    return rows


def cell(value) -> str:
    """The text scores.tsv holds for one value: 0 and 1, empty if undefined, canonical JSON for errors."""
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if isinstance(value, bool):
        return str(int(value))
    return "" if value is None else str(value)


def manifest_note(folder: Path) -> str:
    """Bind both files to the run manifest where one exists."""
    path = folder / "manifest.json"
    if not path.is_file():
        return "No manifest.json next to the score files: they were not bound to a finished run."
    try:
        recorded = json.loads(path.read_text(encoding="utf-8"))["outputs_sha256"]
        for name in ("scores.jsonl", "scores.tsv"):
            if recorded[name] != sha256((folder / name).read_bytes()).hexdigest():
                raise Rejected(f"{name} was changed after the run")
    except (OSError, ValueError, LookupError, TypeError) as error:
        if isinstance(error, Rejected):
            raise
        raise Rejected(f"manifest.json lists no usable output digests ({type(error).__name__})") from None
    return "scores.jsonl and scores.tsv match the digests in manifest.json."


# Report


def same(first, second) -> bool:
    return type(first) is type(second) and first == second


def check(folder: Path) -> dict:
    notes = [manifest_note(folder)]
    rows, table = json_rows(folder / "scores.jsonl"), table_rows(folder / "scores.tsv")
    if [row["question_id"] for row in rows] != [line[0] for line in table]:
        raise Rejected("scores.jsonl and scores.tsv do not list the same questions in the same order")
    found: dict[str, list[str]] = defaultdict(list)
    levels = {column: Counter() for column in DERIVED if column != "decision_reason"}
    correct, judge, status, other = Counter(), Counter(), Counter(), Counter()
    for row, line in zip(rows, table):
        name = code(row["question_id"])
        derived, problems, retired = recompute(row)
        for problem in problems:
            found[f"parts: {problem}"].append(name)
        for column, value in derived.items():
            if not same(value, row[column]):
                found[f"scores.jsonl: {column} differs from its recomputation"].append(name)
        for column, text in zip(COLUMNS, line):
            if text != cell(row[column]):
                found[f"scores.tsv: {column} differs from scores.jsonl"].append(name)
        final = {**{column: row[column] for column in DERIVED}, **derived}
        for column, counter in levels.items():
            counter[{True: "pass", False: "fail"}.get(final[column], "not assessed")] += 1
        kind = "answerable" if row["answerable"] else "gap"
        correct[f"{kind} questions"] += 1
        correct[f"{kind} correct"] += final["correct"] is True
        status[code(row["status"])] += 1
        judge.update(f"{code(layer)}/{code(reason)}" for layer, reason in row["judge_errors"].items())
        other["technical_failures"] += row["status"] in TECHNICAL
        other["judge_error_questions"] += bool(row["judge_errors"])
        other["incomplete_correct_measurement"] += bool(row["judge_errors"].keys() & set(DECIDING))
        other["retired_judge_calls"] += retired
    return {
        "check": "p5_level_check",
        "protocol": "P5-v2",
        "folder": folder.name,
        "questions": len(rows),
        "agreement": not found,
        "deviations": {text: names for text, names in sorted(found.items())},
        "levels": {column: dict(sorted(counter.items())) for column, counter in levels.items()},
        "correct": dict(sorted(correct.items())),
        "status": dict(sorted(status.items())),
        "judge_errors": dict(sorted(judge.items())),
        "counts": dict(sorted(other.items())),
        "notes": notes,
        "limits": list(LIMITS),
    }


def render(report: dict, limit: int = 8) -> str:
    lines = [f"P5 v2 level check · {report['folder']} · {report['questions']} questions"]
    lines.append("AGREEMENT" if report["agreement"] else "DEVIATION")
    for text, names in report["deviations"].items():
        more = f" and {len(names) - limit} more" if len(names) > limit else ""
        lines.append(f"  ! {text} ({len(names)}): {', '.join(names[:limit])}{more}")
    lines.append("Recomputed from the recorded verdicts (measurement of the records, not of the answers):")
    for title in ("levels", "correct", "status", "judge_errors", "counts"):
        value = report[title]
        if title == "levels":
            value = {
                column: ", ".join(f"{k} {n}" for k, n in counts.items()) for column, counts in value.items()
            }
        lines.append(f"  {title}:" + ("" if value else " none"))
        lines.extend(f"    {key}: {item}" for key, item in value.items())
    lines.extend(f"Note: {note}" for note in report["notes"])
    lines.extend(f"Limit: {limit_text}" for limit_text in report["limits"])
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path, help="folder with scores.jsonl and scores.tsv of one score run")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    options = parser.parse_args(arguments)
    try:
        report = check(options.run)
    except Rejected as rejected:
        print(f"REJECTED: {rejected}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2) if options.json else render(report))
    return 0 if report["agreement"] else 1


if __name__ == "__main__":
    sys.exit(main())
