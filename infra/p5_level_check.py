"""Independent offline recomputation of the P5 per-question levels.

The statistics check starts from the sixteen columns of ``scores.tsv`` and takes them as given. This check
runs before it and asks where those columns come from. For every question it reads the recorded parts in
``scores.jsonl`` (abstention verdict, decomposition, per-criterion verdicts, per-atom image verdicts with
their regions, audience ratings, judge call list) and derives from them, with the rules of
``protocols/P5.md`` 1.3.1 restated here:

    decision, decision_reason   level 1, including the abstention check
    content_pass                level 2, every criterion met and no factual error
    evidence_pass               level 3, every atom supported, every citation used, claims linked, none unseen
    audience_pass               level 4, language, clarity and framing
    strict                      primary endpoint, a gap succeeds by genuine abstention alone
    judge_errors                exactly the levels that were due and have no result

The derived values are compared with the values stored in ``scores.jsonl``, and every cell of
``scores.tsv`` is compared with the cell the same ``scores.jsonl`` line must produce.

No verdict is repeated or re-judged and no rule is changed. Free text (atoms, reasons, region details) is
parsed as part of each line but never inspected or printed; reports show identifiers, codes and counts only.
Nothing is written. Standard library only, no code shared with the evaluator.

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
    "evidence_pass",
    "audience_pass",
    "skill_correct",
    "strict",
    "elapsed_seconds",
    "judge_errors",
    "judge_group",
)
DERIVED = ("decision", "decision_reason", "content_pass", "evidence_pass", "audience_pass", "strict")
TECHNICAL = ("abort", "error", "format", "missing", "duplicate")
FAILED_STATUS = TECHNICAL + ("identity_disclosure", "protocol_breach")
LAYERS = ("abstention", "atomize", "content", "evidence", "audience")  # Also the judge task kinds.
DECIDING = LAYERS[:4]  # A failure here can change strict success, an audience failure cannot.
CRITERION = ("met", "missing", "wrong", "uncertain")
LOCATED = ("supported", "contradicted")  # Judge verdicts that require at least one region.
UNLOCATED = ("unsupported", "unreadable")  # Judge verdicts that require an empty region list.
UNJUDGED = ("unknown_page", "uncited")  # Set locally when no cited page exists; no judge call.
POSTCHECK = {
    "atomize": {
        "incomplete_atomization",
        "invalid_atoms",
        "empty_atomization",
        "missing_or_duplicate_item",
    },
    "content": {"missing_or_duplicate_item"},
    "evidence": {
        "invalid_judge_box",
        "invalid_projected_box",
        "unknown_image_label",
        "inconsistent_regions",
        "missing_or_duplicate_item",
    },
}
NONE = type(None)
ABSENT = object()
UNDERIVED = "claims_linked is false without a visible cause"
LIMITS = (
    "Judge verdicts are taken as recorded. Agreement validates neither the judge nor the answers.",
    (
        "status is taken as recorded: classifying a response (format, abort, identity disclosure, protocol "
        "breach, missing, duplicate) needs responses.jsonl, which is never opened."
    ),
    (
        "unseen_citations and skill_correct come from the response, answerable, audience and family_id from "
        "the locked questions. They are only compared between scores.jsonl and scores.tsv."
    ),
    (
        "claims_linked is checked one way: an unlinked or skipped claim among the atoms must give false. "
        "Whether a trailing submitted claim has no atom needs the response (count: linked_not_derivable)."
    ),
    (
        "The number and wording of the locked criteria and the completeness of the question set need the "
        "question file. Only the identifiers K1, K2, … of the recorded verdicts are checked."
    ),
    (
        "Regions are checked for the registered projection onto the recorded page size and for lying on a "
        "cited page. Page size, image digest and the image itself are not verified."
    ),
    (
        "judge_assignments is the per-question extract of raw.jsonl. raw.jsonl, journals, providers and "
        "model versions are not opened. The P4 meaning audit (meaning_*) is outside the four levels."
    ),
    "Summaries, intervals, paired contrasts and the selection are the task of p5_statistics_check.py.",
)


class Rejected(ValueError):
    """The input cannot be read as the two score files of one finished run."""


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


# The four levels, each recomputed from the recorded parts of one scores.jsonl line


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


def decomposition(row: dict, answered: bool) -> list[dict] | None:
    """The recorded atoms: numbered per claim, unlinked ones (claim U) without citations."""
    if not answered:
        need(row.get("atoms") is None, "a decomposition without an answer")
        return None
    atoms = part(row, "atoms", list, NONE)
    if atoms is None:
        return None
    need(atoms, "empty decomposition")
    count, cited = Counter(), {}
    for atom in atoms:
        claim = part(atom, "claim_id", str)
        need(claim == "U" or re.fullmatch(r"C[1-9][0-9]*", claim), "unexpected claim identifier")
        count[claim] += 1
        need(part(atom, "atom_id", str) == f"{claim}.{count[claim]}", "atoms are not numbered per claim")
        pages = part(atom, "pages", list)
        distinct = all(type(page) is str for page in pages) and len(set(pages)) == len(pages)
        need(distinct and cited.setdefault(claim, pages) == pages, "invalid citations of a claim")
        need(claim != "U" or not pages, "an unlinked atom carries citations")
    return atoms


def numbered(atoms: list[dict]) -> bool:
    """Whether the atoms belong to the claims C1 … Cm without an unlinked or skipped one."""
    claims = {atom["claim_id"] for atom in atoms}
    return claims == {f"C{number}" for number in range(1, len(claims) + 1)}


def content_level(row: dict, answered: bool) -> tuple[bool | None, bool]:
    """Level 2. Returns the content verdict and whether the decomposition was judged faithful."""
    result = part(row, "content_result", dict, NONE)
    if not (answered and row["answerable"]):
        need(result is None, "content judged without an answer to an answerable question")
        return None, False
    if result is None:
        return None, False
    criteria = part(result, "criteria", list)
    need(criteria, "content judged without a criterion")
    for number, item in enumerate(criteria, start=1):
        need(part(item, "id", str) == f"K{number}", "criterion identifiers are not K1, K2, …")
        need(part(item, "verdict", str) in CRITERION, "unknown criterion verdict")
    passed = part(result, "no_factual_error", bool) and all(item["verdict"] == "met" for item in criteria)
    need(part(result, "pass", bool) == passed, "content result differs from its criteria and error flag")
    return passed, part(result, "faithful_atoms", bool)


def projected(region: dict) -> None:
    """Normalized 0–1000 box to pixels: lower ends rounded down, upper ends rounded up."""
    width, height = part(region, "width_px", int), part(region, "height_px", int)
    small = part(region, "box_1000", list)
    need(len(small) == 4 and all(type(n) is int for n in small), "malformed normalized region")
    x0, y0, x1, y1 = small
    tight = 0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000 and small != [0, 0, 1000, 1000]
    need(tight and width > 0 and height > 0, "out-of-range or whole-page region")
    box = [x0 * width // 1000, y0 * height // 1000, -(-x1 * width // 1000), -(-y1 * height // 1000)]
    need(part(region, "box", list) == box, "pixel box is not the registered projection")


def evidence_level(row: dict, atoms: list[dict] | None) -> bool | None:
    """Level 3. Every atom supported on its own pages and every citation used within its claim."""
    result = part(row, "evidence_result", dict, NONE)
    if not atoms:
        need(result is None, "evidence judged without a decomposition")
        return None
    linked, unseen = part(row, "claims_linked", bool), part(row, "unseen_citations", bool)
    need(numbered(atoms) or not linked, "claims recorded as linked despite an unlinked or skipped claim")
    if result is None:
        return None
    judged = part(result, "atoms", list)
    same = len(judged) == len(atoms) and all(
        isinstance(a, dict) and all(a.get(key) == b[key] for key in ("atom_id", "claim_id", "pages"))
        for a, b in zip(judged, atoms)
    )
    need(same, "evidence does not cover exactly the decomposed atoms")
    used = defaultdict(set)
    for atom in judged:
        verdict, regions = part(atom, "verdict", str), part(atom, "regions", list)
        pages, missing = set(atom["pages"]), set(part(atom, "missing_pages", list))
        if verdict in UNJUDGED:  # No cited page is in the catalogue, so nothing was shown.
            unjudged = missing == pages and (verdict == "uncited") == (not pages)
            need(unjudged and not regions, "uncited or unknown-page outcome contradicts the citations")
        else:
            need(verdict in LOCATED + UNLOCATED, "unknown evidence verdict")
            need(missing < pages, "a judged atom without a known cited page")
            need(bool(regions) == (verdict in LOCATED), "verdict and number of regions contradict")
        for region in regions:
            page = part(region, "page_id", str)
            need(page in pages - missing, "a region outside the pages cited for its claim")
            projected(region)
            if verdict == "supported":
                used[atom["claim_id"]].add(page)
    unused = {a["claim_id"]: sorted(set(a["pages"]) - used[a["claim_id"]]) for a in judged}
    need(part(result, "unused_citations", dict) == unused, "unused citations differ from the regions")
    passed = all(atom["verdict"] == "supported" for atom in judged) and not any(unused.values())
    need(part(result, "pass", bool) == passed, "evidence result differs from its atoms and citations")
    return passed and linked and not unseen


def audience_level(row: dict, answered: bool) -> bool | None:
    """Level 4. Rated on every answer, independent of factual success."""
    result = part(row, "audience_result", dict, NONE)
    if result is None:
        return None
    need(answered, "audience judged without an answer")
    ratings = [part(result, key, bool) for key in ("language", "clarity", "framing")]
    need(part(result, "pass", bool) == all(ratings), "audience result differs from its three ratings")
    return all(ratings)


def judge_failures(row: dict, answered: bool, atoms: list[dict] | None) -> None:
    """A level has a judge error exactly if it was due and left no result; calls must fit both."""
    errors = row["judge_errors"]
    probe, evidence = row.get("abstention_result", ABSENT), row["evidence_result"]
    result = {  # Per level: ABSENT if not due, None if due and failed, otherwise the recorded result.
        "abstention": probe,
        "atomize": atoms if answered else ABSENT,
        "content": row["content_result"] if answered and row["answerable"] else ABSENT,
        "evidence": evidence if atoms else ABSENT,
        "audience": row["audience_result"] if answered else ABSENT,
    }
    failed = {layer for layer, value in result.items() if value is None}
    need(errors.keys() - {"meaning"} == failed, "judge errors do not match the levels without a result")
    calls = part(row, "judge_assignments", list)
    attempts = defaultdict(list)
    for call in calls:
        kind, error = part(call, "kind", str), part(call, "error", str, NONE)
        if kind in LAYERS:
            need(result[kind] is not ABSENT, "a judge call for a level that was not due")
            need(
                error is None or errors.get(kind) == error, "a failed judge call is not that level's error"
            )
            attempts[kind].append(error)
    # A returned JSON object can fail a later check, such as a pixel projection.
    # For evidence, earlier page groups can succeed before the first failed group.
    for kind in failed:
        outcomes = attempts.pop(kind, [])
        limit = 1
        if kind == "evidence":
            limit = len({tuple(sorted(a["pages"])) for a in atoms if a["pages"]})
        need(1 <= len(outcomes) <= limit, "missing or excessive calls for a failed level")
        last = None if errors[kind] in POSTCHECK.get(kind, set()) else errors[kind]
        need(outcomes == [None] * (len(outcomes) - 1) + [last], "wrong terminal call for a failed level")
    succeeded = Counter({kind: len(values) for kind, values in attempts.items()})
    expected = {layer: 1 for layer, value in result.items() if value is not None and value is not ABSENT}
    if evidence:  # One call per distinct set of cited pages, none for atoms without a known page.
        shown = [a for a in evidence["atoms"] if a["verdict"] not in UNJUDGED]
        expected["evidence"] = len({tuple(sorted(a["pages"])) for a in shown})
    need(+succeeded == +Counter(expected), "successful judge calls do not match the recorded results")
    group = row["judge_group"]
    providers = {call.get("provider") for call in calls}
    fits = group == "no_judge" or (len(providers) > 1 if group == "mixed" else group in providers)
    need(fits, "judge_group names a route without a judge call")


def recompute(row: dict) -> tuple[dict, list[str]]:
    """Derived columns of one question and the contradictions met on the way."""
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
    atoms = attempt(decomposition, row, answered)
    content = attempt(content_level, row, answered)
    evidence = attempt(evidence_level, row, atoms, default=ABSENT)
    audience = attempt(audience_level, row, answered, default=ABSENT)
    if not problems:
        attempt(judge_failures, row, answered, atoms)
    if choice:
        derived["decision"], derived["decision_reason"] = choice
    if content:
        derived["content_pass"] = content[0]
    if evidence is not ABSENT:
        derived["evidence_pass"] = evidence
    if audience is not ABSENT:
        derived["audience_pass"] = audience
    if choice and content and evidence is not ABSENT:
        if row["answerable"]:  # Decision, content, evidence and a faithful, exhaustive decomposition.
            derived["strict"] = bool(choice[0] and content[0] and evidence and content[1])
        else:  # A gap requires genuine abstention and nothing else.
            derived["strict"] = choice[0]
    if atoms and row.get("claims_linked") is False and numbered(atoms):
        problems.append(UNDERIVED)  # Not a deviation: the cause lies in the response.
    return derived, problems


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
    if header != list(COLUMNS) or any(len(row) != len(COLUMNS) for row in rows):
        raise Rejected(f"{path.name} does not have the sixteen registered columns in every row")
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
    strict, judge, status, other = Counter(), Counter(), Counter(), Counter()
    for row, line in zip(rows, table):
        name = code(row["question_id"])
        derived, problems = recompute(row)
        other["linked_not_derivable"] += UNDERIVED in problems
        for problem in problems:
            if problem != UNDERIVED:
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
        strict[f"{kind} questions"] += 1
        strict[f"{kind} strict"] += final["strict"] is True
        status[code(row["status"])] += 1
        judge.update(f"{code(layer)}/{code(reason)}" for layer, reason in row["judge_errors"].items())
        other["technical_failures"] += row["status"] in TECHNICAL
        other["judge_error_questions"] += bool(row["judge_errors"])
        other["incomplete_strict_measurement"] += bool(row["judge_errors"].keys() & set(DECIDING))
        other["unseen_citations"] += row.get("unseen_citations") is True
        content = row["content_result"] if isinstance(row["content_result"], dict) else {}
        other["unfaithful_decomposition"] += content.get("faithful_atoms") is False
    return {
        "check": "p5_level_check",
        "folder": folder.name,
        "questions": len(rows),
        "agreement": not found,
        "deviations": {text: names for text, names in sorted(found.items())},
        "levels": {column: dict(sorted(counter.items())) for column, counter in levels.items()},
        "strict": dict(sorted(strict.items())),
        "status": dict(sorted(status.items())),
        "judge_errors": dict(sorted(judge.items())),
        "counts": dict(sorted(other.items())),
        "notes": notes,
        "limits": list(LIMITS),
    }


def render(report: dict, limit: int = 8) -> str:
    lines = [f"P5 level check · {report['folder']} · {report['questions']} questions"]
    lines.append("AGREEMENT" if report["agreement"] else "DEVIATION")
    for text, names in report["deviations"].items():
        more = f" and {len(names) - limit} more" if len(names) > limit else ""
        lines.append(f"  ! {text} ({len(names)}): {', '.join(names[:limit])}{more}")
    lines.append("Recomputed from the recorded verdicts (measurement of the records, not of the answers):")
    for title in ("levels", "strict", "status", "judge_errors", "counts"):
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
