"""Independent offline recomputation of the P3 selection and the P5 per-question statistics.

Inputs are finished, accepted evaluation artifacts: ``manifest.json``, ``scores.tsv``, ``scores.jsonl``,
``response_audit.jsonl`` and ``summary.json`` of a P5 score run, ``deltas.jsonl``, ``preferences.jsonl`` and
``summary.json`` of a P5 comparison, the selection record and the receipts of one registered study phase.
The check rebuilds every denominator, the primary endpoint, the paired differences, the whole-family
percentile intervals and the P3 selection rule from the individual rows and compares them with the reported
summaries. It uses the tabular columns per question and nothing else: no question, answer, reference,
claim, atom, judge reason or image.

Two registered score schemas are read, recognized by the header of ``scores.tsv``:

    P5-v2   protocols/P5-v2.md: fifteen columns, primary endpoint ``correct``. A gap is correct by genuine
            abstention; an answerable question is correct when the decision is correct and every reference
            criterion is met (``content_pass``). ``evidence_pass`` and ``strict`` no longer exist.
    P5-v1   protocols/P5.md 1.3.1: sixteen columns, primary endpoint ``strict``, retained read-only for the
            original sealed runs. The P3 selection record and the phase receipts point to these runs, and
            P5-v2.md section 3 keeps them untouched. The P3 selection rule is registered on v1 strict.

One comparison, selection or phase never mixes the two schemas. By default no file that holds free text is opened: the rows come from
``scores.tsv``. With ``--json-rows`` the lines of ``scores.jsonl`` and ``preferences.jsonl`` are parsed as
well, reduced to the listed fields and compared; their other fields are dropped unseen. Nothing is written,
no model is called and no judgment is repeated. It needs the Python standard library only and shares no
code with the evaluator.

    python3 -B infra/p5_statistics_check.py score runs/eval-score-ID
    python3 -B infra/p5_statistics_check.py compare runs/eval-compare-ID
    python3 -B infra/p5_statistics_check.py select --score qwen4=runs/A --score inkling2=runs/B \\
        --score lfm3=runs/C --selected agent/models/SELECTED.yaml
    python3 -B infra/p5_statistics_check.py phase build/study/LOCK/dev

Exit status: 0 agreement, 1 reported statistics deviate, 2 input rejected as inconsistent,
3 agreement so far while registered measurements of the phase are still missing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import traceback
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from random import Random

# Registered constants of protocols/P5.md 1.3.1, protocols/P5-v2.md and protocols/P3.md 1.1.2, restated on purpose.
SEED = 20261213
REPLICATES = 10_000
MINIMUM_FAMILIES = 20
MARGIN = Fraction(5, 100)
CANDIDATES = ("qwen4", "inkling2", "lfm3")  # Registered order and the last tie-break.
TECHNICAL = ("abort", "error", "format", "missing", "duplicate")
FAILED_STATUS = TECHNICAL + ("identity_disclosure", "protocol_breach")
REPORTED_REASONS = FAILED_STATUS + (
    "invalid_abstention",
    "unverified_abstention",
    "gap_answer",
    "unnecessary_abstention",
)
AUDIENCES = ("expert", "patient")
COLUMNS = (  # P5-v2, the active schema.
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
COLUMNS_V1 = (  # P5 1.3.1, retained read-only for the original sealed runs.
    *COLUMNS[:9],
    "evidence_pass",
    "audience_pass",
    "skill_correct",
    "strict",
    *COLUMNS[12:],
)
SCHEMAS = {
    "P5-v2": {
        "columns": COLUMNS,
        "endpoint": "correct",
        "label": "Correct (P5 v2)",
        "judged": ("content_pass", "audience_pass"),
        "deciding": frozenset({"abstention", "content"}),  # Judge layers that can change correct.
        "foreign": ("strict", "evidence_pass"),
    },
    "P5-v1": {
        "columns": COLUMNS_V1,
        "endpoint": "strict",
        "label": "Strict success",
        "judged": ("content_pass", "evidence_pass", "audience_pass"),
        "deciding": frozenset({"abstention", "atomize", "content", "evidence"}),
        "foreign": ("correct",),
    },
}
DELTA_FIELDS = ("question_id", "family_id", "audience", "answerable", "baseline_route", "candidate_route")
DELTA_FIELDS += ("baseline", "candidate", "delta")
PREFERENCE_FIELDS = ("question_id", "family_id", "audience", "answerable", "equal_input_protocol")
PREFERENCE_FIELDS += ("preference", "reason", "skill_correct", "routing", "judge_group")
GENERATOR_NOTE = (
    "The protocol fixes the seed but no generator. Used here: CPython Mersenne Twister, one position "
    "floor(random() * families) per draw, families in sorted order, stream restarted for every interval."
)
_SHARED_LIMITS = (
    (
        "Whether every locked question is present needs the question file, which is never opened. Use "
        "--expect-questions, a sealed screen or the cross-arm comparison of a phase."
    ),
    "Responses, questions, references, journals, raw judge records, images and locks are never opened.",
    GENERATOR_NOTE,
    (
        "Agreement shows that the reported numbers follow from the rows. It validates neither the judge nor "
        "the answers and supports no clinical statement."
    ),
)
SCORE_LIMITS = {
    "P5-v2": (
        "Judge verdicts are taken as recorded. No judgment is repeated, recomputed or shown.",
        (
            "correct is checked against decision and content_pass. Whether content_pass equals 'every "
            "reference criterion met' lies in the judgment bodies; p5_level_check.py checks that."
        ),
        (
            "Not recomputed: criterion_counts, meaning, generator_metadata, judge_calls, judge_registration "
            "and the judge transport fields of summary.json."
        ),
        *_SHARED_LIMITS,
    ),
    "P5-v1": (
        "Judge verdicts are taken as recorded. No judgment is repeated, recomputed or shown.",
        (
            "strict is checked against decision, content_pass and evidence_pass. Faithful atomization lies in "
            "the judgment bodies and is visible here only as an upper count (changed_decomposition)."
        ),
        (
            "Not recomputed: criterion_counts, atom_counts, unassessed_atoms, answers_without_decomposition, "
            "unseen_citations, unlinked_answer, changed_decomposition, meaning, generator_metadata and the "
            "judge transport fields of summary.json."
        ),
        *_SHARED_LIMITS,
    ),
}
COMPARE_LIMITS = (
    "Both arms are taken from their score runs as recorded. No judgment or preference is repeated.",
    (
        "Equal-input proofs, packet digests, source rows, side allocation and routing are taken from "
        "preferences.jsonl as recorded. Their derivation from responses and traces is outside this check."
    ),
    "The registration of the contrast and the one-time reservation are outside this check.",
    GENERATOR_NOTE,
    "Intervals are descriptive safeguards without a power guarantee. Agreement is no proof of an effect.",
)
SELECTION_LIMITS = (
    "The seal, its reservation, generation manifests, protocol locks and time order are outside this check.",
    (
        "The registered upper bound counts every failed question with any judge error as a success. The "
        "reachable bound is a supplementary heuristic from the tabular columns, not part of the P3 rule."
    ),
    (
        "Winner invariance, overtake counts and paired contrasts between candidates are supplementary and "
        "descriptive. They carry no statistical confidence and no expert validation."
    ),
    "The comparison includes model, harness, quantization, transport and context handling together.",
    GENERATOR_NOTE,
)
_MISSING = object()
DEFECTS = (ArithmeticError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError)


class Rejected(ValueError):
    """The input is not a consistent, finished evaluation artifact."""


def need(condition, message: str) -> None:
    if not condition:
        raise Rejected(message)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def code(text) -> str:
    """Show identifiers and codes only. Anything that could be prose is withheld."""
    if isinstance(text, str) and re.fullmatch(r"[A-Za-z0-9_.:/+@=-]{1,96}", text):
        return text
    return "<withheld>"


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Rejected(f"Unreadable {path.name} ({type(error).__name__})") from None


def read_lines(path: Path, fields: tuple[str, ...], optional: tuple[str, ...] = ()) -> list[dict]:
    """Keep the named fields of each JSON line and drop every other field at once."""
    rows, number = [], 0
    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, start=1):
                if line.strip():
                    row = json.loads(line)
                    kept = {field: row[field] for field in fields}
                    kept.update({field: row[field] for field in optional if field in row})
                    rows.append(kept)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Rejected(f"{path.name} line {number}: unusable record ({type(error).__name__})") from None
    return rows


# Inputs


def schema_of(fields) -> str:
    """The registered schema whose columns a record or header carries, exactly for a header."""
    fields = list(fields)
    for name, schema in SCHEMAS.items():
        if fields == list(schema["columns"]):
            return name
    present = set(fields)
    found = [
        name
        for name, schema in SCHEMAS.items()
        if set(schema["columns"]) <= present and not present & set(schema["foreign"])
    ]
    need(len(found) == 1, "The record carries neither the P5-v2 nor the P5-v1 columns")
    return found[0]


def schema_name(rows: list[dict]) -> str:
    names = {row["schema"] for row in rows}
    need(len(names) == 1, "P5-v1 and P5-v2 score rows are mixed")
    return names.pop()


def endpoint(rows: list[dict]) -> str:
    """The primary endpoint column of the rows: strict under P5-v1, correct under P5-v2."""
    return SCHEMAS[schema_name(rows)]["endpoint"]


def score_row(raw: dict, source: str, schema: str | None = None) -> dict:
    """Validate the tabular columns of one question under its registered schema."""
    schema = schema or schema_of(raw)
    spec = SCHEMAS[schema]
    row = {column: raw[column] for column in spec["columns"]}
    for column in ("question_id", "family_id", "status", "decision_reason", "judge_group"):
        need(isinstance(row[column], str) and row[column], f"{source}: invalid {column}")
    need(row["audience"] in AUDIENCES, f"{source}: invalid audience")
    need(row["model"] is None or isinstance(row["model"], str), f"{source}: invalid model")
    for column in ("answerable", "decision", spec["endpoint"]):
        need(type(row[column]) is bool, f"{source}: invalid {column}")
    for column in (*spec["judged"], "skill_correct"):
        need(row[column] is None or type(row[column]) is bool, f"{source}: invalid {column}")
    seconds = row["elapsed_seconds"]
    timed = type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0
    need(seconds is None or timed, f"{source}: invalid elapsed_seconds")
    row["elapsed_seconds"] = None if seconds is None else Fraction(seconds)
    errors = row["judge_errors"]
    typed = isinstance(errors, dict) and all(isinstance(reason, str) for reason in errors.values())
    need(typed, f"{source}: invalid judge_errors")
    row["schema"] = schema
    return row


def table_rows(path: Path) -> list[dict]:
    """scores.tsv writes booleans as 0 and 1, undefined cells empty and judge errors as JSON."""
    flag = {"0": False, "1": True}
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            records = list(reader)
    except (OSError, ValueError, csv.Error) as error:
        raise Rejected(f"Unreadable {path.name} ({type(error).__name__})") from None
    header = list(reader.fieldnames or ())
    known = [name for name, spec in SCHEMAS.items() if header == list(spec["columns"])]
    need(known, "scores.tsv has neither the P5-v2 nor the P5-v1 columns")
    schema = known[0]
    spec = SCHEMAS[schema]
    rows = []
    for number, record in enumerate(records, start=2):
        source = f"scores.tsv row {number}"
        need(None not in record and None not in record.values(), f"{source}: wrong number of cells")
        raw = dict(record)
        try:
            for column in ("answerable", "decision", spec["endpoint"]):
                raw[column] = flag[raw[column]]
            for column in (*spec["judged"], "skill_correct"):
                raw[column] = flag[raw[column]] if raw[column] else None
            raw["model"] = raw["model"] or None
            raw["elapsed_seconds"] = float(raw["elapsed_seconds"]) if raw["elapsed_seconds"] else None
            raw["judge_errors"] = json.loads(raw["judge_errors"])
        except (KeyError, ValueError):
            raise Rejected(f"{source}: malformed cell") from None
        rows.append(score_row(raw, source, schema))
    return rows


def load_manifest(folder: Path, kind: str, files: tuple[str, ...] = ()) -> dict:
    """Accept only a finished original run whose named result files match its manifest."""
    need((folder / "manifest.json").is_file(), f"No finished run at {folder.name}")
    manifest = read_json(folder / "manifest.json")
    need(isinstance(manifest, dict) and isinstance(manifest.get("parameters"), dict), "Invalid manifest")
    found = manifest.get("kind")
    hint = ". Pass the original run, its replay is byte-identical" if found == "replay" else ""
    need(found == kind, f"{folder.name} is not a {kind} run{hint}")
    need(manifest.get("abort") is None and manifest.get("finished"), f"{folder.name} did not finish")
    need(manifest.get("run_id") == folder.resolve().name, "Run identity differs from its folder")
    need(manifest.get("seed") == SEED, "Seed differs from P5")
    need(isinstance(manifest.get("outputs_sha256"), dict), "Manifest lists no output digests")
    for name in files:
        path = folder / name
        recorded = manifest["outputs_sha256"].get(name)
        intact = path.is_file() and not path.is_symlink() and recorded == digest(path)
        need(intact, f"{folder.name}/{name} is missing or was changed after the run")
    return manifest


def load_score(folder: Path, tabular_only: bool = False) -> dict:
    """Rows, summary and audit counts of one score run. scores.tsv is the row source."""
    files = ("summary.json", "scores.tsv", "response_audit.jsonl")
    files += () if tabular_only else ("scores.jsonl",)
    manifest = load_manifest(folder, "score", files)
    judge = manifest["parameters"].get("judge")
    need(
        isinstance(judge, dict)
        and judge.get("seed") == SEED
        and judge.get("bootstrap_replicates") == REPLICATES
        and judge.get("minimum_families") == MINIMUM_FAMILIES
        and judge.get("noninferiority_margin") == float(MARGIN),
        "Seed, replicate count, family threshold or margin differ from P5",
    )
    rows = table_rows(folder / "scores.tsv")
    need(rows, "scores.tsv holds no question")
    schema = rows[0]["schema"]
    if manifest["parameters"].get("rescore_protocol") == "P5-v2":
        need(
            schema == "P5-v2", "The run records rescore_protocol P5-v2 but scores.tsv has the P5-v1 columns"
        )
    need(len({row["question_id"] for row in rows}) == len(rows), "scores.tsv repeats a question")
    mismatches = []
    if not tabular_only:
        columns, foreign = SCHEMAS[schema]["columns"], SCHEMAS[schema]["foreign"]
        raw = read_lines(folder / "scores.jsonl", columns, optional=foreign)
        need(
            not any(field in item for item in raw for field in foreign),
            f"scores.jsonl carries fields of another schema than the {schema} columns of scores.tsv",
        )
        lines = [
            score_row(item, f"scores.jsonl line {number}", schema) for number, item in enumerate(raw, 1)
        ]
        same_order = [row["question_id"] for row in lines] == [row["question_id"] for row in rows]
        need(same_order, "scores.tsv and scores.jsonl list different questions")
        for column in columns[1:]:
            differing = [
                a["question_id"] for a, b in zip(rows, lines, strict=True) if a[column] != b[column]
            ]
            if differing:
                mismatches.append(f"scores.tsv and scores.jsonl differ in {column}: {listed(differing)}")
    summary = read_json(folder / "summary.json")
    need(isinstance(summary, dict), "Invalid summary.json")
    audit = Counter(code(row["reason"]) for row in read_lines(folder / "response_audit.jsonl", ("reason",)))
    return {
        "folder": folder,
        "name": manifest["run_id"],
        "schema": schema,
        "manifest": manifest,
        "parameters": manifest["parameters"],
        "rows": rows,
        "summary": summary,
        "audit": audit,
        "mismatches": mismatches,
        "digests": {name: manifest["outputs_sha256"][name] for name in files},
    }


def listed(identifiers: list[str], limit: int = 5) -> str:
    shown = ", ".join(code(item) for item in identifiers[:limit])
    more = f" and {len(identifiers) - limit} more" if len(identifiers) > limit else ""
    return f"{len(identifiers)} questions ({shown}{more})"


# Statistics


@lru_cache(maxsize=4)
def draws(families: int) -> tuple[tuple[int, ...], ...]:
    """Resampled family positions. Every interval restarts the same seeded stream."""
    generator = Random(SEED)
    return tuple(
        tuple(int(generator.random() * families) for _ in range(families)) for _ in range(REPLICATES)
    )


def quantile(ordered: list, p: Fraction):
    """Linear interpolation between adjacent order statistics, exact in rational arithmetic."""
    at = (len(ordered) - 1) * p
    low, high = math.floor(at), math.ceil(at)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def family_bootstrap(observations) -> dict:
    """Question-weighted mean of (family, value) with a percentile interval over whole families.

    Each replicate draws as many families as observed, with replacement, keeps every question of a drawn
    family with multiplicity and divides the resampled total by the resampled number of questions.
    """
    groups: dict[str, list[Fraction]] = {}
    for family, value in observations:
        groups.setdefault(family, []).append(Fraction(value))
    totals = [sum(groups[family], Fraction(0)) for family in sorted(groups)]
    sizes = [len(groups[family]) for family in sorted(groups)]
    n, families = sum(sizes), len(sizes)
    result = {
        "estimate": sum(totals, Fraction(0)) / n if n else None,
        "n": n,
        "families": families,
        "ci95": None,
        "replicates": 0,
        "seed": SEED,
        "descriptive_only": True,
        "degenerate": None,
    }
    if families < 2:
        return result
    scale = math.lcm(*(total.denominator for total in totals))
    weights = [int(total * scale) for total in totals]
    tally: Counter = Counter()
    for pick in draws(families):
        tally[sum(map(weights.__getitem__, pick)), sum(map(sizes.__getitem__, pick))] += 1
    distinct = sorted((Fraction(total, size * scale), count) for (total, size), count in tally.items())
    ordered = [value for value, count in distinct for _ in range(count)]
    low, high = quantile(ordered, Fraction(25, 1000)), quantile(ordered, Fraction(975, 1000))
    result.update(
        ci95=[low, high],
        replicates=REPLICATES,
        degenerate=low == high,
        descriptive_only=families < MINIMUM_FAMILIES or low == high,
    )
    return result


def rate(count: int, total: int) -> dict:
    return {"count": count, "denominator": total, "rate": Fraction(count, total) if total else None}


def endpoint_interval(rows: list[dict], field: str) -> dict:
    """Family interval of the primary endpoint (strict or correct) over the given rows."""
    return family_bootstrap((row["family_id"], int(row[field])) for row in rows)


def by_route(rows: list[dict], initial: str, field: str) -> dict:
    """Descriptive estimates per judge route and without questions that met the fallback."""

    def estimate(subset):
        rated = [(row["family_id"], row[field]) for row in subset if row[field] is not None]
        return {
            "questions": len(subset),
            "unrated": len(subset) - len(rated),
            "estimate": family_bootstrap(rated),
        }

    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["judge_group"], []).append(row)
    return {
        "descriptive_only": True,
        "endpoint": field,
        "by_group": {name: estimate(groups[name]) for name in sorted(groups)},
        "excluding_fallback": estimate(
            [row for row in rows if row["judge_group"] in (initial, "no_judge")]
        ),
    }


def summarize(rows: list[dict], initial: str) -> dict:
    """Every question stays in its denominator, whatever happened to its answer or its judgment."""
    schema = schema_name(rows)
    field = SCHEMAS[schema]["endpoint"]
    answerable = [row for row in rows if row["answerable"]]
    gaps = [row for row in rows if not row["answerable"]]
    reasons = Counter(row["decision_reason"] for row in rows)
    times = sorted(row["elapsed_seconds"] for row in rows if row["elapsed_seconds"] is not None)
    middle = len(times) // 2
    readers = {}
    for audience in AUDIENCES:
        subset = [row for row in answerable if row["audience"] == audience]
        routed = [row for row in subset if row["skill_correct"] is not None]
        readers[audience] = {
            field: endpoint_interval(subset, field),
            "audience_success": rate(sum(row["audience_pass"] is True for row in subset), len(subset)),
            "skill_correct": rate(sum(row["skill_correct"] for row in routed), len(routed)),
        }
    judge_errors = Counter(
        f"{layer}/{reason}" for row in rows for layer, reason in row["judge_errors"].items()
    )
    summary = {
        "n": len(rows),
        "families": len({row["family_id"] for row in rows}),
        field: endpoint_interval(rows, field),
        f"{field}_count": sum(row[field] for row in rows),
        f"{field}_answerable": endpoint_interval(answerable, field),
        "decision": rate(reasons["correct"], len(rows)),
        "gap_answer": rate(reasons["gap_answer"], len(gaps)),
        "correct_abstention": rate(sum(row[field] for row in gaps), len(gaps)),
        "unnecessary_abstention": rate(reasons["unnecessary_abstention"], len(answerable)),
        "decision_counts": dict(reasons),
        "error_counts": {reason: reasons[reason] for reason in REPORTED_REASONS},
        "content_success": rate(sum(row["content_pass"] is True for row in answerable), len(answerable)),
        "judge_errors": dict(judge_errors),
        "judge_error_questions": sum(bool(row["judge_errors"]) for row in rows),
        "answerable_by_audience": readers,
        "elapsed_seconds": {
            "n": len(times),
            "missing": len(rows) - len(times),
            "median": (times[middle] + times[-middle - 1]) / 2 if times else None,
            "p95": quantile(times, Fraction(95, 100)) if times else None,
            "total_observed": sum(times, Fraction(0)) if times else None,
        },
        "route_sensitivity": by_route(rows, initial, field),
    }
    if schema == "P5-v1":
        passed = sum(row["evidence_pass"] is True for row in answerable)
        summary["evidence_success"] = rate(passed, len(answerable))
    return summary


def row_findings(rows: list[dict]) -> tuple[list[str], int]:
    """Internal contradictions of single rows, and failures explained only by decomposition fidelity.

    The fidelity count exists under P5-v1 only. P5-v2 defines correct exactly, so it is always zero there.
    """
    if not rows:
        return [], 0
    schema = schema_name(rows)
    if schema == "P5-v2":
        return v2_findings(rows), 0
    found: dict[str, list[str]] = {}
    fidelity = 0
    for row in rows:
        status, reason, answerable = row["status"], row["decision_reason"], row["answerable"]
        if status == "answered":
            allowed = {"correct" if answerable else "gap_answer"}
        elif status == "insufficient":
            allowed = {"unnecessary_abstention" if answerable else "correct"}
        elif status == "invalid_abstention":
            allowed = {"unverified_abstention", "invalid_abstention" if answerable else "gap_answer"}
        else:
            allowed = {status} if status in FAILED_STATUS else set()
        components = row["decision"] and row["content_pass"] is True and row["evidence_pass"] is True
        problems = {
            "status and decision_reason contradict each other": reason not in allowed,
            "decision is not exactly the reason correct": row["decision"] != (reason == "correct"),
            "strict differs from a correct abstention on a gap": not answerable
            and row["strict"] != row["decision"],
            "strict success without correct decision, content and evidence": answerable
            and row["strict"]
            and not components,
            "judged layers on an answer that was never assessed": status != "answered"
            and any(row[layer] is not None for layer in ("content_pass", "evidence_pass", "audience_pass")),
            "content judged on a gap": not answerable and row["content_pass"] is not None,
            "unverified abstention without a recorded abstention judge error": (
                reason == "unverified_abstention" and "abstention" not in row["judge_errors"]
            ),
        }
        for text, present in problems.items():
            if present:
                found.setdefault(text, []).append(row["question_id"])
        fidelity += bool(answerable and components and not row["strict"])
    return [f"rows: {text}: {listed(ids)}" for text, ids in found.items()], fidelity


def allowed_reasons(status: str, answerable: bool) -> set[str]:
    """Decision reasons that the P5 decision level allows for a recorded status."""
    if status == "answered":
        return {"correct" if answerable else "gap_answer"}
    if status == "insufficient":
        return {"unnecessary_abstention" if answerable else "correct"}
    if status == "invalid_abstention":
        return {"unverified_abstention", "invalid_abstention" if answerable else "gap_answer"}
    return {status} if status in FAILED_STATUS else set()


def v2_findings(rows: list[dict]) -> list[str]:
    """Row contradictions under protocols/P5-v2.md section 2.

    correct on a gap is the decision alone (genuine abstention). correct on an answerable question is a
    correct decision together with content_pass, which means every reference criterion is met. A content
    verdict exists only for an answered, answerable question, and a missing one needs a content judge error.
    """
    found: dict[str, list[str]] = {}
    for row in rows:
        status, reason, answerable = row["status"], row["decision_reason"], row["answerable"]
        answered = status == "answered"
        errors = row["judge_errors"]
        problems = {
            "status and decision_reason contradict each other": reason
            not in allowed_reasons(status, answerable),
            "decision is not exactly the reason correct": row["decision"] != (reason == "correct"),
            "correct differs from a correct abstention on a gap": not answerable
            and row["correct"] != row["decision"],
            "correct differs from a correct decision with every criterion met": answerable
            and row["correct"] != (row["decision"] and row["content_pass"] is True),
            "judged layers on an answer that was never assessed": not answered
            and any(row[layer] is not None for layer in ("content_pass", "audience_pass")),
            "content judged on a gap": not answerable and row["content_pass"] is not None,
            "content verdict and content judge error contradict each other": answerable
            and answered
            and (row["content_pass"] is None) != ("content" in errors),
            "unverified abstention without a recorded abstention judge error": (
                reason == "unverified_abstention" and "abstention" not in errors
            ),
        }
        for text, present in problems.items():
            if present:
                found.setdefault(text, []).append(row["question_id"])
    return [f"rows: {text}: {listed(ids)}" for text, ids in found.items()]


def still_possible(row: dict) -> bool:
    """A failed question that another outcome of a failed deciding judge call could turn into a success."""
    spec = SCHEMAS[row["schema"]]
    if row[spec["endpoint"]] or not spec["deciding"] & row["judge_errors"].keys():
        return False
    if not row["answerable"]:
        return row["decision_reason"] == "unverified_abstention"
    return (
        row["status"] == "answered"
        and row["content_pass"] is not False
        and row.get("evidence_pass") is not False
    )


def pair_rows(baseline: list[dict], candidate: list[dict]) -> list[tuple[dict, dict]]:
    """Match by question and require the same family, audience and answerability."""
    left = {row["question_id"]: row for row in baseline}
    right = {row["question_id"]: row for row in candidate}
    need(left.keys() == right.keys(), "The two arms hold different questions")
    schema_name([*baseline, *candidate])  # Both arms under one schema.
    pairs = [(left[question], right[question]) for question in sorted(left)]
    matched = all(x[key] == y[key] for x, y in pairs for key in ("family_id", "audience", "answerable"))
    need(matched, "The two arms differ in family, audience or answerability")
    return pairs


def paired(pairs: list[tuple[dict, dict]]) -> dict:
    """Candidate minus baseline per question, always over the complete denominator."""
    field = endpoint([row for pair in pairs for row in pair]) if pairs else "correct"
    deltas = [(x["family_id"], int(y[field]) - int(x[field])) for x, y in pairs]
    return {
        **family_bootstrap(deltas),
        "baseline": sum(x[field] for x, _ in pairs),
        "candidate": sum(y[field] for _, y in pairs),
        "improved": sum(delta == 1 for _, delta in deltas),
        "worsened": sum(delta == -1 for _, delta in deltas),
    }


def comparison(pairs: list[tuple[dict, dict]], initial: str) -> dict:
    key = endpoint([row for pair in pairs for row in pair]) + "_delta"
    timed = [
        (x["family_id"], y["elapsed_seconds"] - x["elapsed_seconds"])
        for x, y in pairs
        if x["elapsed_seconds"] is not None and y["elapsed_seconds"] is not None
    ]
    routes: dict[tuple[str, str], list] = {}
    for x, y in pairs:
        routes.setdefault((x["judge_group"], y["judge_group"]), []).append((x, y))
    unaffected = [(x, y) for x, y in pairs if {x["judge_group"], y["judge_group"]} <= {initial, "no_judge"}]
    return {
        key: paired(pairs),
        "direction": "candidate_minus_baseline",
        "answerable": paired([(x, y) for x, y in pairs if x["answerable"]]),
        "gaps": paired([(x, y) for x, y in pairs if not x["answerable"]]),
        "elapsed_seconds_delta_observed": family_bootstrap(timed),
        "missing_latency_pairs": len(pairs) - len(timed),
        "decision_transitions": dict(Counter(f"{x['status']}_to_{y['status']}" for x, y in pairs)),
        "route_sensitivity": {
            "descriptive_only": True,
            "endpoint": key,
            "by_group": [
                {"baseline_route": a, "candidate_route": b, "delta": paired(routes[a, b])}
                for a, b in sorted(routes)
            ],
            "excluding_fallback": paired(unaffected),
        },
    }


def noninferiority(pairs: list, ratings: list[dict], audited: bool) -> dict:
    """With minus without. A positive signal needs complete inputs, audit, families and variation."""
    delta = paired(pairs)
    limits = []
    if not audited or any(
        layer != "audience" for pair in pairs for row in pair for layer in row["judge_errors"]
    ):
        limits.append("incomplete_audit")
    if len(ratings) != len(pairs) or not all(item["equal_input_protocol"] for item in ratings):
        limits.append("unverified_inputs")
    if delta["families"] < MINIMUM_FAMILIES:
        limits.append("few_families")
    if delta["degenerate"] or not delta["ci95"]:
        limits.append("uninformative_interval")
    met = "criterion_met" if not limits and delta["ci95"][0] > -MARGIN else "criterion_not_met"
    return {
        "delta": delta,
        "margin": MARGIN,
        "result": "inconclusive" if limits else met,
        "limitations": limits,
    }


def skill_summary(pairs: list, ratings: list[dict], audited: bool) -> dict:
    """Writing comparison on answerable questions, per audience and pooled."""
    blocked = Counter(
        item.get("source_error_type") for item in ratings if item["reason"] == "source_not_completed"
    )
    result = {
        "source_not_completed_all_questions": sum(blocked.values()),
        "source_errors_all_questions": dict(blocked),
    }
    for group in ("all", *AUDIENCES):
        subset = [(x, y) for x, y in pairs if x["answerable"] and group in ("all", x["audience"])]
        chosen = [item for item in ratings if item["answerable"] and group in ("all", item["audience"])]
        rated = [
            (item["family_id"], item["preference"]) for item in chosen if item["preference"] is not None
        ]
        observed = [item for item in chosen if item["routing"] != "unobservable"]
        result[group] = {
            "noninferiority": noninferiority(subset, chosen, audited),
            "candidate_preference": family_bootstrap(rated),
            "coverage": Fraction(len(rated), len(chosen)) if chosen else None,
            "routing": dict(Counter(item["routing"] for item in chosen)),
            "unverified_pairs": sum(item["reason"] == "unverified_pair" for item in chosen),
            "source_not_completed": sum(item["reason"] == "source_not_completed" for item in chosen),
            "wins": sum(value == 1 for _, value in rated),
            "ties": sum(value == Fraction(1, 2) for _, value in rated),
            "losses": sum(value == 0 for _, value in rated),
            "unrated": dict(Counter(item["reason"] for item in chosen if item["reason"])),
            "skill_correct_observed": family_bootstrap(
                (item["family_id"], int(item["skill_correct"])) for item in observed
            ),
            "skill_correct": family_bootstrap(
                (item["family_id"], int(item["skill_correct"])) for item in chosen
            ),
        }
    result["both_audiences_meet_criterion"] = all(
        result[group]["noninferiority"]["result"] == "criterion_met" for group in AUDIENCES
    )
    return result


def load_preferences(path: Path, pairs: list) -> tuple[list[dict], list[str]]:
    """Typed preference rows without their judgments, and contradictions within single rows."""
    ratings = read_lines(path, PREFERENCE_FIELDS, optional=("source_error_type",))
    found: dict[str, list[str]] = {}
    need(len(ratings) == len(pairs), "preferences.jsonl does not hold one row per pair")
    for item, (x, y) in zip(ratings, pairs, strict=True):
        source = f"preferences.jsonl {code(item['question_id'])}"
        same = all(item[key] == x[key] for key in ("question_id", "family_id", "audience", "answerable"))
        need(same, f"{source}: not the question of this pair")
        for key in ("equal_input_protocol", "skill_correct"):
            need(type(item[key]) is bool, f"{source}: invalid {key}")
        need(
            isinstance(item["routing"], str) and isinstance(item["judge_group"], str), f"{source}: routing"
        )
        value, reason = item["preference"], item["reason"]
        need(reason is None or isinstance(reason, str), f"{source}: invalid reason")
        need(
            value is None or (type(value) in (int, float) and value in (0, 0.5, 1)), f"{source}: preference"
        )
        item["preference"] = None if value is None else Fraction(value)
        answered = x["status"] == y["status"] == "answered"
        if not item["equal_input_protocol"]:
            expected = reason in ("unverified_pair", "source_not_completed")
        elif not x["answerable"]:
            expected = reason == "gap"
        elif not answered:
            expected = reason == "missing_answer"
        else:
            expected = reason is None or reason == "unassessable" or reason.startswith("judge_error/")
        problems = {
            "a rated pair needs equal inputs, an answerable question and two answers": (
                value is not None and not (item["equal_input_protocol"] and x["answerable"] and answered)
            ),
            "exactly one of preference and reason must be set": (value is None) == (reason is None),
            "reason contradicts inputs, answerability or answer status": not expected,
            "skill_correct differs from routing": item["skill_correct"] != (item["routing"] == "correct"),
        }
        for text, present in problems.items():
            if present:
                found.setdefault(text, []).append(item["question_id"])
    return ratings, [f"preferences: {text}: {listed(ids)}" for text, ids in found.items()]


# Comparison with the reported artifacts


def agree(reported, expected) -> bool:
    """Integers, flags and codes must match exactly, measured values to nine significant digits."""
    if isinstance(expected, Fraction):
        if type(reported) not in (int, float) or not math.isfinite(reported):
            return False
        return math.isclose(reported, expected, rel_tol=1e-9, abs_tol=1e-12)
    return type(reported) is type(expected) and reported == expected


def show(value) -> str:
    if value is _MISSING:
        return "nothing"
    if isinstance(value, Fraction):
        return f"{float(value):.12g}"
    if isinstance(value, str):
        return code(value)
    if value is None or type(value) in (bool, int, float):
        return json.dumps(value)
    return f"<{type(value).__name__}>"


def walk(label: str, reported, expected, deviations: list[str], *, partial: bool = False) -> int:
    """Compare a reported structure with the recomputed one. Return the number of compared values."""
    if isinstance(expected, dict):
        if not isinstance(reported, dict):
            deviations.append(f"{label}: reported {show(reported)}, recomputed an object")
            return 1
        for key in sorted(reported.keys() - expected.keys()) if not partial else ():
            deviations.append(f"{label}.{code(key)}: reported but not recomputed")
        return sum(
            walk(f"{label}.{code(key)}", reported.get(key, _MISSING), value, deviations)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        if not isinstance(reported, list) or len(reported) != len(expected):
            deviations.append(f"{label}: reported {show(reported)}, recomputed {len(expected)} entries")
            return 1
        return sum(
            walk(f"{label}[{i}]", item, value, deviations)
            for i, (item, value) in enumerate(zip(reported, expected, strict=True))
        )
    if not agree(reported, expected):
        deviations.append(f"{label}: reported {show(reported)}, recomputed {show(expected)}")
    return 1


def brief(estimate: dict) -> dict:
    keys = ("estimate", "ci95", "n", "families", "descriptive_only")
    return {key: estimate[key] for key in keys}


def signature(rows: list[dict]) -> str:
    """Digest of the question list with family, audience and answerability, for cross-arm checks."""
    identity = sorted((r["question_id"], r["family_id"], r["audience"], r["answerable"]) for r in rows)
    return sha256(json.dumps(identity).encode()).hexdigest()


def run_notes(manifest: dict, schema: str) -> list[str]:
    notes = []
    if manifest.get("dirty"):
        notes.append("The run manifest records a dirty working tree.")
    if manifest.get("version") != "P5-1.3.1":
        found = code(manifest.get("version"))
        notes.append(f"The run records evaluator version {found}. This check restates P5 1.3.1 and P5-v2.")
    rescored = (manifest.get("parameters") or {}).get("rescore_protocol")
    if schema == "P5-v2" and rescored == "P5-v2":
        source = code((manifest.get("parameters") or {}).get("rescore_from"))
        notes.append(f"Offline P5-v2 rescore of {source}, checked under protocols/P5-v2.md.")
    elif schema == "P5-v2":
        notes.append("P5-v2 columns without a recorded rescore: checked under protocols/P5-v2.md.")
    else:
        notes.append("P5-v1 columns: checked under protocols/P5.md 1.3.1 (strict), not under P5-v2.")
    return notes


def score_report(run: dict, expect_questions: int | None = None) -> dict:
    rows, summary, parameters = run["rows"], run["summary"], run["parameters"]
    schema = schema_name(rows)
    field = SCHEMAS[schema]["endpoint"]
    deviations, notes = list(run["mismatches"]), run_notes(run["manifest"], schema)
    findings, fidelity = row_findings(rows)
    deviations += findings
    initial = parameters.get("judge_provider")
    need(isinstance(initial, str) and initial, "The run names no registered judge route")
    expected = summarize(rows, initial)
    models = sorted({row["model"] for row in rows if row["model"]})
    need(len(models) <= 1, "More than one generator in one arm")
    expected.update(
        generator=models[0] if models else None,
        response_audit_entries=sum(run["audit"].values()),
        complete_judgments=not run["audit"] and not expected["judge_errors"],
    )
    cells = walk("summary.json", summary, expected, deviations, partial=True)

    switched = parameters.get("judge_switch") is not None
    routes = {initial, "no_judge"} | ({parameters.get("judge_fallback"), "mixed"} if switched else set())
    foreign = [row["question_id"] for row in rows if row["judge_group"] not in routes]
    if foreign:
        deviations.append(f"rows: judge route outside the recorded registration: {listed(foreign)}")
    if run["audit"]["duplicate"] != expected["error_counts"]["duplicate"]:
        deviations.append("response_audit.jsonl: duplicate entries differ from the duplicate rows")
    changed = summary.get("changed_decomposition")
    if schema == "P5-v1" and fidelity > (changed if type(changed) is int else 0):
        deviations.append(
            f"rows: {fidelity} strict failures have a correct decision, content and evidence, "
            f"more than changed_decomposition = {show(changed)} can explain"
        )
    if expect_questions is not None and len(rows) != expect_questions:
        deviations.append(f"rows: {len(rows)} questions scored, {expect_questions} expected")
    if not run["digests"].get("scores.jsonl"):
        notes.append("scores.jsonl was not opened and not compared with scores.tsv. --json-rows does that.")
    if expected[field]["families"] < MINIMUM_FAMILIES:
        notes.append(f"Fewer than {MINIMUM_FAMILIES} families. Every interval is descriptive.")
    unresolved = sum(not row[field] and bool(row["judge_errors"]) for row in rows)
    if unresolved:
        notes.append(
            f"{unresolved} failed questions carry a judge error. They count as failures and the "
            "measurement is incomplete."
        )
    answerable = [row for row in rows if row["answerable"]]
    return {
        "check": "score",
        "schema": schema,
        "endpoint": field,
        "run": run["name"],
        "commit": run["manifest"].get("commit"),
        "generator": expected["generator"],
        "verdict": "deviations" if deviations else "agreement",
        "inputs_sha256": run["digests"],
        "questions_sha256": signature(rows),
        "counts": {
            "questions": len(rows),
            "families": expected["families"],
            "answerable": len(answerable),
            "gaps": len(rows) - len(answerable),
            **{a: sum(row["audience"] == a for row in rows) for a in AUDIENCES},
            field: expected[f"{field}_count"],
            f"{field}_answerable": sum(row[field] for row in answerable),
            "technical_failures": {reason: expected["error_counts"][reason] for reason in TECHNICAL},
            "other_failures": {
                reason: count
                for reason, count in sorted(expected["decision_counts"].items())
                if reason != "correct" and reason not in TECHNICAL
            },
            "judge_error_questions": expected["judge_error_questions"],
            "failed_with_judge_error": unresolved,
            "failed_but_still_possible": sum(still_possible(row) for row in rows),
            "failed_only_by_decomposition": fidelity,
            "missing_latency": expected["elapsed_seconds"]["missing"],
        },
        "primary": {
            field: brief(expected[field]),
            f"{field}_answerable": brief(expected[f"{field}_answerable"]),
            "correct_abstention": expected["correct_abstention"],
            **{f"{field}_{a}": brief(expected["answerable_by_audience"][a][field]) for a in AUDIENCES},
        },
        "checked": {"rows": len(rows), "summary_values": cells},
        "deviations": deviations,
        "notes": notes,
        "not_verifiable": list(SCORE_LIMITS[schema]),
    }


def compare_report(folder: Path, arms: dict[str, dict], tabular_only: bool = False) -> dict:
    """One comparison run against the two score runs it was computed from."""
    parameters = load_manifest(folder, "compare")["parameters"]
    skills = parameters.get("skills")
    need(type(skills) is bool, "The comparison does not record its skills flag")
    files = ("deltas.jsonl", "summary.json") + (
        ("preferences.jsonl",) if skills and not tabular_only else ()
    )
    manifest = load_manifest(folder, "compare", files)
    bound = manifest.get("inputs_sha256") or {}
    transitive = []
    for role, arm in arms.items():
        need(parameters.get(role) == arm["name"], f"{role} is not the score run named by the comparison")
        for name in ("manifest.json", "summary.json") + (() if tabular_only else ("scores.jsonl",)):
            listed_as = [v for key, v in bound.items() if Path(key).parts[-2:] == (arm["name"], name)]
            if name == "summary.json" and not listed_as:
                # The offline P5-v2 rescore binds the arm manifest only. That manifest lists the summary
                # digest, which load_score has verified, so the summary is bound one step removed.
                transitive.append(role)
                continue
            need(
                listed_as == [digest(arm["folder"] / name)], f"{role} {name} is not bound by the comparison"
            )
    headers = [arms[role]["parameters"] for role in ("baseline", "candidate")]
    initial = parameters.get("judge_provider")
    need(
        all(header.get(key) == headers[0].get(key) for header in headers for key in ("split", "judge"))
        and all(header.get("judge_provider") == initial for header in headers),
        "The arms differ in split, judge settings or registered route",
    )
    pairs = pair_rows(arms["baseline"]["rows"], arms["candidate"]["rows"])
    schema = schema_name([*arms["baseline"]["rows"], *arms["candidate"]["rows"]])
    field = SCHEMAS[schema]["endpoint"]
    deviations, notes = [], run_notes(manifest, schema)
    if transitive:
        notes.append(
            "summary.json of the "
            + " and ".join(transitive)
            + " arm is bound through the arm manifest only, not listed in the comparison manifest."
        )
    expected = comparison(pairs, initial)
    complete = all(arm["summary"].get("complete_judgments") is True for arm in arms.values())

    reported_rows = read_lines(folder / "deltas.jsonl", DELTA_FIELDS)
    rebuilt = [
        {
            **{key: x[key] for key in DELTA_FIELDS[:4]},
            "baseline_route": x["judge_group"],
            "candidate_route": y["judge_group"],
            "baseline": x[field],
            "candidate": y[field],
            "delta": int(y[field]) - int(x[field]),
        }
        for x, y in pairs
    ]
    if [row["question_id"] for row in reported_rows] != [row["question_id"] for row in rebuilt]:
        deviations.append("deltas.jsonl: questions or their order differ from the matched arms")
    else:
        wrong = [
            new["question_id"]
            for old, new in zip(reported_rows, rebuilt, strict=True)
            if any(not agree(old[key], new[key]) for key in DELTA_FIELDS)
        ]
        if wrong:
            deviations.append(f"deltas.jsonl: rows differ from the matched arms: {listed(wrong)}")

    summary = read_json(folder / "summary.json")
    need(isinstance(summary, dict), "Invalid summary.json")
    writing = None
    if skills and tabular_only:
        notes.append("preferences.jsonl was not opened: writing summary unchecked. --json-rows does that.")
    elif skills:
        ratings, findings = load_preferences(folder / "preferences.jsonl", pairs)
        deviations += findings
        audited = not any(arm["summary"].get("response_audit_entries") for arm in arms.values())
        expected["skills"] = writing = skill_summary(pairs, ratings, audited)
        expected["preference_route_sensitivity"] = by_route(
            [item for item in ratings if item["answerable"]], initial, "preference"
        )
        complete = complete and not any(
            (item["reason"] or "").startswith("judge_error/") for item in ratings
        )
        for group in AUDIENCES:
            bounds = writing[group]["noninferiority"]["delta"]["ci95"]
            if bounds and abs(bounds[0] + MARGIN) < Fraction(1, 10**9):
                notes.append(f"{group}: the lower limit lies on the margin within rounding.")
    if not (skills and tabular_only):
        expected["complete_judgments"] = complete
    cells = walk("summary.json", summary, expected, deviations, partial=True)
    recorded = {role: arms[role]["parameters"].get("judge_switch") for role in arms}
    if summary.get("arm_judge_switches") != recorded:
        deviations.append("summary.json.arm_judge_switches: differs from the score manifests")
    delta = expected[f"{field}_delta"]
    if delta["families"] < MINIMUM_FAMILIES:
        notes.append(f"Fewer than {MINIMUM_FAMILIES} families. The paired interval is descriptive.")
    return {
        "check": "compare",
        "schema": schema,
        "endpoint": field,
        "run": manifest["run_id"],
        "commit": manifest.get("commit"),
        "baseline": arms["baseline"]["name"],
        "candidate": arms["candidate"]["name"],
        "skills": skills,
        "verdict": "deviations" if deviations else "agreement",
        "inputs_sha256": {name: manifest["outputs_sha256"][name] for name in files},
        "counts": {
            "pairs": len(pairs),
            "families": delta["families"],
            "answerable": expected["answerable"]["n"],
            "gaps": expected["gaps"]["n"],
            f"baseline_{field}": delta["baseline"],
            f"candidate_{field}": delta["candidate"],
            "improved": delta["improved"],
            "worsened": delta["worsened"],
            "missing_latency_pairs": expected["missing_latency_pairs"],
        },
        "primary": {key: brief(expected[key]) for key in (f"{field}_delta", "answerable", "gaps")},
        "writing": writing
        and {
            group: {
                "result": writing[group]["noninferiority"]["result"],
                "limitations": writing[group]["noninferiority"]["limitations"],
                "delta": brief(writing[group]["noninferiority"]["delta"]),
                "preference": brief(writing[group]["candidate_preference"]),
                "rated": writing[group]["candidate_preference"]["n"],
                "unrated": writing[group]["unrated"],
            }
            for group in ("all", *AUDIENCES)
        },
        "checked": {"pairs": len(pairs), "summary_values": cells},
        "deviations": deviations,
        "notes": notes,
        "not_verifiable": list(COMPARE_LIMITS),
    }


def check_compare(
    folder: Path, baseline: Path | None = None, candidate: Path | None = None, **mode
) -> dict:
    manifest = load_manifest(folder, "compare")
    arms = {}
    for role, given in (("baseline", baseline), ("candidate", candidate)):
        name = manifest["parameters"].get(role)
        need(isinstance(name, str) and name and Path(name).name == name, f"Invalid {role} run name")
        arms[role] = load_score(given or folder.resolve().parent / name, **mode)
    return compare_report(folder, arms, **mode)


# P3 selection


def beats(first: tuple, second: tuple) -> bool:
    """Registered order: more strict successes, then fewer technical failures, then the fixed order."""
    (count, errors, position), (other, other_errors, other_position) = first, second
    return count > other or (count == other and (errors, position) < (other_errors, other_position))


def selection_report(
    runs: dict[str, dict], selected: dict | None = None, screen: Path | None = None
) -> dict:
    """Ranking, bounds under judge errors and their comparison with the recorded selection."""
    need(set(runs) == set(CANDIDATES), "Need exactly one score run for each of " + ", ".join(CANDIDATES))
    need(
        schema_name([row for run in runs.values() for row in run["rows"]]) == "P5-v1",
        "The P3 selection is registered on P5-v1 strict success. P5-v2 runs cannot reproduce it",
    )
    deviations, notes = [], []
    reference = signature(runs[CANDIDATES[0]]["rows"])
    for name, run in runs.items():
        need(run["parameters"].get("split") == "dev", "The selection never reads a test score")
        need(signature(run["rows"]) == reference, "The candidates were not scored on the same questions")
        models = {row["model"] for row in run["rows"] if row["model"]}
        if models - {name} or run["summary"].get("generator") != name:
            deviations.append(f"{name}: the score run belongs to another generator")
        if run["audit"]:
            deviations.append(f"{name}: the response audit is not empty")
    settings = {
        json.dumps([run["parameters"].get(key) for key in ("judge", "judge_provider", "judge_fallback")])
        for run in runs.values()
    }
    if len(settings) != 1 or len({run["parameters"].get("max_calls") for run in runs.values()}) != 1:
        deviations.append("The candidates were scored under different judge settings or call limits")
    if screen is not None:
        sealed = read_json(screen).get("ids")  # Only the identifier list of the seal is used.
        need(isinstance(sealed, list), "The screen lists no question identifiers")
        if sorted(map(str, sealed)) != sorted(row["question_id"] for row in runs[CANDIDATES[0]]["rows"]):
            deviations.append("The scores do not cover exactly the sealed question list")
        if selected is not None and selected.get("screen_sha256") != digest(screen):
            deviations.append("SELECTED.screen_sha256: not the supplied screen")

    records = {}
    for position, name in enumerate(CANDIDATES):
        rows = runs[name]["rows"]
        lower = sum(row["strict"] for row in rows)
        unresolved = sum(not row["strict"] and bool(row["judge_errors"]) for row in rows)
        interval = endpoint_interval(rows, "strict")
        records[name] = {
            "run": runs[name]["name"],
            "n": len(rows),
            "strict_count": lower,
            "strict": Fraction(lower, len(rows)),
            "strict_ci95": interval["ci95"],
            "families": interval["families"],
            "errors": sum(row["decision_reason"] in TECHNICAL for row in rows),
            "judge_error_questions": sum(bool(row["judge_errors"]) for row in rows),
            "judge_errors": dict(
                Counter(
                    f"{layer}/{reason}" for row in rows for layer, reason in row["judge_errors"].items()
                )
            ),
            "unresolved": unresolved,
            "upper_count": lower + unresolved,
            "upper_bound": Fraction(lower + unresolved, len(rows)),
            "reachable_count": lower + sum(still_possible(row) for row in rows),
            "audience": {
                audience: {
                    "n": sum(row["audience"] == audience for row in rows),
                    "strict": sum(row["strict"] for row in rows if row["audience"] == audience),
                    "judge_error_questions": sum(
                        bool(row["judge_errors"]) for row in rows if row["audience"] == audience
                    ),
                }
                for audience in AUDIENCES
            },
            "position": position,
        }

    def key(name, count="strict_count"):
        return records[name][count], records[name]["errors"], records[name]["position"]

    ranking = sorted(CANDIDATES, key=lambda name: (-key(name)[0], *key(name)[1:]))
    chosen = ranking[0]
    tie = any(records[name]["strict_count"] == records[chosen]["strict_count"] for name in ranking[1:])
    sensitivity = {}
    for label, bound in (("registered", "upper_count"), ("reachable", "reachable_count")):
        sensitivity[label] = {
            "ranking_invariant": all(beats(key(a), key(b, bound)) for a, b in pairwise(ranking)),
            "winner_invariant": all(beats(key(chosen), key(rival, bound)) for rival in ranking[1:]),
        }
    overtake = {}
    for rival in ranking[1:]:
        gap = records[chosen]["strict_count"] - records[rival]["strict_count"]
        wins_ties = (records[rival]["errors"], records[rival]["position"]) < key(chosen)[1:]
        overtake[rival] = {
            "successes_needed": gap if wins_ties else gap + 1,
            "unresolved": records[rival]["unresolved"],
            "still_possible": records[rival]["reachable_count"] - records[rival]["strict_count"],
        }
    contrasts = []
    for i, first in enumerate(ranking):
        for second in ranking[i + 1 :]:
            delta = paired(pair_rows(runs[second]["rows"], runs[first]["rows"]))
            keep = ("estimate", "ci95", "n", "families", "improved", "worsened", "descriptive_only")
            contrasts.append({"candidate": first, "baseline": second, **{k: delta[k] for k in keep}})

    cells = 0
    if selected is None:
        notes.append("No selection record was supplied. The recomputed selection stands alone.")
    else:
        need(isinstance(selected.get("candidates"), dict), "The selection record lists no candidates")
        expected = {
            "selected": chosen,
            "ranking": ranking,
            "ranking_invariant": sensitivity["registered"]["ranking_invariant"],
            "decided_by_tie_break": tie,
            "split": "dev",
            "stage": "s3",
            "candidates": {},
        }
        compared = ("n", "strict", "strict_ci95", "strict_count", "upper_bound", "judge_error_questions")
        compared += ("judge_errors", "errors", "audience")
        reported = {key: selected.get(key, _MISSING) for key in expected}
        reported["candidates"] = {}
        for name in CANDIDATES:
            entry = selected["candidates"].get(name)
            need(isinstance(entry, dict), f"The selection record lacks {name}")
            expected["candidates"][name] = {key: records[name][key] for key in compared}
            reported["candidates"][name] = {key: entry.get(key, _MISSING) for key in compared}
            if entry.get("summary_sha256") != runs[name]["digests"]["summary.json"]:
                deviations.append(f"SELECTED.candidates.{name}.summary_sha256: not this score run")
            if Path(str(entry.get("score_run"))).name != runs[name]["name"]:
                deviations.append(f"SELECTED.candidates.{name}.score_run: not this score run")
        cells = walk("SELECTED", reported, expected, deviations)
    if not sensitivity["registered"]["ranking_invariant"]:
        notes.append("Under the registered judge-error bound the ranking could change.")
    if not sensitivity["registered"]["winner_invariant"]:
        notes.append("Under the registered judge-error bound another candidate could be selected.")
    if records[chosen]["families"] < MINIMUM_FAMILIES:
        notes.append(f"Fewer than {MINIMUM_FAMILIES} families. Every interval is descriptive.")
    return {
        "check": "selection",
        "verdict": "deviations" if deviations else "agreement",
        "selected": chosen,
        "ranking": ranking,
        "decided_by_tie_break": tie,
        "ranking_invariant": sensitivity["registered"]["ranking_invariant"],
        "sensitivity": sensitivity,
        "overtake": overtake,
        "candidates": {
            name: {k: v for k, v in records[name].items() if k != "position"} for name in CANDIDATES
        },
        "paired": contrasts,
        "checked": {"candidates": len(records), "selection_values": cells},
        "deviations": deviations,
        "notes": notes,
        "not_verifiable": list(SELECTION_LIMITS),
    }


_INTEGER = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(r"(?:[-+]?[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][-+][0-9]+)?")
_SPECIAL = {"null": None, "true": True, "false": False, ".inf": math.inf, "-.inf": -math.inf}
# Every other plain form that a YAML 1.1 reader would not load as text. A plain dump never writes them.
_IMPLICIT = re.compile(
    r"yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF|~|null|Null|NULL|<<|="
    r"|[-+]?[0-9][0-9_]*\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?"
    r"|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)"
    r"|[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+"
    r"|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+|[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"|[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}(?:[Tt]|[ \t]+)[0-9]{1,2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]*)?"
    r"(?:[ \t]*(?:Z|[-+][0-9]{1,2}(?::[0-9]{2})?))?"
)
_ESCAPES = {"\\": "\\", '"': '"', "/": "/", " ": " ", "n": "\n", "t": "\t", "r": "\r", "0": "\0"}
_ESCAPES.update({"a": "\a", "b": "\b", "e": "\x1b", "f": "\f", "v": "\v", "N": "\x85", "_": "\xa0"})


class BlockYaml:
    """Reader for the block layout of the selection record. No YAML library is needed.

    Supported: nested mappings, lists of scalars and of mappings, plain, single- and double-quoted scalars
    folded over several lines, ``{}`` and ``[]``. Every other construct is rejected instead of guessed.
    """

    def __init__(self, text: str):
        self.lines = [line.rstrip() for line in text.splitlines()]
        while self.lines and not self.lines[-1]:
            self.lines.pop()
        self.at = 0

    @classmethod
    def read(cls, path: Path) -> dict:
        try:
            reader = cls(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise Rejected(f"Unreadable {path.name} ({type(error).__name__})") from None
        need(reader.lines, f"{path.name} is empty")
        result = reader.mapping(0)
        need(reader.at == len(reader.lines), f"{path.name} line {reader.at + 1}: unsupported layout")
        return result

    def depth(self, index: int) -> int:
        line = self.lines[index]
        need(line.strip() and "\t" not in line, f"Selection record line {index + 1}: unsupported layout")
        return len(line) - len(line.lstrip(" "))

    def mapping(self, indent: int) -> dict:
        result = {}
        while self.at < len(self.lines) and self.depth(self.at) >= indent:
            text = self.lines[self.at][indent:]
            where = f"Selection record line {self.at + 1}"
            need(self.depth(self.at) == indent and text[0] not in "-?#%[]{}&*!|>@`", f"{where}: layout")
            if text[0] in "'\"":
                end = self.closing(text)
                need(text[end : end + 1] == ":", f"{where}: unsupported key")
                name, rest = self.scalar_value(text[:end]), text[end + 1 :].strip()
            else:
                name, colon, rest = text.partition(": ")
                if not colon:
                    need(text.endswith(":"), f"{where}: not a mapping entry")
                    name = text[:-1]
                name, rest = self.scalar_value(name.strip()), rest.strip()
            need(isinstance(name, str) and name not in result, f"{where}: repeated or untyped key")
            self.at += 1
            result[name] = self.scalar(rest, indent) if rest else self.nested(indent)
        return result

    def nested(self, indent: int):
        need(self.at < len(self.lines), "Selection record ends inside an entry")
        depth = self.depth(self.at)
        if self.lines[self.at][depth:].startswith("- ") and depth >= indent:
            return self.sequence(depth)
        need(depth > indent, f"Selection record line {self.at + 1}: empty entry")
        return self.mapping(depth)

    def sequence(self, indent: int) -> list:
        items = []
        while self.at < len(self.lines) and self.depth(self.at) == indent:
            text = self.lines[self.at][indent:]
            if not text.startswith("- "):
                break
            rest = text[2:].strip()
            need(rest and not rest.startswith("- "), "Selection record: unsupported nested list")
            if rest[0] in "'\"":
                entry = rest[self.closing(rest) :][:1] == ":"
            else:
                entry = ": " in rest or rest.endswith(":")
            if entry:  # A mapping as list item. Its first entry shares the line with the dash.
                self.lines[self.at] = " " * (indent + 2) + rest
                items.append(self.mapping(indent + 2))
            else:
                self.at += 1
                items.append(self.scalar(rest, indent))
        return items

    def scalar(self, first: str, indent: int):
        """Join the continuation lines of a folded scalar before reading it."""
        parts = [first]
        while self.at < len(self.lines) and (
            not self.lines[self.at].strip() or self.depth(self.at) > indent
        ):
            parts.append(self.lines[self.at].strip())
            self.at += 1
        need(parts[-1], "Selection record: blank line outside a scalar")
        text, blanks = parts[0], 0
        for part in parts[1:]:
            if not part:
                blanks += 1
            elif first[0] == '"' and not blanks and (len(text) - len(text.rstrip("\\"))) % 2:
                text = text[:-1] + part  # An escaped line break joins without a space.
            else:
                text, blanks = text + ("\n" * blanks or " ") + part, 0
        return self.scalar_value(text)

    @staticmethod
    def closing(text: str) -> int:
        """Index after the closing quote of a quoted token at the start of ``text``."""
        pattern = r"'(?:[^']|'')*'" if text[0] == "'" else r'"(?:[^"\\]|\\.)*"'
        match = re.match(pattern, text)
        need(match, "Selection record: unterminated quoted scalar")
        return match.end()

    @classmethod
    def scalar_value(cls, text: str):
        if text in ("{}", "[]"):
            return {} if text == "{}" else []
        if text[:1] in ("'", '"'):
            need(cls.closing(text) == len(text), "Selection record: text after a quoted scalar")
            if text[0] == "'":
                return text[1:-1].replace("''", "'")

            def unescape(match):
                token = match.group(1)
                if len(token) > 1:
                    return chr(int(token[1:], 16))
                need(token in _ESCAPES, "Selection record: unsupported escape")
                return _ESCAPES[token]

            return re.sub(r"\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|.)", unescape, text[1:-1])
        need(
            text and text[0] not in "[{&*!|>%@`#" and not text.startswith(("? ", "- ")), "Unsupported YAML"
        )
        need(": " not in text and " #" not in text and not text.endswith(":"), "Unsupported YAML scalar")
        if text in _SPECIAL:
            return _SPECIAL[text]
        if _INTEGER.fullmatch(text):
            return int(text)
        if _FLOAT.fullmatch(text):
            return float(text)
        need(not _IMPLICIT.fullmatch(text), "Selection record: ambiguous plain scalar")
        return text


# One registered study phase


def bundle(check: str, items: list[dict], pending: list[str] | None = None, **details) -> dict:
    deviations = sum(len(item["deviations"]) for item in items)
    verdict = "deviations" if deviations else "incomplete" if pending else "agreement"
    return {"check": check, "verdict": verdict, **details, "pending": pending or [], "items": items}


def check_select(folders: dict[str, Path], selected: Path | None, screen: Path | None, **mode) -> dict:
    need(set(folders) == set(CANDIDATES), "Need exactly one --score NAME=RUN for each candidate")
    runs = {name: load_score(folders[name], **mode) for name in CANDIDATES}
    record = None if selected is None else BlockYaml.read(selected)
    items = [score_report(runs[name]) for name in CANDIDATES]
    return bundle("select", [*items, selection_report(runs, record, screen)])


def check_phase(area: Path, runs_root: Path | None, selected: Path | None, **mode) -> dict:
    """Every scored arm and comparison that the receipts of one registered phase point to."""
    need((area / "design.json").is_file(), "No design.json in the phase folder")
    design = read_json(area / "design.json")
    need(isinstance(design, dict), "Invalid design.json")
    phase, arms, comparisons = (design.get(key) for key in ("phase", "arms", "comparisons"))
    need(phase in ("screen", "dev", "test") and area.resolve().name == phase, "Phase and folder differ")
    need(isinstance(arms, dict) and isinstance(comparisons, dict) and arms, "The design lists no arms")
    need(design.get("seed") == SEED, "The design seed differs from P5")
    root = area.resolve().parents[3]
    runs_root = runs_root or root / "runs"
    if selected is None and (root / "agent/models/SELECTED.yaml").is_file():
        selected = root / "agent/models/SELECTED.yaml"
    record = None if selected is None else BlockYaml.read(selected)
    closed = (area / "complete.json").is_file()
    if closed:
        closure = read_json(area / "complete.json")
        need(
            closure.get("design_sha256") == digest(area / "design.json"), "The closure names another design"
        )
        for name, value in (closure.get("receipts") or {}).items():
            receipt = area / f"{name}.json"
            unchanged = Path(name).name == name and receipt.is_file() and digest(receipt) == value
            need(unchanged, f"Receipt {code(name)} changed after closure")

    def receipted(kind: str, key: str) -> Path | None:
        """The run named by a receipt, with its manifest and its replayed summary unchanged."""
        need(re.fullmatch(r"[A-Za-z0-9_-]+", key), "Invalid arm or comparison name")
        if not (area / f"{kind}-{key}.json").is_file():
            return None
        info = read_json(area / f"{kind}-{key}.json")
        names = [info.get("run_id"), info.get("replay")]
        need(all(isinstance(n, str) and n and Path(n).name == n for n in names), f"Invalid receipt {key}")
        run, replay = runs_root / names[0], runs_root / names[1]
        for folder, field in ((run, "manifest_sha256"), (replay, "replay_sha256")):
            manifest = folder / "manifest.json"
            need(
                manifest.is_file() and digest(manifest) == info.get(field),
                f"{kind} {key}: the run or its replay changed after the receipt",
            )
        replayed = replay / "summary.json"
        need(
            replayed.is_file() and digest(replayed) == digest(run / "summary.json"),
            f"{kind} {key}: the replayed summary differs",
        )
        return run

    reports, pending, scored = [], [], {}
    for key, arm in arms.items():
        need(isinstance(arm, dict) and isinstance(arm.get("run_id"), str), f"Invalid arm {code(key)}")
        reused = None
        if "reuse_sha256" in arm:  # The selected development arm keeps its screening score.
            reused = ((record or {}).get("candidates") or {}).get(arm.get("model"))
            need(isinstance(reused, dict), f"{key} reuses the screening score. Supply the selection record")
            folder = runs_root / Path(str(reused.get("score_run"))).name
        else:
            folder = receipted("score", key)
        if folder is None:
            pending.append(f"score {key}")
            continue
        run = load_score(folder, **mode)
        parameters = run["parameters"]
        need(
            parameters.get("split") == design.get("split")
            and Path(str(parameters.get("responses"))).parts[-2:] == (arm["run_id"], "responses.jsonl")
            and parameters.get("judge_provider") == design.get("judge_provider")
            and parameters.get("judge_fallback") == design.get("judge_fallback"),
            f"score {key}: split, responses or judge registration differ from the design",
        )
        if reused is None:
            need(run["manifest"].get("commit") == design.get("commit"), f"score {key}: another commit")
        else:
            unchanged = reused.get("summary_sha256") == run["digests"]["summary.json"]
            need(unchanged, f"score {key}: the screening score changed")
        scored[key] = run
        reports.append({"arm": key, **score_report(run)})
    reference = next(iter(scored.values()), None)
    if scored:
        schema_name([row for run in scored.values() for row in run["rows"]])  # One schema per phase.
    for report, run in zip(reports, scored.values(), strict=True):
        if signature(run["rows"]) != signature(reference["rows"]):
            report["deviations"].append(
                "rows: questions, families, audiences or answerability differ from the first arm"
            )
            report["verdict"] = "deviations"
    for key, pair in comparisons.items():
        need(isinstance(pair, dict), f"Invalid comparison {code(key)}")
        folder = receipted("compare", key)
        members = {role: scored.get(pair.get(role)) for role in ("baseline", "candidate")}
        if folder is None or None in members.values():
            pending.append(f"compare {key}")
            continue
        report = compare_report(folder, members, **mode)
        need(report["skills"] == pair.get("skills"), f"compare {key}: skills flag differs from the design")
        need(report["commit"] == design.get("commit"), f"compare {key}: another commit")
        reports.append({"comparison": key, **report})
    if phase == "screen" and set(scored) == set(CANDIDATES):
        screen = area / "screen.json"
        reports.append(selection_report(scored, record, screen if screen.is_file() else None))
    return bundle(
        "phase", reports, pending, phase=phase, closed=closed, design_sha256=digest(area / "design.json")
    )


# Output


def plain(value):
    """JSON-ready copy with rationals as floats."""
    if isinstance(value, Fraction):
        return float(value)
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def cell(value, signed: bool = False) -> str:
    return "n/a" if value is None else f"{float(value):+.4f}" if signed else f"{float(value):.4f}"


def interval(estimate: dict, signed: bool = False) -> str:
    bounds = estimate["ci95"]
    span = "no interval" if not bounds else f"95% [{cell(bounds[0], signed)}, {cell(bounds[1], signed)}]"
    label = ", descriptive" if bounds and estimate.get("descriptive_only") else ""
    size = f"{estimate['n']} questions, {estimate['families']} families{label}"
    return f"{cell(estimate['estimate'], signed)}  {span}  ({size})"


def tail(report: dict) -> list[str]:
    lines = []
    for title, key in (
        ("Deviations", "deviations"),
        ("Notes", "notes"),
        ("Not verifiable", "not_verifiable"),
    ):
        lines += ["", f"{title}: {len(report[key])}", *("- " + text for text in report[key])]
    return lines


def render(report: dict) -> str:
    kind = report["check"]
    if kind in ("select", "phase"):
        total = sum(len(item["deviations"]) for item in report["items"])
        head = f"P5 statistics check · {kind}"
        head += f" {report['phase']} · design {report['design_sha256'][:12]}" if kind == "phase" else ""
        lines = [
            head,
            f"Verdict: {report['verdict'].upper()} ({total} deviations in {len(report['items'])} checks)",
        ]
        if kind == "phase":
            lines.append(f"Phase closed by complete.json: {'yes' if report['closed'] else 'no'}")
        lines += [f"Pending: {len(report['pending'])}", *("- " + text for text in report["pending"])]
        for item in report["items"]:
            lines += ["", "=" * 100, render(item)]
        return "\n".join(lines)
    verdict = f"Verdict: {report['verdict'].upper()} ({len(report['deviations'])} deviations)"
    if kind == "score":
        counts, primary = report["counts"], report["primary"]
        arm = f" · arm {report['arm']}" if "arm" in report else ""
        absent, field = primary["correct_abstention"], report["endpoint"]
        label = SCHEMAS[report["schema"]]["label"]
        lines = [
            f"P5 statistics check · score{arm} · {report['run']} · commit {report['commit']}",
            verdict,
            f"Schema: {report['schema']} · primary endpoint {field}",
            f"Generator: {code(report['generator'])}",
            (
                f"Questions: {counts['questions']} in {counts['families']} families, {counts['answerable']} "
                f"answerable, {counts['gaps']} gaps, {counts['expert']} expert, {counts['patient']} patient"
            ),
            f"{label}, all questions   {counts[field]}/{counts['questions']} = " + interval(primary[field]),
            f"{label}, answerable      {counts[field + '_answerable']}/{counts['answerable']} = "
            + interval(primary[field + "_answerable"]),
            f"Correct abstention on gaps      {absent['count']}/{absent['denominator']} = {cell(absent['rate'])}",
            *(f"{label}, {a:<16}{interval(primary[field + '_' + a])}" for a in AUDIENCES),
            f"Technical failures in the denominator: {json.dumps(counts['technical_failures'])}",
            f"Other failed decisions: {json.dumps(counts['other_failures'])}",
            (
                f"Judge errors: {counts['judge_error_questions']} questions, of these "
                f"{counts['failed_with_judge_error']} failed and {counts['failed_but_still_possible']} could "
                "still succeed (heuristic)"
            ),
            (
                f"Failed only by decomposition fidelity: {counts['failed_only_by_decomposition']}, "
                f"missing latency: {counts['missing_latency']}"
            ),
            f"Checked: {json.dumps(report['checked'])}",
        ]
    elif kind == "compare":
        counts, primary, field = report["counts"], report["primary"], report["endpoint"]
        name = f" · {report['comparison']}" if "comparison" in report else ""
        lines = [
            f"P5 statistics check · compare{name} · {report['run']} · commit {report['commit']}",
            verdict,
            f"Candidate {report['candidate']} minus baseline {report['baseline']}, skills {report['skills']}",
            f"Schema: {report['schema']} · primary endpoint {field}",
            (
                f"Pairs: {counts['pairs']} in {counts['families']} families, {counts['answerable']} answerable, "
                f"{counts['gaps']} gaps"
            ),
            (
                f"Successes ({field}): baseline {counts['baseline_' + field]}, candidate "
                f"{counts['candidate_' + field]}, improved {counts['improved']}, worsened {counts['worsened']}"
            ),
            "Paired difference, all         " + interval(primary[field + "_delta"], signed=True),
            "Paired difference, answerable  " + interval(primary["answerable"], signed=True),
            "Paired difference, gaps        " + interval(primary["gaps"], signed=True),
            f"Missing latency pairs: {counts['missing_latency_pairs']}",
        ]
        for group, item in (report["writing"] or {}).items():
            lines += [
                f"Writing, {group}: {item['result']} {json.dumps(item['limitations'])}",
                "  with minus without  " + interval(item["delta"], signed=True),
                f"  preference          {interval(item['preference'])}, unrated {json.dumps(item['unrated'])}",
            ]
        lines.append(f"Checked: {json.dumps(report['checked'])}")
    else:
        lines = [
            "P5 statistics check · P3 selection",
            verdict,
            (
                f"Recomputed ranking: {', '.join(report['ranking'])} · selected {report['selected']}"
                f" · decided by tie-break: {report['decided_by_tie_break']}"
            ),
            "candidate\tstrict\trate\tci95\ttechnical\tjudge-error questions\tregistered upper\treachable upper",
        ]
        for name in report["ranking"]:
            item = report["candidates"][name]
            bounds = item["strict_ci95"]
            span = "n/a" if not bounds else f"[{cell(bounds[0])}, {cell(bounds[1])}]"
            lines.append(
                f"{name}\t{item['strict_count']}/{item['n']}\t{cell(item['strict'])}\t{span}\t{item['errors']}"
                f"\t{item['judge_error_questions']}\t{item['upper_count']}/{item['n']}"
                f"\t{item['reachable_count']}/{item['n']}"
            )
        for label, item in report["sensitivity"].items():
            lines.append(
                f"Under the {label} bound: ranking invariant {item['ranking_invariant']}, "
                f"winner invariant {item['winner_invariant']}"
            )
        for rival, item in report["overtake"].items():
            lines.append(
                f"{rival} would need {item['successes_needed']} more successes; {item['unresolved']} of its "
                f"failures carry a judge error, {item['still_possible']} could still succeed"
            )
        for item in report["paired"]:
            lines.append(
                f"Descriptive paired difference {item['candidate']} minus {item['baseline']}: "
                + interval(item, signed=True)
            )
        lines.append(f"Checked: {json.dumps(report['checked'])}")
    return "\n".join(lines + tail(report))


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--json", action="store_true", help="print the full report as JSON")
    shared.add_argument(
        "--json-rows",
        action="store_true",
        help="also parse scores.jsonl and preferences.jsonl, reduced to their tabular fields: compares "
        "scores.jsonl with scores.tsv and checks the writing summary of a skills comparison",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", parents=[shared], help="one finished runs/eval-score-* directory")
    score.add_argument("run", type=Path)
    score.add_argument("--expect-questions", type=int, help="registered number of questions of the split")
    compare = commands.add_parser("compare", parents=[shared], help="one finished runs/eval-compare-*")
    compare.add_argument("run", type=Path)
    compare.add_argument("--baseline", type=Path, help="score run, default: sibling named by the manifest")
    compare.add_argument("--candidate", type=Path, help="score run, default: sibling named by the manifest")
    select = commands.add_parser("select", parents=[shared], help="P3 selection from three score runs")
    select.add_argument("--score", action="append", default=[], metavar="NAME=RUN")
    select.add_argument("--selected", type=Path, help="agent/models/SELECTED.yaml to compare with")
    select.add_argument("--screen", type=Path, help="sealed screen.json, only its identifier list is read")
    phase = commands.add_parser("phase", parents=[shared], help="all receipts of build/study/LOCK/PHASE")
    phase.add_argument("design", type=Path, help="phase folder with design.json and its receipts")
    phase.add_argument("--runs", type=Path, help="private runs directory, default: next to build/")
    phase.add_argument(
        "--selected", type=Path, help="selection record, default: agent/models/SELECTED.yaml"
    )
    options = parser.parse_args(arguments)
    mode = {"tabular_only": not options.json_rows}
    try:
        if options.command == "score":
            report = score_report(load_score(options.run, **mode), options.expect_questions)
        elif options.command == "compare":
            report = check_compare(options.run, options.baseline, options.candidate, **mode)
        elif options.command == "select":
            given = dict(item.split("=", 1) for item in options.score if "=" in item)
            need(len(given) == len(options.score) == len(CANDIDATES), "Give --score NAME=RUN three times")
            folders = {name: Path(path) for name, path in given.items()}
            report = check_select(folders, options.selected, options.screen, **mode)
        else:
            report = check_phase(options.design, options.runs, options.selected, **mode)
    except Rejected as error:
        print(f"REJECTED: {error}", file=sys.stderr)
        return 2
    except DEFECTS as error:  # A defect of this check must never read as a deviation of the study.
        line = traceback.extract_tb(error.__traceback__)[-1].lineno
        print(f"REJECTED: unexpected {type(error).__name__} at line {line} of this check", file=sys.stderr)
        return 2
    print(json.dumps(plain(report), indent=2, sort_keys=True) if options.json else render(report))
    return {"agreement": 0, "deviations": 1, "incomplete": 3}[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
