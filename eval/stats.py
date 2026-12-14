"""Question-weighted estimates with whole-family, paired percentile intervals."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from statistics import median

from .core import CONFIG, SEED, require


def percentile(sorted_values, p):
    """Linear interpolation between adjacent order statistics (type 7)."""
    at = (len(sorted_values) - 1) * p
    lo = math.floor(at)
    hi = math.ceil(at)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (at - lo)


def bootstrap(values, *, seed=SEED, replicates=CONFIG["bootstrap_replicates"]):
    """Rows are (family, value). Draw F families with replacement, keeping their full sizes."""
    require(type(replicates) is int and replicates >= 2, "Invalid bootstrap size")
    groups = defaultdict(list)
    for family, value in values:
        require(isinstance(family, str) and family and math.isfinite(value), "Invalid family observation")
        groups[family].append(value)
    units = [(math.fsum(groups[f]), len(groups[f])) for f in sorted(groups)]
    n, families = sum(size for _, size in units), len(units)
    estimate = math.fsum(total for total, _ in units) / n if n else None
    result = {
        "estimate": estimate,
        "n": n,
        "families": families,
        "ci95": None,
        "replicates": 0,
        "seed": seed,
        "descriptive_only": True,
        "degenerate": None,
    }
    if families < 2:
        return result
    rng = random.Random(seed)
    draws = []
    for _ in range(replicates):
        sample = rng.choices(units, k=families)
        draws.append(math.fsum(t for t, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    lo, hi = percentile(draws, 0.025), percentile(draws, 0.975)
    result.update(
        ci95=[lo, hi],
        replicates=replicates,
        degenerate=lo == hi,
        descriptive_only=families < CONFIG["minimum_families"] or lo == hi,
    )
    return result


def pair_rows(a, b):
    """Match by ID before computing a single difference per question."""
    left, right = [{r["question_id"]: r for r in data} for data in (a, b)]
    require(
        len(a) == len(left) and len(b) == len(right) and left and left.keys() == right.keys(),
        "Duplicated, empty, missing or unmatched questions",
    )
    pairs = []
    for qid in sorted(left):
        x, y = left[qid], right[qid]
        require(
            all(x[k] == y[k] for k in ("family_id", "audience", "answerable")),
            "Different family, audience or answerability",
        )
        pairs.append((x, y))
    return pairs


def paired(pairs, field="correct", **kwargs):
    """Never use component-complete subsets for the primary endpoint."""
    data = [(x["family_id"], int(y[field]) - int(x[field])) for x, y in pairs]
    out = bootstrap(data, **kwargs)
    out.update(
        baseline=sum(int(x[field]) for x, _ in pairs),
        candidate=sum(int(y[field]) for _, y in pairs),
        improved=sum(v == 1 for _, v in data),
        worsened=sum(v == -1 for _, v in data),
    )
    return out


def _rate(n, total):
    return {"count": n, "denominator": total, "rate": n / total if total else None}


def summarize(data, **kwargs):
    answerable = [r for r in data if r["answerable"]]
    gaps = [r for r in data if not r["answerable"]]
    reasons = Counter(r["decision_reason"] for r in data)
    times = sorted(r["elapsed_seconds"] for r in data if r["elapsed_seconds"] is not None)
    answered = [r for r in data if r["status"] == "answered"]
    per_group = {}
    for group in ("expert", "patient"):
        subset = [r for r in answerable if r["audience"] == group]
        per_group[group] = {
            "correct": bootstrap([(r["family_id"], r["correct"]) for r in subset], **kwargs),
            "audience_success": _rate(sum(r["audience_pass"] is True for r in subset), len(subset)),
            "skill_correct": _rate(
                sum(r["skill_correct"] is True for r in subset),
                sum(r["skill_correct"] is not None for r in subset),
            ),
        }
    return {
        "n": len(data),
        "families": len({r["family_id"] for r in data}),
        "correct": bootstrap([(r["family_id"], r["correct"]) for r in data], **kwargs),
        "correct_count": sum(r["correct"] for r in data),
        "correct_answerable": bootstrap([(r["family_id"], r["correct"]) for r in answerable], **kwargs),
        "decision": _rate(reasons["correct"], len(data)),
        "gap_answer": _rate(reasons["gap_answer"], len(gaps)),
        "correct_abstention": _rate(sum(r["correct"] for r in gaps), len(gaps)),
        "unnecessary_abstention": _rate(reasons["unnecessary_abstention"], len(answerable)),
        "decision_counts": dict(sorted(reasons.items())),
        "error_counts": {
            k: reasons[k]
            for k in (
                "abort",
                "error",
                "format",
                "missing",
                "duplicate",
                "identity_disclosure",
                "protocol_breach",
                "invalid_abstention",
                "unverified_abstention",
                "gap_answer",
                "unnecessary_abstention",
            )
        },
        "content_success": _rate(sum(r["content_pass"] is True for r in answerable), len(answerable)),
        "criterion_counts": dict(
            sorted(
                Counter(
                    c["verdict"]
                    for r in answerable
                    for c in (r["content_result"] or {}).get("criteria", [])
                ).items()
            )
        ),
        "judge_errors": dict(
            sorted(
                Counter(
                    f"{layer}/{reason}" for r in data for layer, reason in r["judge_errors"].items()
                ).items()
            )
        ),
        "judge_error_questions": sum(bool(r["judge_errors"]) for r in data),
        "answerable_by_audience": per_group,
        "elapsed_seconds": {
            "n": len(times),
            "missing": len(data) - len(times),
            "median": median(times) if times else None,
            "p95": percentile(times, 0.95) if times else None,
            "total_observed": math.fsum(times) if times else None,
        },
    }


def comparison(pairs, **kwargs):
    result = {"correct_delta": paired(pairs, **kwargs), "direction": "candidate_minus_baseline"}
    for answerable, label in ((True, "answerable"), (False, "gaps")):
        result[label] = paired([(x, y) for x, y in pairs if x["answerable"] == answerable], **kwargs)
    times = [
        (x["family_id"], y["elapsed_seconds"] - x["elapsed_seconds"])
        for x, y in pairs
        if x["elapsed_seconds"] is not None and y["elapsed_seconds"] is not None
    ]
    result["elapsed_seconds_delta_observed"] = bootstrap(times, **kwargs)
    result["missing_latency_pairs"] = len(pairs) - len(times)
    result["decision_transitions"] = dict(
        sorted(Counter(x["status"] + "_to_" + y["status"] for x, y in pairs).items())
    )
    return result


def route_sensitivity(rows, initial, *, field="correct", **kwargs):
    """Descriptive checks only. The outage is not a randomized treatment."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["judge_group"]].append(row)

    def estimate(subset):
        values = [(r["family_id"], r[field]) for r in subset if r[field] is not None]
        return {
            "questions": len(subset),
            "unrated": len(subset) - len(values),
            "estimate": bootstrap(values, **kwargs),
        }

    return {
        "descriptive_only": True,
        "endpoint": field,
        "by_group": {name: estimate(group) for name, group in sorted(groups.items())},
        "excluding_fallback": estimate([r for r in rows if r["judge_group"] in (initial, "no_judge")]),
    }


def paired_route_sensitivity(pairs, initial, **kwargs):
    """Keep the original question pairing even in route-specific sensitivity analyses."""
    groups = defaultdict(list)
    retained = []
    for x, y in pairs:
        key = (x["judge_group"], y["judge_group"])
        groups[key].append((x, y))
        if set(key) <= {initial, "no_judge"}:
            retained.append((x, y))
    return {
        "descriptive_only": True,
        "endpoint": "correct_delta",
        "by_group": [
            {"baseline_route": x, "candidate_route": y, "delta": paired(subset, **kwargs)}
            for (x, y), subset in sorted(groups.items())
        ],
        "excluding_fallback": paired(retained, **kwargs),
    }
