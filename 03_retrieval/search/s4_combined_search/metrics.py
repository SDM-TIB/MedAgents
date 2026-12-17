"""S2 · Slide 20 · Prespecified P2 measurements, paired intervals and deterministic decision."""

import csv
from collections import defaultdict
from fractions import Fraction
from io import StringIO
from math import ceil, floor, lcm
from random import Random

from step2.s4_combined_search.fusion import rrf
from step2.shared.corpus import IMAGE, TEXT, Gold
from step2.shared.records import SEED, require

LEXICAL = tuple("bm25_" + unit for unit in TEXT) + ("bm25_en_page", "bm25_en_chunk", "bm25_en_caption")
NEURAL = tuple(f"{family}_{unit}" for family in ("dense", "late") for unit in TEXT + IMAGE)
SINGLES = LEXICAL + NEURAL
SLICES = ("all", "text", "figure")
REPLICATES = 10000
MAX_FUSIONS = 3


def measure(ranking, gold: Gold):
    """Use relevant ranks among distinct image hashes, including misses."""
    positions = {}
    for i, hit in enumerate(ranking, start=1):
        require(hit.image_sha256 not in positions, "Duplicate image in evaluation")
        positions[hit.image_sha256] = i
    result = {}
    for name in SLICES:
        target = getattr(gold, name)
        if not target:
            continue
        ranks = [positions.get(sha) for sha in sorted(target)]
        found = [r for r in ranks if r is not None]
        result[name] = {
            "gold": len(target),
            "ranks": ranks,
            "r1": sum(r <= 1 for r in found),
            "r3": sum(r <= 3 for r in found),
            "r10": sum(r <= 10 for r in found),
            "first": min(found, default=None),
        }
    return result


def _recall(result, k="r10"):
    return Fraction(result[k], result["gold"])


def _mean(values):
    return sum(values, Fraction()) / len(values) if values else None


def _complete(result):
    return int(result["r10"] == result["gold"])


def _summary(records, name, gold):
    data = {qid: r[name] for qid, r in records.items() if name in r}
    if not data:
        return None
    return {
        "n": len(data),
        "families": len({gold[q].family for q in data}),
        "recall_1": _mean([_recall(r, "r1") for r in data.values()]),
        "recall_3": _mean([_recall(r, "r3") for r in data.values()]),
        "recall_10": _mean([_recall(r) for r in data.values()]),
        "mrr": _mean([Fraction(1, r["first"]) if r["first"] else 0 for r in data.values()]),
        "complete_10": _mean([_complete(r) for r in data.values()]),
        "multi_page_n": sum(r["gold"] >= 2 for r in data.values()),
        "multi_page_complete_10": _mean([_complete(r) for r in data.values() if r["gold"] >= 2]),
        "multi_hop_n": sum(gold[q].multihop is True for q in data),
        "multi_hop_complete_10": _mean([_complete(r) for q, r in data.items() if gold[q].multihop]),
    }


def _best(summaries, names, stratum):
    candidates = [m for m in names if summaries[m][stratum]]

    def order(m):
        r = summaries[m][stratum]
        return (-r["recall_10"], -r["complete_10"], -r["mrr"], "bm25_en_" in m, m)

    return min(candidates, key=order, default=None)


def shortlist(summaries):
    """At most three fixed role combinations. Empty strata supply no winner."""
    lexical = [m for m in LEXICAL if not m.endswith("_caption")]
    semantic = [m for m in NEURAL if m.endswith(("_page", "_chunk", "_context"))]
    visual = [m for m in NEURAL if m.endswith(("_image", "_crop"))]
    pages = [m for m in visual if m.endswith("_image")]
    captions = [m for m in SINGLES if m.endswith("_caption")]
    roles = {
        "lexical": _best(summaries, lexical, "text"),
        "semantic": _best(summaries, semantic, "text"),
        "visual": _best(summaries, visual, "figure"),
        "text": _best(summaries, lexical + semantic + pages, "text"),
        "figure": _best(summaries, visual + captions, "figure"),
    }
    proposals = (("lexical", "semantic"), ("text", "figure"), ("lexical", "semantic", "visual"))
    fusions = {}
    for proposal in proposals:
        components = [roles[role] for role in proposal]
        if None not in components and len(set(components)) == len(components):
            channels = sorted(components)
            fusions["rrf+" + "+".join(channels)] = channels
    return roles, fusions


def paired(records, reference, name, gold):
    """One draw of complete families per replicate, paired within each query."""
    differences = defaultdict(list)
    for qid in sorted(gold):
        if name in records[qid]:
            delta = _recall(records[qid][name]) - _recall(reference[qid][name])
            differences[gold[qid].family].append(delta)
    n = len(differences)
    result = {
        "delta_10": _mean([v for values in differences.values() for v in values]),
        "ci_low": None,
        "ci_high": None,
        "adjusted_low": None,
    }
    if n < 2:
        return result
    scale = lcm(*(value.denominator for values in differences.values() for value in values))
    groups = [(int(sum(differences[f]) * scale), len(differences[f])) for f in sorted(differences)]
    generator = Random(SEED)
    distribution = []
    for _ in range(REPLICATES):
        total = count = 0
        for value, size in generator.choices(groups, k=n):
            total += value
            count += size
        distribution.append(total / (count * scale))
    distribution.sort()
    result.update(
        ci_low=distribution[floor(0.025 * (REPLICATES - 1))],
        ci_high=distribution[ceil(0.975 * (REPLICATES - 1))],
        adjusted_low=distribution[floor((0.025 / MAX_FUSIONS) * (REPLICATES - 1))],
    )
    return result


def contrasts(scores: dict, gold: dict[str, Gold]) -> list[dict]:
    """Secondary paired comparisons. These never enter the freeze decision."""
    comparisons = [
        ("bm25_chunk", "bm25_page", "text"),
        ("bm25_context", "bm25_chunk", "text"),
        ("bm25_en_page", "bm25_page", "text"),
        ("bm25_en_chunk", "bm25_chunk", "text"),
        ("bm25_en_caption", "bm25_caption", "figure"),
    ]
    for model in ("dense", "late"):
        comparisons.extend(
            [
                (model + "_chunk", model + "_page", "text"),
                (model + "_context", model + "_chunk", "text"),
                (model + "_image", model + "_page", "text"),
                (model + "_crop", model + "_image", "figure"),
                (model + "_crop", model + "_caption", "figure"),
            ]
        )
    contrasts = []
    for method, control, name in comparisons:
        units = [g for g in gold.values() if getattr(g, name)]
        stats = paired(scores[method], scores[control], name, gold)
        contrasts.append(
            {
                "method": method,
                "reference": control,
                "stratum": name,
                "n": len(units),
                "families": len({g.family for g in units}),
                "delta_10": stats["delta_10"],
                "ci_low": stats["ci_low"],
                "ci_high": stats["ci_high"],
            }
        )
    return contrasts


def decide(scores: dict, gold: dict[str, Gold]) -> tuple[dict, list[dict], list[dict]]:
    """Replay the decision from per-query observations, without a model call."""
    require(set(scores) >= set(SINGLES), "Incomplete single-channel comparison")
    require(all(set(values) == set(gold) for values in scores.values()), "Unpaired question coverage")
    summaries = {method: {s: _summary(data, s, gold) for s in SLICES} for method, data in scores.items()}
    baseline = _best(summaries, SINGLES, "all")
    roles, fusions = shortlist(summaries)
    require(set(scores) == set(SINGLES) | set(fusions), "Predeclared fusion set changed")
    eligible, aggregates = [], []
    for method in sorted(scores):
        for name in SLICES:
            summary = summaries[method][name]
            if summary is None:
                continue
            comparison = paired(scores[method], scores[baseline], name, gold)
            if (
                method in fusions
                and name == "all"
                and comparison["delta_10"] > 0
                and comparison["adjusted_low"] is not None
                and comparison["adjusted_low"] > 0
            ):
                eligible.append(method)
            aggregates.append(
                {"method": method, "stratum": name, "reference": baseline, **summary, **comparison}
            )
    choice = _best(summaries, eligible, "all") if eligible else baseline
    decision = {
        "single": baseline,
        "roles": roles,
        "fusions": fusions,
        "eligible": eligible,
        "selected": choice,
        "channels": fusions.get(choice, [choice]),
    }
    return decision, aggregates, contrasts(scores, gold)


def evaluate_rankings(rankings: dict, gold: dict[str, Gold], emit):
    require(set(rankings) == set(SINGLES), "Expected all single methods and no precomputed fusions")
    scores = {}

    def record(method, qid, ranking):
        measurements = measure(ranking, gold[qid])
        scores.setdefault(method, {})[qid] = measurements
        emit(
            {
                "method": method,
                "question_id": qid,
                "family_id": gold[qid].family,
                "metrics": measurements,
                "hits": [
                    {"page_id": h.page_id, "image_sha256": h.image_sha256, "score": h.score}
                    for h in ranking[:10]
                ],
                "n_ranked": len(ranking),
            }
        )

    for method in SINGLES:
        require(set(rankings[method]) == set(gold), "Unpaired rankings")
        for qid in gold:
            record(method, qid, rankings[method][qid])
    summaries = {m: {s: _summary(data, s, gold) for s in SLICES} for m, data in scores.items()}
    _, fusions = shortlist(summaries)
    for method, channels in fusions.items():
        for qid in gold:
            record(method, qid, rrf([rankings[c][qid] for c in channels]))
    return decide(scores, gold)


def tsv(results: list[dict]) -> str:
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(results[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in results:
        writer.writerow(
            {k: format(float(v), ".12g") if isinstance(v, (Fraction, float)) else v for k, v in row.items()}
        )
    return out.getvalue()
