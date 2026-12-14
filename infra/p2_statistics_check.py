"""Independent offline recomputation of the P2 development statistics.

Input is one finished primary evaluation run (``runs/search-evaluate-*``) and, optionally, the locked
development questions bound by that run. Nothing else is opened and nothing is written. The check rebuilds
Recall@K, MRR, complete coverage, the paired family bootstrap and the selection rule of ``protocols/P2.md``
from the per-question records and compares them with ``scores.tsv``, ``paired.tsv`` and ``decision.json``.
It shares no code with the retrieval package.

    .venv/bin/python infra/p2_statistics_check.py runs/search-evaluate-ID --dev benchmark/dev.jsonl

Exit status: 0 agreement, 1 reported statistics deviate, 2 input rejected as inconsistent.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path
from random import Random

SEED = 20261213
REPLICATES = 10_000
RRF_K = 60
GUARD = 3  # The percentile guard always assumes three fusion comparisons.
TOP = 10
STRATA = ("all", "text", "figure")
BM25 = ("bm25_page", "bm25_chunk", "bm25_context", "bm25_caption")
BM25 += ("bm25_en_page", "bm25_en_chunk", "bm25_en_caption")
NEURAL = tuple(
    f"{model}_{unit}"
    for model in ("dense", "late")
    for unit in ("page", "chunk", "context", "caption", "crop", "image")
)
SINGLES = BM25 + NEURAL
# Method, reference, stratum. The protocol names no stratum for the BM25 rows. Text units are read on
# text/table targets and captions on graphical targets.
CONTRASTS = (
    ("bm25_chunk", "bm25_page", "text"),
    ("bm25_context", "bm25_chunk", "text"),
    ("bm25_en_page", "bm25_page", "text"),
    ("bm25_en_chunk", "bm25_chunk", "text"),
    ("bm25_en_caption", "bm25_caption", "figure"),
) + tuple(
    (f"{model}_{method}", f"{model}_{reference}", stratum)
    for model in ("dense", "late")
    for method, reference, stratum in (
        ("chunk", "page", "text"),
        ("context", "chunk", "text"),
        ("image", "page", "text"),
        ("crop", "image", "figure"),
        ("crop", "caption", "figure"),
    )
)
FILES = ("responses.jsonl", "decision.json", "scores.tsv", "paired.tsv")
DEV_KEY = "benchmark/dev.jsonl"
HOPS = ("evidence_statements_required", "hops", "hops_declared")
UNCHECKED_COLUMNS = (
    "fallback_units",
    "indexed_units",
    "fallback_unit_fraction",
    "fallback_fragments",
    "fragment_occurrences",
    "fallback_fragment_fraction",
)
NOT_VERIFIABLE = (
    "Evidence ranks beyond the top ten and all full rankings are taken from responses.jsonl as given.",
    "Scoring, page pooling and tie-breaking of the BM25, dense and late channels are outside this check.",
    "RRF is checked on the visible top ten and on target images only, not on the remaining fused order.",
    "The text/table versus figure assignment needs crop boxes. Only its fit to all targets is checked.",
    "P1 evidence lineage, GPU artifacts, index digests and benchmark/LOCK.sha256 are never opened.",
    "Recovery columns of scores.tsv are not recomputed: " + ", ".join(UNCHECKED_COLUMNS) + ".",
    "identity_control_for is checked against the visible per-question records, not against full rankings.",
    "The protocol fixes the seed but no generator. Used here: CPython Mersenne Twister, one position "
    + "floor(random() * families) per draw, stream restarted for every comparison.",
)


class Rejected(ValueError):
    """The input is not a consistent, complete primary evaluation run."""


def need(condition, message: str) -> None:
    if not condition:
        raise Rejected(message)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Rejected(f"Unreadable {path.name}: {error}") from None


def read_lines(path: Path) -> list:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError) as error:
        raise Rejected(f"Unreadable {path.name}: {error}") from None


def read_table(path: Path, key: tuple[str, ...]) -> dict[tuple, dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    table = {tuple(row.get(column) for column in key): row for row in rows}
    need(len(table) == len(rows), f"Repeated row in {path.name}")
    return table


# Inputs


def load_run(folder: Path) -> dict:
    """Accept only a finished evaluation whose four result files match its manifest."""
    manifest = read_json(folder / "manifest.json")
    need(isinstance(manifest, dict), "Invalid run manifest")
    need(manifest.get("phase") == "evaluate" and manifest.get("abort") is None, "Not a finished evaluation")
    name = folder.resolve().name
    need(name.startswith("search-evaluate-") and manifest.get("run_id") == name, "Unexpected run identity")
    parameters = manifest.get("parameters") or {}
    need(
        manifest.get("seed") == SEED
        and parameters.get("bootstrap") == REPLICATES
        and parameters.get("rrf_k") == RRF_K,
        "Seed, replicate count or RRF constant differ from P2",
    )
    need(sorted(parameters.get("methods") or []) == sorted(SINGLES), "Channel list differs from P2")
    outputs = manifest.get("outputs_sha256") or {}
    for file in FILES:
        path = folder / file
        need(path.is_file() and outputs.get(file) == digest(path), f"{file} is missing or was changed")
    return manifest


def multihop(row: dict) -> bool | None:
    """The first available declaration decides. Unknown stays outside the denominator."""
    for key in HOPS:
        value = row.get(key)
        if isinstance(value, dict):
            value = value.get("declared")
        if value is not None:
            return value >= 2 if type(value) is int else None
    return None


def load_dev(path: Path, manifest: dict) -> dict[str, dict]:
    """Family, distinct target images and hop declaration per question. No other field is kept."""
    need(path.name == "dev.jsonl", "Only the locked development file dev.jsonl is accepted")
    bound = ((manifest.get("inputs_sha256") or {}).get("source") or {}).get("files") or {}
    need(
        path.is_file() and bound.get(DEV_KEY) == digest(path), "dev.jsonl is not the file bound by the run"
    )
    questions = {}
    for row in read_lines(path):
        try:
            qid, family, evidence = row["question_id"], row["family_id"], row["evidence"]
            need(isinstance(qid, str) and qid not in questions, "Invalid or duplicated question")
            need(row.get("split", "dev") == "dev", "Non-development question")
            need(
                isinstance(evidence, list) and row["answerable"] is bool(evidence), "Unclear answerability"
            )
            targets = sorted({region["image_sha256"] for region in evidence})
            need(all(isinstance(sha, str) for sha in targets), "Invalid evidence image")
        except (KeyError, TypeError) as error:
            raise Rejected(f"dev.jsonl: malformed question ({type(error).__name__}: {error})") from None
        declared = [row[key] for key in HOPS if key in row]
        questions[qid] = {
            "family": family,
            "targets": targets,
            "multihop": multihop(row),
            "unclear_hops": bool(declared) and declared[0] is None and multihop(row) is not None,
        }
    return questions


def components(name: str) -> list[str]:
    parts = name.removeprefix("rrf+").split("+")
    valid = name.startswith("rrf+") and len(parts) in (2, 3) and parts == sorted(set(parts))
    need(valid and set(parts) <= set(SINGLES), f"Unexpected method {name}")
    return parts


def check_record(row: dict, question: dict | None) -> None:
    """Reject a record whose counts, evidence ranks and visible top ten disagree."""
    hits, ranked, metrics, family = row["hits"], row["n_ranked"], row["metrics"], row["family_id"]
    images = [hit["image_sha256"] for hit in hits]
    order = [(-hit["score"], hit["image_sha256"]) for hit in hits]
    need(type(ranked) is int and len(hits) == min(TOP, ranked), "top ten differs from the ranking length")
    need(all(math.isfinite(score) for score, _ in order), "non-finite score")
    need(len(set(images)) == len(images) and order == sorted(order), "top ten is not a strict ranking")
    need(set(metrics) <= set(STRATA) and (not metrics or len(metrics) > 1 and "all" in metrics), "strata")
    need(isinstance(family, str) if metrics else family is None or isinstance(family, str), "family")
    for values in metrics.values():
        ranks = values["ranks"]
        found = [rank for rank in ranks if rank is not None]
        need(all(type(rank) is int and 1 <= rank <= ranked for rank in found), "evidence rank out of range")
        need(len(set(found)) == len(found) and values["gold"] == len(ranks) >= 1, "evidence ranks or count")
        counts = [values["r1"], values["r3"], values["r10"], values["first"]]
        derived = [sum(rank <= k for rank in found) for k in (1, 3, TOP)] + [min(found, default=None)]
        need(counts == derived, "stored counts differ from the evidence ranks")
    if metrics:
        whole = metrics["all"]["ranks"]
        parts = [metrics[stratum]["ranks"] for stratum in STRATA[1:] if stratum in metrics]
        for part in parts:  # Each stratum keeps the hash order of the complete target list.
            rest = iter(whole)
            need(all(rank in rest for rank in part), "stratum is not a part of all targets")
        covered = {rank for part in parts for rank in part}
        need(
            covered == set(whole) and len(whole) <= sum(map(len, parts)), "strata do not cover all targets"
        )
        need(whole.count(None) <= sum(part.count(None) for part in parts), "strata lose a missed target")
    if question is not None:
        need(family == question["family"], "family differs from dev.jsonl")
        need(bool(metrics) == bool(question["targets"]), "answerability differs from dev.jsonl")
        ranks = metrics["all"]["ranks"] if metrics else []
        need(len(ranks) == len(question["targets"]), "target images differ from dev.jsonl")
        for sha, rank in zip(question["targets"], ranks, strict=True):
            visible = images.index(sha) + 1 if sha in images else None
            need(
                visible == (rank if rank and rank <= TOP else None), "evidence rank contradicts the top ten"
            )


def load_records(path: Path, dev: dict | None) -> dict[str, dict[str, dict]]:
    """Every method must hold exactly one consistent record for every question."""
    records: dict[str, dict[str, dict]] = {}
    for line, row in enumerate(read_lines(path), start=1):
        try:
            method, qid = row["method"], row["question_id"]
            need(isinstance(method, str) and isinstance(qid, str), "untyped method or question")
            need(qid not in records.setdefault(method, {}), "repeated record")
            need(dev is None or qid in dev, "question is not in dev.jsonl")
            check_record(row, None if dev is None else dev[qid])
        except Rejected as error:
            raise Rejected(f"responses.jsonl line {line}: {error}") from None
        except (KeyError, TypeError, AttributeError) as error:
            reason = f"{type(error).__name__}: {error}"
            raise Rejected(f"responses.jsonl line {line}: malformed record ({reason})") from None
        records[method][qid] = row
    need(set(SINGLES) <= set(records), "A registered single channel is missing")
    fusions = sorted(set(records) - set(SINGLES))
    need(len(fusions) <= GUARD, "More than three fusions")
    first = records[SINGLES[0]]
    need(dev is None or set(first) == set(dev), "Question coverage differs from dev.jsonl")
    need(any(row["metrics"] for row in first.values()), "No answerable question")

    def shape(row):
        return row["family_id"], {stratum: values["gold"] for stratum, values in row["metrics"].items()}

    for method, rows in records.items():
        paired = rows.keys() == first.keys() and all(shape(rows[q]) == shape(first[q]) for q in rows)
        need(paired, f"{method} is not paired with the other methods")
    for name in fusions:
        check_fusion(records, name, components(name), dev)
    return records


def check_fusion(records: dict, name: str, channels: list[str], dev: dict | None) -> None:
    """Bound every visible fused score by the component ranks that the run records.

    A component rank is known for its top ten and, with dev.jsonl, for every target image. An unknown
    rank is at least eleven, or absent when the component list is fully visible.
    """
    for qid, fused in records[name].items():
        known = []
        for channel in channels:
            row = records[channel][qid]
            ranks = {hit["image_sha256"]: (i, hit["page_id"]) for i, hit in enumerate(row["hits"], 1)}
            if dev is not None and row["metrics"]:
                for sha, rank in zip(dev[qid]["targets"], row["metrics"]["all"]["ranks"], strict=True):
                    ranks.setdefault(sha, (rank, None))
            known.append((ranks, row["n_ranked"] <= TOP))
        sizes = [records[channel][qid]["n_ranked"] for channel in channels]
        need(max(sizes) <= fused["n_ranked"] <= sum(sizes), f"{name} {qid}: fused length is impossible")

        def bounds(sha, known=known):
            low = high = Fraction(0)
            pages = []
            for ranks, complete in known:
                rank, page = ranks.get(sha, (None, None))
                if rank is not None:
                    low += Fraction(1, RRF_K + rank)
                    high += Fraction(1, RRF_K + rank)
                    pages += [(rank, page)] if page is not None else []
                elif sha not in ranks and not complete:
                    high += Fraction(1, RRF_K + TOP + 1)
            return float(low), float(high), pages

        for hit in fused["hits"]:
            low, high, pages = bounds(hit["image_sha256"])
            inside = low * (1 - 1e-12) <= hit["score"] <= high * (1 + 1e-12)
            need(inside, f"{name} {qid}: fused score contradicts the component ranks")
            need(not pages or hit["page_id"] == min(pages)[1], f"{name} {qid}: fused page is not the best")
        if not fused["metrics"]:
            continue
        for i, rank in enumerate(fused["metrics"]["all"]["ranks"]):
            parts = [records[channel][qid]["metrics"]["all"]["ranks"][i] for channel in channels]
            need(
                (rank is None) == all(part is None for part in parts),
                f"{name} {qid}: fused target presence",
            )
            if rank is not None and rank > TOP and dev is not None:
                last = fused["hits"][-1]["score"]
                exact = bounds(dev[qid]["targets"][i])[0]
                need(exact <= last * (1 + 1e-12), f"{name} {qid}: target outranked by a lower fused score")


# Statistics


def mean(values: list) -> Fraction | None:
    return sum(values, Fraction(0)) / len(values) if values else None


def within(entry: dict, k: int = TOP) -> int:
    return sum(rank is not None and rank <= k for rank in entry["ranks"])


def recall(entry: dict, k: int = TOP) -> Fraction:
    return Fraction(within(entry, k), len(entry["ranks"]))


def reciprocal(entry: dict) -> Fraction:
    found = [rank for rank in entry["ranks"] if rank is not None]
    return Fraction(1, min(found)) if found else Fraction(0)


def complete(entry: dict) -> Fraction:
    return Fraction(within(entry) == len(entry["ranks"]))


def summarize(rows: dict[str, dict], stratum: str, hops: dict | None) -> dict | None:
    """Each question with a target in the stratum counts once, whatever its number of targets."""
    data = {qid: row["metrics"][stratum] for qid, row in rows.items() if stratum in row["metrics"]}
    if not data:
        return None
    several = [entry for entry in data.values() if len(entry["ranks"]) >= 2]
    result = {
        "n": len(data),
        "families": len({rows[qid]["family_id"] for qid in data}),
        "recall_1": mean([recall(entry, 1) for entry in data.values()]),
        "recall_3": mean([recall(entry, 3) for entry in data.values()]),
        "recall_10": mean([recall(entry) for entry in data.values()]),
        "mrr": mean([reciprocal(entry) for entry in data.values()]),
        "complete_10": mean([complete(entry) for entry in data.values()]),
        "multi_page_n": len(several),
        "multi_page_complete_10": mean([complete(entry) for entry in several]),
    }
    if hops is not None:
        stepwise = [entry for qid, entry in data.items() if hops[qid] is True]
        result["multi_hop_n"] = len(stepwise)
        result["multi_hop_complete_10"] = mean([complete(entry) for entry in stepwise])
    return result


def best(summaries: dict, names, stratum: str) -> str | None:
    """Recall@10, complete coverage, MRR, untranslated first, then name. Exact rational means."""

    def key(name):
        row = summaries[name][stratum]
        return -row["recall_10"], -row["complete_10"], -row["mrr"], "bm25_en_" in name, name

    return min((name for name in names if summaries[name][stratum]), key=key, default=None)


def shortlist(summaries: dict) -> tuple[dict, dict, str | None]:
    """Role winners and at most three fusions. Missing roles and repeated parts drop a fusion."""
    text_units = ("_page", "_chunk", "_context")
    lexical = [name for name in BM25 if name.endswith(text_units)]
    embedding = [name for name in NEURAL if name.endswith(text_units)]
    visual = [name for name in NEURAL if name.endswith(("_image", "_crop"))]
    whole_page = [name for name in NEURAL if name.endswith("_image")]
    captions = [name for name in SINGLES if name.endswith("_caption")]
    roles = {
        "lexical": best(summaries, lexical, "text"),
        "semantic": best(summaries, embedding, "text"),
        "text": best(summaries, lexical + embedding + whole_page, "text"),
        "visual": best(summaries, visual, "figure"),
        "figure": best(summaries, visual + captions, "figure"),
    }
    fusions = {}
    for combination in (("lexical", "semantic"), ("text", "figure"), ("lexical", "semantic", "visual")):
        parts = sorted(roles[role] for role in combination if roles[role] is not None)
        if len(set(parts)) == len(combination):
            fusions["rrf+" + "+".join(parts)] = parts
    with_captions = best(summaries, lexical + embedding + whole_page + captions, "text")
    return roles, fusions, with_captions


@cache
def draws(families: int) -> list[list[int]]:
    """Resampled family positions. Every comparison restarts the same seeded stream."""
    generator = Random(SEED)
    return [[int(generator.random() * families) for _ in range(families)] for _ in range(REPLICATES)]


def compare(rows: dict, reference: dict, stratum: str) -> dict:
    """Paired Recall@10 difference with percentile bounds over whole resampled families."""
    families: dict[str, list[Fraction]] = {}
    for qid, row in rows.items():
        if stratum in row["metrics"]:
            delta = recall(row["metrics"][stratum]) - recall(reference[qid]["metrics"][stratum])
            families.setdefault(row["family_id"], []).append(delta)
    result = {
        "delta_10": mean([delta for group in families.values() for delta in group]),
        "ci_low": None,
        "ci_high": None,
        "adjusted_low": None,
    }
    if len(families) < 2:
        return result
    groups = [families[family] for family in sorted(families)]
    scale = math.lcm(*(delta.denominator for group in groups for delta in group))
    totals = [int(sum(group) * scale) for group in groups]
    sizes = [len(group) for group in groups]
    values = sorted(
        sum(map(totals.__getitem__, pick)) / (sum(map(sizes.__getitem__, pick)) * scale)
        for pick in draws(len(groups))
    )
    last = REPLICATES - 1  # Zero-based percentile positions, rounded outward.
    result["ci_low"] = values[math.floor(Fraction(25, 1000) * last)]
    result["ci_high"] = values[math.ceil(Fraction(975, 1000) * last)]
    result["adjusted_low"] = values[math.floor(Fraction(25, 1000 * GUARD) * last)]
    return result


def replay(records: dict, hops: dict | None) -> tuple[dict, dict, dict, str | None]:
    """Selection, aggregate table and fixed contrasts from the per-question records alone."""
    summaries = {m: {s: summarize(rows, s, hops) for s in STRATA} for m, rows in records.items()}
    single = best(summaries, SINGLES, "all")
    roles, fusions, with_captions = shortlist(summaries)
    table, eligible = {}, []
    for method in sorted(records):
        for stratum in STRATA:
            if summaries[method][stratum] is None:
                continue
            stats = compare(records[method], records[single], stratum)
            table[method, stratum] = {"reference": single, **summaries[method][stratum], **stats}
            promoted = (
                stats["delta_10"] > 0 and stats["adjusted_low"] is not None and stats["adjusted_low"] > 0
            )
            if method in fusions and stratum == "all" and promoted:
                eligible.append(method)
    selected = best(summaries, eligible, "all") or single
    decision = {
        "single": single,
        "roles": roles,
        "fusions": fusions,
        "eligible": eligible,
        "selected": selected,
        "channels": fusions.get(selected, [selected]),
    }
    contrasts = {}
    for method, reference, stratum in CONTRASTS:
        stats = compare(records[method], records[reference], stratum)
        units = [row for row in records[method].values() if stratum in row["metrics"]]
        contrasts[method, reference, stratum] = {
            "n": len(units),
            "families": len({row["family_id"] for row in units}),
            **{key: stats[key] for key in ("delta_10", "ci_low", "ci_high")},
        }
    return decision, table, contrasts, with_captions


# Comparison with the reported artifacts


def same(reported: str | None, value) -> bool:
    """The run writes numbers with twelve significant digits and leaves undefined cells empty."""
    if reported is None or value is None or isinstance(value, str):
        return reported == ("" if value is None else value)
    if type(value) is int:
        return reported == str(value)
    try:
        return math.isclose(float(reported), float(value), rel_tol=1e-11, abs_tol=1e-12)
    except ValueError:
        return False


def show(value) -> str:
    return f"{float(value):.12g} ({value})" if isinstance(value, Fraction) else repr(value)


def compare_table(name: str, reported: dict, expected: dict, deviations: list[str]) -> int:
    for key in sorted(reported.keys() ^ expected.keys()):
        deviations.append(
            f"{name}: row {'/'.join(key)} is {'unexpected' if key in reported else 'missing'}"
        )
    cells = 0
    for key in sorted(reported.keys() & expected.keys()):
        for column, value in expected[key].items():
            cells += 1
            if not same(reported[key].get(column), value):
                found = reported[key].get(column)
                deviations.append(f"{name} {'/'.join(key)} {column}: reported {found!r}, got {show(value)}")
    return cells


def check(run: Path, dev_path: Path | None = None) -> dict:
    """Return the complete report. Raise ``Rejected`` for inconsistent input."""
    manifest = load_run(run)
    dev = None if dev_path is None else load_dev(dev_path, manifest)
    records = load_records(run / "responses.jsonl", dev)
    hops = None if dev is None else {qid: question["multihop"] for qid, question in dev.items()}
    decision, table, contrasts, with_captions = replay(records, hops)
    deviations, notes = [], []

    different = sorted(set(records) ^ (set(SINGLES) | set(decision["fusions"])))
    if different:
        deviations.append(f"responses.jsonl: fusion set differs from the recomputed shortlist: {different}")
    reported = read_json(run / "decision.json")
    need(isinstance(reported, dict), "Invalid decision.json")
    for key in sorted(decision.keys() | reported.keys()):
        if reported.get(key) != decision.get(key):
            found = json.dumps(reported.get(key), sort_keys=True)
            deviations.append(f"decision.json {key}: reported {found}, got {json.dumps(decision.get(key))}")
    scores = read_table(run / "scores.tsv", ("method", "stratum"))
    cells = compare_table("scores.tsv", scores, table, deviations)
    paired = read_table(run / "paired.tsv", ("method", "reference", "stratum"))
    contrast_cells = compare_table("paired.tsv", paired, contrasts, deviations)
    controls = sorted({(key[0], row.get("identity_control_for")) for key, row in scores.items()})
    for method, control in controls:
        if not control:
            continue
        need(method in records and control in records, f"Unknown identity control {method}")
        for qid, row in records[method].items():
            other = records[control][qid]
            if any(row[field] != other[field] for field in ("metrics", "hits", "n_ranked")):
                deviations.append(f"scores.tsv: {method} is no identity control for {control} ({qid})")
                break

    first = records[SINGLES[0]]
    if dev is None:
        notes.append(
            "dev.jsonl was not supplied. Question coverage, families, target image identities, the "
            "link between evidence ranks and the top ten, and both multi-step columns stay unchecked."
        )
    elif any(question["unclear_hops"] for question in dev.values()):
        unclear = sum(question["unclear_hops"] for question in dev.values())
        notes.append(f"{unclear} questions have an empty first hop field. The next declaration is used.")
    if with_captions != decision["roles"]["text"]:
        notes.append(
            f"With caption channels as candidates the text/table role would be {with_captions}, not "
            f"{decision['roles']['text']}. The protocol wording leaves this open. Captions are excluded here."
        )
    if table[decision["single"], "all"]["families"] < 2:
        notes.append("Fewer than two eligible families. Intervals are undefined and no fusion is promoted.")
    return {
        "run": manifest["run_id"],
        "commit": manifest.get("commit"),
        "verdict": "deviations" if deviations else "agreement",
        "inputs_sha256": {
            **{file: manifest["outputs_sha256"][file] for file in FILES},
            **({} if dev_path is None else {DEV_KEY: digest(dev_path)}),
        },
        "counts": {
            "questions": len(first),
            "answerable": sum(bool(row["metrics"]) for row in first.values()),
            "methods": len(records),
            **{f"{s}_n": table.get((decision["single"], s), {}).get("n", 0) for s in STRATA},
            **{f"{s}_families": table.get((decision["single"], s), {}).get("families", 0) for s in STRATA},
        },
        "checked": {
            "records": sum(map(len, records.values())),
            "fused_records": sum(len(rows) for name, rows in records.items() if name not in SINGLES),
            "scores_cells": cells,
            "paired_cells": contrast_cells,
            "decision_keys": len(decision),
        },
        "decision": decision,
        "table": [
            {"method": method, "stratum": stratum, **{k: plain(v) for k, v in row.items()}}
            for (method, stratum), row in table.items()
        ],
        "contrasts": [
            {
                "method": method,
                "reference": reference,
                "stratum": stratum,
                **{k: plain(v) for k, v in row.items()},
            }
            for (method, reference, stratum), row in contrasts.items()
        ],
        "deviations": deviations,
        "notes": notes,
        "not_verifiable": list(NOT_VERIFIABLE),
    }


def plain(value):
    return float(value) if isinstance(value, Fraction) else value


def render(report: dict) -> str:
    def cell(value):
        return "" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)

    counts, decision = report["counts"], report["decision"]
    lines = [
        f"P2 statistics check · {report['run']} · commit {report['commit']}",
        f"Verdict: {report['verdict'].upper()} ({len(report['deviations'])} deviations)",
        f"Questions: {counts['questions']} ({counts['answerable']} answerable), methods {counts['methods']}",
        "Strata (questions/families): "
        + ", ".join(f"{s} {counts[s + '_n']}/{counts[s + '_families']}" for s in STRATA),
        f"Checked: {json.dumps(report['checked'])}",
        f"Recomputed single: {decision['single']}",
        f"Recomputed roles: {json.dumps(decision['roles'])}",
        f"Recomputed fusions: {sorted(decision['fusions'])}, eligible {decision['eligible']}",
        f"Recomputed selection: {decision['selected']}",
        "",
        "Recomputed stratum all, against the best single channel",
        "method\tn\trecall_10\tcomplete_10\tmrr\tdelta_10\tci_low\tci_high\tadjusted_low",
    ]
    columns = ("n", "recall_10", "complete_10", "mrr", "delta_10", "ci_low", "ci_high", "adjusted_low")
    for row in report["table"]:
        if row["stratum"] == "all":
            lines.append("\t".join([row["method"], *(cell(row[column]) for column in columns)]))
    for title, key in (
        ("Deviations", "deviations"),
        ("Notes", "notes"),
        ("Not verifiable", "not_verifiable"),
    ):
        lines += ["", f"{title}: {len(report[key])}", *("- " + text for text in report[key])]
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path, help="finished runs/search-evaluate-* directory")
    parser.add_argument("--dev", type=Path, help="locked benchmark/dev.jsonl bound by the run")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    options = parser.parse_args(arguments)
    try:
        report = check(options.run, options.dev)
    except Rejected as error:
        print(f"REJECTED: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True) if options.json else render(report))
    return 1 if report["deviations"] else 0


if __name__ == "__main__":
    sys.exit(main())
