"""Follow development retrieval measurements to the original, private rankings.

The published artifact contains only aggregate statistics. Inspecting the
top ten per question requires the private run. No prompt, question text or
reference annotation file is needed to reconstruct the recorded ranks.
"""

from __future__ import annotations

import csv

from eval import core
from retrieval.metrics import SLICES

from .guards import GuardError
from .spec import NAME


def _check(condition, message):
    if not condition:
        raise GuardError("run-integrity", message)


def contributions(records, method, reference, group):
    """Match the two rankings on the exact stratum, question ID and family."""
    lookup = {name: {} for name in (method, reference)}
    for record in records:
        name = record["method"]
        if name not in lookup or group not in record["metrics"]:
            continue
        qid = record["question_id"]
        _check(qid not in lookup[name], "Repeated retrieval question")
        lookup[name][qid] = record
    target = lookup[method]
    control = lookup[reference]
    _check(target.keys() == control.keys() and target, "Unpaired retrieval records")
    for qid, candidate in sorted(target.items()):
        baseline = control[qid]
        _check(candidate["family_id"] == baseline["family_id"], "Changed retrieval family")
        a = candidate["metrics"][group]
        b = baseline["metrics"][group]
        _check(
            a["gold"] == b["gold"] == len(a["ranks"]) == len(b["ranks"]) > 0,
            "Changed target count in paired retrieval records",
        )
        yield candidate, baseline


def detail(record, group):
    r = record["metrics"][group]
    ranks = {x for x in r["ranks"] if x is not None}
    lines = [
        f"  {record['method']} {r['r10']}/{r['gold']} at ten, target ranks {core.canonical(r['ranks'])}"
    ]
    for rank, hit in enumerate(record["hits"], 1):
        role = "target" if rank in ranks else "other"
        lines.append(f"    {rank:2d} {role} {hit['page_id']} image {hit['image_sha256']}")
    return lines


def trace(cell, runs, question):
    source = cell["sources"][0]
    name = source["run_id"]
    _check(NAME.fullmatch(name) and name.startswith("search-"), "Invalid search run ID")
    run = runs[name]
    folder = core.ROOT / "runs" / name
    path = folder / "manifest.json"
    if not path.is_file() and question is None:
        return ["Private retrieval rankings unavailable in this copy."]
    _check(
        path.is_file() and path.resolve() == path and core.sha(path) == run["manifest_sha256"],
        "Missing or changed retrieval run",
    )
    meta = core.read(path)
    _check(meta["run_id"] == name and meta["abort"] is None, "Unfinished search run")
    for file in ("scores.tsv", "responses.jsonl"):
        path = folder / file
        _check(
            path.is_file() and path.resolve() == path and core.sha(path) == meta["outputs_sha256"][file],
            "Missing or changed retrieval record",
        )
    _check(
        meta["outputs_sha256"]["scores.tsv"] == run["files_sha256"]["scores.tsv"],
        "Retrieval table differs from the paper",
    )
    method, group, column = source["pointer"].split("/")
    _check(group in SLICES, "Unknown retrieval stratum")
    with (folder / "scores.tsv").open(encoding="utf-8", newline="") as stream:
        matches = [
            row
            for row in csv.DictReader(stream, delimiter="\t")
            if row["method"] == method and row["stratum"] == group
        ]
    _check(len(matches) == 1, "Ambiguous retrieval row")
    summary = matches[0]
    # The supplement names the selected search in its aggregate but records
    # the exact replay of that search under the internal name 'frozen'.
    reference = "frozen" if run["kind"] in {"p2-figure-text", "p2-concepts"} else summary["reference"]
    paired = list(contributions(core.rows(folder / "responses.jsonl"), method, reference, group))
    _check(
        len(paired) == int(summary["n"])
        and len({a["family_id"] for a, _ in paired}) == int(summary["families"]),
        "Wrong retrieval denominator",
    )
    lines = [f"questions: {len(paired)} in subset {group!r} of {name}/responses.jsonl"]
    difference = column in {"delta_10", "ci_low", "ci_high"}
    for record, control in paired:
        key = record["question_id"]
        if question is not None and key != question:
            continue
        metric = record["metrics"][group]
        lines.append(f"  {key}\t{record['family_id']}\ttarget ranks {core.canonical(metric['ranks'])}")
        if question is not None:
            lines += detail(record, group)
            if difference and method != reference:
                lines += detail(control, group)
            return lines
    if question is not None:
        raise GuardError("unknown-cell", f"{question} is not in this retrieval denominator")
    return lines
