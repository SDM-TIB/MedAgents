"""Independent citation agreement after the registered phase closes.

This exploratory analysis uses only stored citations. It does not evaluate a
search ranking or model correctness. It never opens the test question file.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from eval import core, stats
from eval.core import ROOT, SEED, read, require, rows, sha
from infra import record
from infra.study_design import location
from paper import register
from retrieval.records import LOCK, lock_hashes, verify

DESIGN = """Citation alignment v1, exploratory. Motivated by the failed automated
content controls after development screening. No study endpoint, arm, ranking or
model choice changes. Use all answerable formulations, including abstentions and
failures, for the two generators at S0, S1, S2, S3 and S3 without images.
Use the union of final cited catalogue page IDs. Discard unknown and unseen
pages. Only P5 status 'answered' can match. The exact-page indicator requires
equality to the complete reference page-ID set, at least one citation per
claim, and no unknown or unseen citation. Report also any and complete overlap
on page IDs, complete overlap after collapsing identical image hashes, extra
pages and invalid citations. Count references once per page regardless of region
count. For exact matches report descriptive intervals and all nine registered
non-writing candidate-minus-baseline contrasts, resampling whole families using
the P5 seed and replicate count. Include both reader formulations. Only the
full denominator is used for contrasts. No model calls, page ranking or
significance tests. Agreement does not establish support or correctness. Other
genuine evidence may exist. Report this apart from the registered strict score.
"""
CATALOGUE = "corpus/pages.tsv"
METRICS = ("exact", "any_page", "all_pages", "all_images", "extra", "invalid", "cited")
STAGES = {"s0", "s1", "s2", "s3"}


def specification():
    dev = read(location("dev") / "design.json")
    return {
        "version": 1,
        "description": DESIGN,
        "benchmark": sha(ROOT / LOCK),
        "code": sha(Path(__file__)),
        "statistics": sha(Path(stats.__file__)),
        "seed": SEED,
        "replicates": core.CONFIG["bootstrap_replicates"],
        "arms": sorted(k for k, a in dev["arms"].items() if a["stage"] in STAGES),
        "contrasts": {k: v for k, v in dev["comparisons"].items() if not v["skills"]},
    }


def freeze():
    require(not location("test").exists(), "Register before the test design")
    spec = specification()
    inputs = [Path(__file__), Path(stats.__file__), location("dev") / "design.json", ROOT / LOCK]
    with record.run("citation-design", inputs, {"selection": False, "exploratory": True}) as out:
        record.write(out / "plan.json", spec)


def registered(folder):
    folder = (ROOT / folder).resolve(strict=True)
    require(folder.parent == ROOT / "runs" and "-citation-design-" in folder.name, "Wrong plan location")
    manifest = read(folder / "manifest.json")
    require(manifest["abort"] is None and manifest["run_id"] == folder.name, "Unfinished plan")
    verify(folder / "plan.json", manifest["outputs_sha256"]["plan.json"])
    require(read(folder / "plan.json") == specification(), "Changed citation plan")
    return manifest


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def references(evidence, catalogue):
    targets = defaultdict(set)
    for row in evidence:
        require(
            row["page_id"] in catalogue and catalogue[row["page_id"]] == row["image_sha256"],
            "Reference and catalogue disagree",
        )
        targets[row["question_id"]].add(row["page_id"])
    return dict(targets)


def indicators(score, response, needed, catalogue):
    require(needed and needed <= catalogue.keys(), "Missing or unknown reference")
    claims = response["claims"] if score["status"] == "answered" else []
    pages = {page for claim in claims for page in claim["pages"]}
    cited = (pages & catalogue.keys()) - set(response.get("pages_unseen") or [])
    invalid = pages != cited
    complete = bool(claims) and all(c["pages"] for c in claims)
    return {
        "exact": complete and not invalid and cited == needed,
        "any_page": bool(cited & needed),
        "all_pages": needed <= cited,
        "all_images": {catalogue[p] for p in needed} <= {catalogue[p] for p in cited},
        "extra": bool(cited - needed),
        "invalid": invalid,
        "cited": bool(cited),
    }


def measure(scores, responses, targets, catalogue):
    score_ids = {s["question_id"] for s in scores}
    by_id = {r["question_id"]: r for r in responses}
    require(
        score_ids == by_id.keys() and len(scores) == len(responses) == len(score_ids),
        "Answers and scores are not one to one",
    )
    results = []
    for score in scores:
        qid = score["question_id"]
        require(score["answerable"] == (qid in targets), "Reference availability differs from the score")
        if not score["answerable"]:
            continue
        row = {key: score[key] for key in ("question_id", "family_id", "answerable", "audience")}
        row.update(indicators(score, by_id[qid], targets[qid], catalogue))
        results.append(row)
    require(results, "No answerable questions")
    return results


def summarize(data, contrasts):
    arms, pairs = {}, {}
    for arm, records in data.items():
        counts = {metric: sum(r[metric] for r in records) for metric in METRICS}
        arms[arm] = {
            **counts,
            "interval": stats.bootstrap([(r["family_id"], int(r["exact"])) for r in records]),
        }
    for key, pair in contrasts.items():
        matched = stats.pair_rows(data[pair["baseline"]], data[pair["candidate"]])
        pairs[key] = stats.paired(matched, "exact")
    return {"arms": arms, "contrasts": pairs}


def completed(phase, registration):
    directory = location(phase)
    plan = read(directory / "design.json")
    panel = register.panel(phase)  # requires a complete phase and all matching run and replay receipts
    pinned = None
    if phase == "test":
        sealed, checksum, _ = core.validate_test_plan(
            directory / "evaluation.json", provider=plan["judge_provider"]
        )
        root = ROOT / "build/eval-seals" / sealed["lock_sha256"]
        require(
            read(root / "plan.sha256") == checksum
            and sealed["design_sha256"] == sha(directory / "design.json"),
            "Unverified evaluation plan",
        )
        pinned = sealed["arms"]
        require(
            datetime.fromisoformat(registration["finished"])
            < min(
                datetime.fromisoformat(read(directory / f"generate-{k}.json")["started"]) for k in pinned
            ),
            "Late citation plan",
        )
    spec = specification()
    arms = {arm["id"]: arm["run"] for arm in panel["arms"] if arm["id"] in spec["arms"]}
    require(
        sorted(arms) == spec["arms"]
        and {k: v for k, v in plan["comparisons"].items() if not v["skills"]} == spec["contrasts"],
        "Unexpected registered roles",
    )
    files = {}
    for key, name in arms.items():
        folder = ROOT / "runs" / name
        response = ROOT / "runs" / plan["arms"][key]["run_id"] / "responses.jsonl"
        require(
            response.resolve() == response and response.parent.parent == ROOT / "runs",
            "Indirect response path",
        )
        meta = read(folder / "manifest.json")
        params = meta["parameters"]
        require(
            params["split"] == phase and (ROOT / params["responses"]).resolve() == response,
            "Unmatched score input",
        )
        verify(response, meta["inputs_sha256"][response.relative_to(ROOT).as_posix()])
        if pinned is not None:
            require(
                params["arm"] == key and ROOT / params["plan"] == directory / "evaluation.json",
                "Unmatched test registration",
            )
            verify(response, pinned[key])
        else:
            verify(response, read(response.parent / "manifest.json")["outputs_sha256"]["responses.jsonl"])
        verify(folder / "scores.jsonl", meta["outputs_sha256"]["scores.jsonl"])
        files[key] = (folder / "scores.jsonl", response)
    return files


def audit(phase, folder):
    require(phase in ("dev", "test"), "Wrong phase")
    manifest = registered(folder)
    files = completed(phase, manifest)
    lock = lock_hashes(ROOT / LOCK)
    reference = "benchmark/dev.jsonl" if phase == "dev" else "benchmark/evidence.tsv"
    for name in (CATALOGUE, reference):
        require((ROOT / name).resolve() == ROOT / name, "Indirect reference input")
        verify(ROOT / name, lock[name])
    inputs = [
        Path(__file__),
        Path(stats.__file__),
        folder / "manifest.json",
        folder / "plan.json",
        ROOT / LOCK,
        ROOT / CATALOGUE,
        ROOT / reference,
        location(phase) / "design.json",
        location(phase) / "complete.json",
    ]
    if phase == "test":
        inputs.append(location(phase) / "evaluation.json")
        inputs.extend(sorted(location(phase).glob("generate-*.json")))
    for score, response in files.values():
        inputs.extend((score.parent / "manifest.json", score, response))
    with record.run(
        "citation-audit", inputs, {"phase": phase, "selection": False, "exploratory": True}, seed=SEED
    ) as out:
        pages = list(table(ROOT / CATALOGUE))
        catalogue = {p["page_id"]: p["image_sha256"] for p in pages}
        require(len(catalogue) == len(pages), "Duplicate page ID")
        evidence = (
            table(ROOT / reference)
            if phase == "test"
            else (
                {**b, "question_id": q["question_id"]}
                for q in rows(ROOT / reference)
                for b in q["evidence"]
            )
        )
        targets = references(evidence, catalogue)
        data = {arm: measure(rows(s), rows(r), targets, catalogue) for arm, (s, r) in files.items()}
        for arm, observations in data.items():
            core.write_rows(out / f"{arm}.jsonl", observations)
        record.write(out / "summary.json", summarize(data, specification()["contrasts"]))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "dev", "test"))
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    require(bool(args.plan) == (args.action != "freeze"), "Provide a plan only for completed phases")
    if args.action == "freeze":
        freeze()
    else:
        audit(args.action, args.plan)
