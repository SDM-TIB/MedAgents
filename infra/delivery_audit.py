"""Audit delivery of the fixed retrieval and image conditions after generation.

This diagnostic reads completed private traces only. It never requests another
answer, opens a benchmark question file, chooses a model or modifies a score.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

from eval.core import ROOT, read, require, sha
from infra import record
from infra.study_design import PHASES, location
from retrieval.records import checked_dir, rows, verify

FIXED = ("s1", "s2")
SEARCH = (*FIXED, "s3")


def signature(text):
    return hashlib.sha256(text.strip().encode()).hexdigest()


def inspect_trace(events, row, arm, pages, budget):
    """Retrieve page order and source identity, without saving any prompt or query."""
    searches, prompt_images, issues = [], [], Counter()
    seen_prompt = False
    for event in events:
        require(
            event["question_id"] == row["question_id"] and event["run_id"] == arm["run_id"],
            "Unexpected trace owner",
        )
        if event["source"] == "loop" and event["type"] == "prompt":
            require(not seen_prompt, "Repeated initial prompt")
            seen_prompt = True
            prompt_images = event.get("images", [])
        if (event["source"], event["type"]) != ("tools", "tool_result"):
            continue
        if not arm["images"] and event.get("images"):
            issues["tool_image_in_text_control"] += 1
        if event["name"] != "search_corpus":
            continue
        if event["status"] != "ok":
            issues["search_" + event["status"]] += 1
            continue
        ids = event["page_ids"]
        require(set(ids) <= pages.keys() and not event.get("unknown_page_ids"), "Unknown search hit")
        require(
            len(ids) <= budget["search"]["top_k"] and len({pages[x] for x in ids}) == len(ids),
            "Repeated search hit or too many pages",
        )
        searches.append((signature(event["query"]), tuple(ids), event["duration_s"]))
    if not seen_prompt:
        issues["no_prompt"] += 1
    if row.get("prompt_images") != len(prompt_images):
        issues["prompt_count_mismatch"] += 1
    if (row.get("searches_used") or 0) > budget["search"]["calls"]:
        issues["budget_overrun"] += 1
    if not arm["images"] and (row.get("images_delivered") or prompt_images):
        issues["image_in_text_control"] += 1
    if arm["stage"] in FIXED:
        if len(searches) != 1 or row.get("searches_used") != 1:
            issues["fixed_search_not_delivered_once"] += 1
        expected = []
        if arm["stage"] == "s2" and searches:
            expected = list(searches[0][1][: budget["rag"]["image_pages"]])
        if [img.get("page_id") for img in prompt_images] != expected:
            issues["wrong_prompt_pages"] += 1
        if any(
            img.get("page_id") not in pages or pages[img["page_id"]] != img.get("source_sha256")
            for img in prompt_images
        ):
            issues["wrong_image_source"] += 1
    return searches, issues


def compare(left, right):
    """Compare every assigned ID. Failures are retained as unavailable."""
    require(left.keys() == right.keys(), "Different assignments")
    aggregate = Counter()
    different = []
    for qid, a in left.items():
        b = right[qid]
        if a is None or b is None:
            result = "unavailable"
        elif a[0] != b[0]:
            result = "query_changed"
        elif a[1] == b[1]:
            result = "identical"
        elif sorted(a[1]) == sorted(b[1]):
            result = "order_changed"
        else:
            result = "pages_changed"
        aggregate[result] += 1
        if result != "identical":
            different.append({"question_id": qid, "outcome": result})
    return {"n": len(left), "counts": dict(aggregate), "differences": different}


def load_reference(frozen, inputs):
    """Read only the development queries exported for P2 and the winning ranking."""
    index = checked_dir(ROOT, Path(frozen["index"]), "build")
    verify(index / "index.json", frozen["index_sha256"])
    queries = index / "queries.jsonl"
    verify(queries, read(index / "index.json")["files"][queries.name])
    by_id = {q["id"]: signature(q["text"]) for q in rows(queries)}
    evaluation = checked_dir(ROOT, ROOT / "runs" / frozen["run_id"], "runs")
    manifest = evaluation / "manifest.json"
    verify(manifest, frozen["evaluation_manifest_sha256"])
    responses = evaluation / "responses.jsonl"
    verify(responses, read(manifest)["outputs_sha256"][responses.name])
    inputs.extend([queries, manifest, responses])
    result = {}
    for entry in rows(responses):
        if entry["method"] == frozen["selected"]:
            qid = entry["question_id"]
            require(qid in by_id and qid not in result, "Invalid P2 assignment")
            result[qid] = (by_id[qid], tuple(hit["page_id"] for hit in entry["hits"]))
    require(result.keys() == by_id.keys(), "Incomplete P2 reference")
    return result


def files(arm, lock, expected):
    folder = ROOT / "runs" / arm["run_id"]
    require(folder.resolve() == folder and folder.parent == ROOT / "runs", "Bad run location")
    manifest = folder / "manifest.json"
    meta = read(manifest)
    require(
        meta["state"] == "completed"
        and meta["run_id"] == arm["run_id"]
        and meta["stage"] == arm["stage"]
        and meta["images"] == arm["images"]
        and meta["model"]["name"] == arm["model"]
        and meta["retrieval"]["frozen_sha256"] == lock
        and meta["benchmark"]["sha256"] == expected,
        "Unexpected or incomplete search arm",
    )
    response = folder / "responses.jsonl"
    verify(response, meta["outputs_sha256"][response.name])
    if "reuse_sha256" in arm:
        verify(response, arm["reuse_sha256"])
    return manifest, response


def collect(arm, manifest, path, pages, page_orders):
    meta = read(manifest)
    counts, delivery, latency = Counter(), Counter(), []
    records, used = {}, set()
    for row in rows(path):
        qid = row["question_id"]
        require(qid not in records and row["run_id"] == arm["run_id"], "Duplicate or foreign answer")
        records[qid] = None
        name = row.get("trace")
        if not name:
            require(row["status"] == "error", "Missing trace for a completed answer")
            counts["no_trace"] += 1
            continue
        trace = path.parent / name
        require(
            trace.resolve() == trace and trace.parent == path.parent / "traces" and trace not in used,
            "Indirect or repeated trace",
        )
        used.add(trace)
        verify(trace, meta["outputs_sha256"][name])
        results, issues = inspect_trace(rows(trace), row, arm, pages, meta["budget"])
        counts.update(issues)
        delivery["prompt_images"] += row.get("prompt_images") or 0
        delivery["tool_images"] += row.get("images_delivered") or 0
        delivery["successful_searches"] += len(results)
        delivery["questions_with_hits"] += int(any(ids for _, ids, _ in results))
        for query, ids, seconds in results:
            page_orders[query].append(ids)
            latency.append(seconds)
        if len(results) == 1:
            records[qid] = results[0][:2]
    require(len(records) == meta["benchmark"]["questions"], "Incomplete arm")
    return records, {
        "n": len(records),
        "issues": dict(counts),
        "delivery": dict(delivery),
        "median_search_s": median(latency) if latency else None,
        "max_search_s": max(latency, default=None),
    }


def audit(phase):
    design = location(phase) / "design.json"
    plan = read(design)
    require(plan["phase"] == phase, "Wrong phase")
    lock = plan["locks"]["retrieval"]
    frozen_path = ROOT / "retrieval/FROZEN.yaml"
    verify(frozen_path, lock)
    frozen = read(frozen_path)
    table = ROOT / "corpus/pages.tsv"
    verify(table, frozen["inputs_sha256"]["files"]["corpus/pages.tsv"])
    with table.open(encoding="utf-8-sig", newline="") as stream:
        pages = {p["page_id"]: p["image_sha256"] for p in csv.DictReader(stream, delimiter="\t")}
    sources = [Path(__file__), design, frozen_path, table]
    jobs = {}
    for key, arm in plan["arms"].items():
        if arm["stage"] in SEARCH:
            jobs[key] = files(arm, lock, plan["question_sha256"])
            sources.extend(jobs[key])
    ranks = {"p2": load_reference(frozen, sources)} if phase == "dev" else {}
    params = {"phase": phase, "frozen_sha256": lock, "selection": False, "arms": sorted(jobs)}
    with record.run("delivery-audit", sources, params) as folder:
        page_orders, arms = defaultdict(list), {}
        for key, pair in jobs.items():
            arm = plan["arms"][key]
            fixed, arms[key] = collect(arm, *pair, pages, page_orders)
            if arm["stage"] in FIXED:
                ranks[key] = fixed
        pairs = {f"{a}__{b}": compare(ranks[a], ranks[b]) for a, b in combinations(ranks, 2)}
        repeated = [orders for orders in page_orders.values() if len(orders) > 1]
        record.write(
            folder / "audit.json",
            {
                "arms": arms,
                "pairs": pairs,
                "distinct_queries": len(page_orders),
                "repeated_queries": len(repeated),
                "repeated_with_different_rankings": sum(len(set(orders)) > 1 for orders in repeated),
            },
        )
        require(
            sha(design) == read(folder / "start.json")["inputs_sha256"][str(design.relative_to(ROOT))],
            "Design changed during audit",
        )
    return folder


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=PHASES)
    audit(cli.parse_args().phase)
