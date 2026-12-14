"""Cache public first queries from the frozen live search for paired comparisons."""

from __future__ import annotations

import math
from pathlib import Path

from agent.harness import config
from agent.harness.loop import public_question
from eval.core import ROOT, read, require, rows, sha, write_rows
from infra.record import run
from infra.refine.cohort import PLAN
from infra.refine.trace_audit import FROZEN, LINEAGE, LINEAGE_HASH, checked, searches

SPLIT = ROOT / "runs/20261214T070519Z-refine-split-5c68bd9c0e"
SPLIT_HASH = "ba66e658fd38fc20d594a87a4bb4cee43d627455bccd8c6662fc2280c8492929"


def cached_question(q, trace):
    """The cache key is the entire unmodified question. No response or answer key."""
    require(public_question(q) == q, "Unexpected private question field")
    hits = searches(trace)
    require(len(hits) == 1 and hits[0]["query"] == q["question"], "Query mismatch")
    event = hits[0]
    require(event["question_id"] == q["question_id"], "Wrong search")
    ranking = list(zip(event["page_ids"], event["scores"], strict=True))
    require(len(ranking) == 10 and len(set(event["page_ids"])) == 10, "Incomplete ranking")
    require(all(math.isfinite(v) for _, v in ranking), "Nonfinite score")
    return {"query": q["question"], "ranking": ranking}


def prepare(questions):
    require(sha(LINEAGE) == LINEAGE_HASH, "Changed lineage")
    lineage = read(LINEAGE)
    index = lineage["panels"]["dev"]["arms"]["astra_s2"]
    reference = lineage["runs"][index]["generation"]
    prior = ROOT / "runs" / reference["run_id"]
    manifest = prior / "manifest.json"
    require(sha(manifest) == reference["manifest_sha256"], "Changed prior")
    meta = read(manifest)
    require(meta["state"] == "completed" and meta["stage"] == "s2", "No reference run")
    require(meta["retrieval"]["frozen_sha256"] == sha(FROZEN), "Changed retrieval")
    require(meta["corpus"]["sha256"] == sha(config.DEFAULT_CORPUS), "Changed corpus")
    files = [checked(prior, meta, f"traces/{q['question_id']}.jsonl") for q in questions]
    records = [cached_question(q, rows(trace)) for q, trace in zip(questions, files, strict=True)]
    return [LINEAGE, manifest, *files], records


def cache():
    require(sha(SPLIT / "manifest.json") == SPLIT_HASH, "Unknown partition")
    work = checked(SPLIT, read(SPLIT / "manifest.json"), "work.jsonl")
    questions = rows(work)
    inputs, data = prepare(questions)
    inputs.extend(
        [
            SPLIT / "manifest.json",
            work,
            PLAN,
            Path(__file__),
            Path(__file__).with_name("trace_audit.py"),
            FROZEN,
            config.DEFAULT_CORPUS,
        ]
    )
    with run("refine-initial", inputs, {"scope": "work", "k": 10, "count": len(data)}) as folder:
        write_rows(folder / "questions.jsonl", questions)
        write_rows(folder / "cache.jsonl", data)


if __name__ == "__main__":
    cache()
