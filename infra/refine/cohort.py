"""Separate development families before examining individual mistakes."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from agent.harness.loop import public_question
from eval.core import require, rows, write_rows
from infra.record import ROOT, run, sha, write

DEV = ROOT / "benchmark/dev.jsonl"
DEV_HASH = "e5d3dbcb5f7421a8925ef43cf2ba1feebec67e1e3c27acec63da53f10f685ddc"
PLAN = ROOT / "protocols/P6-development.md"
RESERVED = frozenset({"aha-acc-hf", "hfsa-2010-jcf", "cied-monitoring"})


def identifiers(q):
    yield "family", q["family_id"]
    yield "seed", q["seed_id"]
    yield "verification", q["verification_id"]
    yield "text", " ".join(q["question"].casefold().split())
    for statement in q["statement_ids"]:
        yield "statement", statement
    for hit in q["evidence"]:
        yield "image", hit["image_sha256"]
        yield "work", hit["page_id"].rsplit("_p", 1)[0]


def partition(questions):
    groups = {"work": [], "reserved": []}
    seen = {}
    seeds = Counter()
    ids = set()
    for q in questions:
        require(q["split"] == "dev" and q["question_id"] not in ids, "Unexpected question")
        ids.add(q["question_id"])
        group = "reserved" if q["family_id"] in RESERVED else "work"
        groups[group].append(q)
        seeds[q["seed_id"], q["audience"]] += 1
        for key in identifiers(q):
            require(seen.setdefault(key, group) == group, f"Overlapping {key[0]}")
    for seed, _ in seeds:
        require(seeds[seed, "expert"] == seeds[seed, "patient"] == 1, "Broken pair")
    return groups


def groups():
    require(sha(DEV) == DEV_HASH, "Wrong development edition")
    parts = partition(rows(DEV))
    for group, expected in (("work", (66, 52)), ("reserved", (36, 30))):
        data = parts[group]
        require((len(data), sum(q["answerable"] for q in data)) == expected, "Wrong cohort")
    return parts


def working():
    return {q["question_id"]: q for q in groups()["work"]}


def separate():
    with run("refine-split", [Path(__file__), DEV, PLAN], {"reserved": sorted(RESERVED)}) as folder:
        summary = {}
        for group, data in groups().items():
            summary[group] = {
                "questions": len(data),
                "seeds": len({q["seed_id"] for q in data}),
                "families": len({q["family_id"] for q in data}),
                "answerable": sum(q["answerable"] for q in data),
            }
            write_rows(folder / f"{group}.jsonl", [public_question(q) for q in data])
        write(folder / "counts.json", summary)
        print(summary)


if __name__ == "__main__":
    separate()
