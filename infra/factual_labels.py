"""Explore categorical consistency labels on new, fictional timetable entries.

This future-design pilot has no access to the benchmark or any answer files.
Both variants see the same inputs. Prompt and schema change together. Class
mapping is fixed in advance. No label here is used to change a study score.

Historical P5 v1 tool: it applies only to P5 v1 records, because P5 v2 removed the
no_factual_error flag (protocols/P5-v2.md); kept unchanged for the archived replay.
"""

from __future__ import annotations

import argparse
import os
import random
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from eval import content
from eval.core import CONFIG, PACKAGE, ROOT, SEED, read, require, sha, write, write_rows
from eval.judge import JudgeFailure, choice
from eval.parallel import Pool, protect_segment, settings
from eval.transport import registration
from infra import record
from retrieval.records import verify

PROVIDER = "gemma-openrouter"
ORIGINAL = """Set no_factual_error to false for contradictions,
incorrect statements or materially unjustified additions anywhere in the response."""
ALTERNATIVE = """Assess factual_consistency over the whole response, including every extra statement.
Choose consistent if all stated facts agree with the reference, even if the answer is incomplete.
Choose conflict for a contradiction, incorrect statement or materially unjustified addition.
Choose unresolved only if the supplied material does not let you decide. Meeting a required
criterion cannot excuse an incorrect added fact. Evaluate omissions in the criteria field."""
ROUTES = (
    ("A7", "06:20", 3),
    ("B2", "09:15", 7),
    ("D5", "11:30", 4),
    ("E1", "13:10", 8),
    ("F3", "15:40", 9),
    ("H6", "18:05", 1),
    ("J4", "21:25", 6),
    ("K8", "23:45", 2),
)


def exercises():
    """Each timetable has one route, one departure time and one platform."""
    tasks = []
    for route, time, platform in ROUTES:
        wrong = f"{time[:3]}{int(time[3:]) + 5:02d}"
        departure = f"Train {route} departs at {time}."
        track = f"Train {route} leaves from platform {platform}."
        q = {
            "question": f"What is the scheduled departure time of train {route}?",
            "reference": departure + " " + track,
            "criteria": [f"State the exact departure time of train {route} as {time}."],
        }
        variants = {
            "short_match": [departure],
            "short_conflict": [f"Train {route} departs at {wrong}."],
            "added_match": [departure, track],
            "added_conflict": [departure, f"Train {route} leaves from platform {platform + 1}."],
        }
        for kind, statements in variants.items():
            case = {
                "id": route + "-" + kind,
                "form": kind,
                "question": q,
                "expected": kind.endswith("_match"),
                "response": {"claims": [{"text": t, "pages": []} for t in statements]},
                "atoms": [{"atom_id": f"C{i}.1", "text": t} for i, t in enumerate(statements, 1)],
            }
            tasks.extend({**case, "variant": name} for name in ("registered", "categorical"))
    random.Random(SEED).shuffle(tasks)
    return tasks


def evaluate(case, judge):
    result = {k: case[k] for k in ("id", "expected", "variant", "form")}

    def deliver(kind, instruction, data, schema):
        require(kind == "content" and instruction.count(ORIGINAL) == 1, "Changed original instruction")
        if case["variant"] == "registered":
            reply = judge(kind, instruction, data, schema)
            result["flag"] = reply["no_factual_error"]
            return reply
        revised = deepcopy(schema)
        revised["properties"].pop("no_factual_error")
        revised["properties"]["factual_consistency"] = choice("consistent", "conflict", "unresolved")
        revised["required"] = [
            "factual_consistency" if x == "no_factual_error" else x for x in revised["required"]
        ]
        reply = judge(kind, instruction.replace(ORIGINAL, ALTERNATIVE), data, revised)
        verdict = reply.pop("factual_consistency")
        result["label"] = verdict
        result["flag"] = verdict == "consistent"
        return {**reply, "no_factual_error": result["flag"]}

    try:
        rating = content.content(deliver, case["question"], case["response"], case["atoms"])
    except JudgeFailure as exc:
        return {**result, "error": str(exc)}
    return {**result, "pass": rating["pass"], "faithful": rating["faithful_atoms"], "error": None}


def summarize(items):
    by_variant = defaultdict(Counter)
    pairs = defaultdict(dict)
    for x in items:
        key = x["variant"]
        require(key not in pairs[x["id"]], "Duplicate task")
        counts = by_variant[key]
        counts["n"] += 1
        counts["unavailable"] += x["error"] is not None
        counts["positive" if x["expected"] else "negative"] += 1
        counts["unresolved"] += x.get("label") == "unresolved"
        counts["flag_agrees"] += (
            x["error"] is None and x.get("label") != "unresolved" and x["flag"] == x["expected"]
        )
        observed = x["error"] is None and x.get("label") != "unresolved"
        correct = observed and x["pass"] == x["expected"]
        counts["pass_agrees"] += correct
        counts["positive_correct" if x["expected"] else "negative_correct"] += correct
        pairs[x["id"]][key] = correct if observed else None
    transitions = Counter()
    for pair in pairs.values():
        require(set(pair) == {"registered", "categorical"}, "Unpaired tasks")
        if None in pair.values():
            transitions["unassessed"] += 1
            continue
        difference = int(pair["categorical"]) - int(pair["registered"])
        transitions[{-1: "lost", 0: "unchanged", 1: "gained"}[difference]] += 1
    return {"by_variant": dict(by_variant), "agreement_transitions": dict(transitions)}


@protect_segment
def measure(*, live=False, previous=None):
    require(live != (previous is not None), "Select one live pilot or one offline replay")
    cases = exercises()
    limit = len(cases) + 2
    params = {
        "synthetic": True,
        "selection": False,
        "n": len(cases),
        "max_calls": limit,
        "judge": CONFIG,
        **registration(PROVIDER),
        **settings(PROVIDER, 2, limit, live=live),
    }
    inputs = [
        Path(__file__),
        ROOT / "protocols/P5.sha256",
        PACKAGE / "judge.yaml",
        PACKAGE / "gemma.json",
        *sorted(PACKAGE.glob("*.py")),
    ]
    if previous:
        previous = (ROOT / previous).resolve(strict=True)
        require(previous.parent == ROOT / "runs" and "-label-pilot-" in previous.name, "Unknown pilot")
        meta = read(previous / "manifest.json")
        require(
            meta["run_id"] == previous.name and meta["abort"] is None and meta["parameters"] == params,
            "Invalid pilot manifest",
        )
        for name in ("cases.jsonl", "raw.jsonl", "decisions.jsonl", "summary.json"):
            verify(previous / name, meta["outputs_sha256"][name])
        inputs.extend((previous / "manifest.json", previous / "raw.jsonl"))
    with record.run("label-pilot" if live else "label-replay", inputs, params, seed=SEED) as folder:
        write_rows(folder / "cases.jsonl", cases)
        if previous:
            require(sha(folder / "cases.jsonl") == sha(previous / "cases.jsonl"), "Changed cases")
        items, provenance = Pool(folder, params, len(cases), previous, not live).run(
            lambda i, client: evaluate(cases[i], client)
        )
        write_rows(folder / "decisions.jsonl", items)
        write(folder / "summary.json", {**provenance, "synthetic": True, **summarize(items)})
        if previous:
            for name in ("raw.jsonl", "decisions.jsonl", "summary.json"):
                require(sha(folder / name) == sha(previous / name), "Changed pilot results")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--live", action="store_true", help="authorize 64 synthetic tasks, at most 66 submissions"
    )
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
    measure(live=args.live, previous=args.replay)
