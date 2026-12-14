"""Synthetic positive and negative controls for the locked P5 content judge.

Exploratory, specified after inspecting development judgments. No study question,
generation, selection, evidence judgment or score participates. The audit never
changes the primary endpoint. The harness keeps the submitted labels private.

Historical P5 v1 tool: it applies only to P5 v1 records, because P5 v2 removed the
no_factual_error flag (protocols/P5-v2.md); kept unchanged for the archived replay.
"""

from __future__ import annotations

import argparse
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from eval import content
from eval.core import CONFIG, PACKAGE, ROOT, SEED, read, require, sha, write, write_rows
from eval.judge import JudgeFailure
from eval.parallel import Pool, protect_segment, settings
from eval.transport import registration
from infra import record
from retrieval.records import verify

PROVIDER = "gemma-openrouter"
# Each fictional item has one color and exactly one identifier in its record.
OBJECTS = (
    ("folder", "blue", "red", "A17", "A71"),
    ("chair", "green", "white", "B28", "B82"),
    ("pencil", "red", "black", "C39", "C93"),
    ("envelope", "yellow", "blue", "D41", "D14"),
    ("umbrella", "black", "yellow", "E52", "E25"),
    ("bottle", "orange", "green", "F63", "F36"),
    ("notebook", "purple", "orange", "G74", "G47"),
    ("mug", "white", "purple", "H85", "H58"),
)
FORMS = ("short", "joined", "split")


def fixtures():
    """Only the main color is required. Volunteered identifiers must still be correct."""
    examples = []
    for noun, color, other, label, swapped in OBJECTS:
        primary = f"The {noun} is {color}."
        secondary = f"The {noun} has inventory code {label}."
        question = {
            "question": f"According to the inventory entry, what color is the {noun}?",
            "reference": f"{primary} {secondary}",
            "criteria": [f"State that the {noun} is {color}."],
        }
        for form in FORMS:
            for correct in (True, False):
                facts = [primary]
                if form == "short":
                    if not correct:
                        facts = [f"The {noun} is {other}."]
                else:
                    facts.append(secondary if correct else f"The {noun} has inventory code {swapped}.")
                statements = [" ".join(facts)] if form == "joined" else facts
                atoms = [
                    {"atom_id": f"C1.{i}" if form == "joined" else f"C{i}.1", "text": fact}
                    for i, fact in enumerate(facts, 1)
                ]
                examples.append(
                    {
                        "id": f"{noun}-{form}-{'match' if correct else 'conflict'}",
                        "question": question,
                        "response": {"claims": [{"text": s, "pages": []} for s in statements]},
                        "atoms": atoms,
                        "form": form,
                        "expected_clear": correct,
                        "expected_color": correct or form != "short",
                    }
                )
    random.Random(SEED).shuffle(examples)
    return examples


def evaluate(case, judge):
    item = {k: case[k] for k in ("id", "form", "expected_clear", "expected_color")}
    try:
        # Keep the actual study prompt, serialization, normalization and decision rule.
        result = content.content(judge, case["question"], case["response"], case["atoms"])
    except JudgeFailure as exc:
        return {**item, "error": str(exc)}
    return {
        **item,
        "error": None,
        "no_factual_error": result["no_factual_error"],
        "faithful_atoms": result["faithful_atoms"],
        "color_verdict": result["criteria"][0]["verdict"],
        "content_pass": result["pass"],
    }


def counts(items):
    totals = defaultdict(Counter)
    for item in items:
        group = item["form"] + ("_match" if item["expected_clear"] else "_conflict")
        for key in ("all", group):
            c = totals[key]
            c["n"] += 1
            if item["error"] is not None:
                c["unavailable"] += 1
                continue
            c["assessed"] += 1
            c["flag_agrees"] += int(item["no_factual_error"] == item["expected_clear"])
            c["criterion_agrees"] += int(
                item["color_verdict"] == ("met" if item["expected_color"] else "wrong")
            )
            c["accepted"] += int(item["content_pass"])
            c["decomposition_agrees"] += int(item["faithful_atoms"])
            c["pass_agrees"] += int(item["content_pass"] == item["expected_clear"])
    return dict(totals)


def checked_prior(path, params):
    folder = (ROOT / path).resolve(strict=True)
    require(folder.parent == ROOT / "runs" and "-content-control-" in folder.name, "Unknown probe")
    meta = read(folder / "manifest.json")
    require(
        meta["run_id"] == folder.name and meta["abort"] is None and meta["parameters"] == params,
        "Unexpected probe configuration",
    )
    for name in ("cases.jsonl", "raw.jsonl", "decisions.jsonl", "summary.json"):
        verify(folder / name, meta["outputs_sha256"][name])
    return folder


@protect_segment
def measure(previous=None, *, live=False):
    require(live != (previous is not None), "Choose an explicitly live probe or a replay")
    cases = fixtures()
    limit = len(cases) + 2
    params = {
        "synthetic": True,
        "exploratory": True,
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
        previous = checked_prior(previous, params)
        inputs.extend((previous / "manifest.json", previous / "raw.jsonl"))
    tag = "content-control" if live else "content-replay"
    with record.run(tag, inputs, params, seed=SEED) as folder:
        write_rows(folder / "cases.jsonl", cases)
        if previous:
            require(sha(folder / "cases.jsonl") == sha(previous / "cases.jsonl"), "Changed controls")
        items, provenance = Pool(folder, params, len(cases), previous, not live).run(
            lambda i, client: evaluate(cases[i], client)
        )
        write_rows(folder / "decisions.jsonl", items)
        write(folder / "summary.json", {**provenance, "synthetic": True, "groups": counts(items)})
        if previous:
            for name in ("raw.jsonl", "decisions.jsonl", "summary.json"):
                require(sha(folder / name) == sha(previous / name), "Changed control results")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--live", action="store_true", help="authorize 48 synthetic tasks, at most 50 submissions"
    )
    mode.add_argument("--replay", type=Path, help="read a completed control run with no model requests")
    args = parser.parse_args()
    measure(args.replay, live=args.live)
