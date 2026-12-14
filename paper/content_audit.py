"""Trace content flags to raw judge outputs and count their effect without rescoring.

A false flag with met criteria is not by itself a contradiction. A response
may have an erroneous addition. These are descriptive counts, never corrected
scores, and give no evidence that a specific clinical answer was correct.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from eval.core import ROOT, loads, read, require, rows, sha
from infra import p5_level_check, record
from infra.study_design import PHASES, location
from paper import register
from retrieval.records import verify

FIELDS = (
    "questions",
    "answerable",
    "gaps",
    "gap_strict",
    "answerable_strict",
    "content_tasks",
    "assessed",
    "all_criteria_met",
    "flag_clear",
    "all_met_flag_false",
    "wrong_criterion_flag_true",
    "flag_only_barrier",
)


def verify_result(raw, result):
    """Match the model candidate before the evaluator normalizes the K identifiers."""
    data = loads(raw["candidate"])
    criteria = {item["id"]: {k: v for k, v in item.items() if k != "id"} for item in result["criteria"]}
    require(
        criteria and len(criteria) == len(result["criteria"]) and data["criteria"] == criteria,
        "Criterion fields differ from the raw reply",
    )
    require(
        all(type(data[k]) is bool and data[k] is result[k] for k in ("no_factual_error", "faithful_atoms"))
        and data["reason"] == result["reason"],
        "Content field differs from the raw reply",
    )


def inspect(scores, raw):
    counts = Counter({field: 0 for field in FIELDS})
    pos = 0
    for i, row in enumerate(scores):
        assignments = row["judge_assignments"]
        tasks = raw[pos : pos + len(assignments)]
        require(
            row["judge_tasks"] == list(range(pos, pos + len(assignments)))
            and len(tasks) == len(assignments),
            "Missing or displaced task",
        )
        for j, (task, assignment) in enumerate(zip(tasks, assignments)):
            require(
                task["question_index"] == i
                and task["task"] == pos + j
                and task["local_task"] == j
                and all(task.get(k) == v for k, v in assignment.items()),
                "Wrong raw assignment",
            )
        pos += len(assignments)
        counts["questions"] += 1
        counts["answerable" if row["answerable"] else "gaps"] += 1
        counts["answerable_strict" if row["answerable"] else "gap_strict"] += row["strict"]
        calls = [t for t in tasks if t["kind"] == "content"]
        due = row["status"] == "answered" and row["answerable"]
        require(len(calls) == int(due), "Unexpected number of content tasks")
        counts["content_tasks"] += len(calls)
        result = row["content_result"]
        if result is None:
            require(not due or "content" in row["judge_errors"], "Unexplained missing content judgment")
            continue
        require(due and calls[0]["error"] is None, "Content result without a successful call")
        verify_result(calls[0], result)
        verdicts = {x["verdict"] for x in result["criteria"]}
        met = verdicts == {"met"}
        flag = result["no_factual_error"]
        counts["assessed"] += 1
        counts["all_criteria_met"] += met
        counts["flag_clear"] += flag
        counts["all_met_flag_false"] += met and not flag
        counts["wrong_criterion_flag_true"] += "wrong" in verdicts and flag
        # Diagnostic only. Do not award credit for these rows.
        barrier = (
            met
            and not flag
            and result["faithful_atoms"]
            and row["decision"]
            and row["evidence_pass"] is True
        )
        require(not (barrier and row["strict"]), "Strict success with a required condition missing")
        counts["flag_only_barrier"] += barrier
    require(pos == len(raw), "Extra raw tasks")
    return dict(counts)


def control(phase):
    panel = register.panel(phase)
    directory = location(phase)
    inputs = [
        Path(__file__),
        Path(register.__file__),
        Path(p5_level_check.__file__),
        directory / "design.json",
        directory / ("screen.json" if phase == "screen" else "complete.json"),
    ]
    files = {}
    for arm in panel["arms"]:
        folder = ROOT / "runs" / arm["run"]
        manifest = read(folder / "manifest.json")
        require(
            manifest["kind"] == "score"
            and not manifest["abort"]
            and manifest["parameters"]["split"] == panel["split"],
            "Wrong score run",
        )
        inputs.append(folder / "manifest.json")
        for key in ("scores.jsonl", "scores.tsv", "raw.jsonl", "summary.json"):
            verify(folder / key, manifest["outputs_sha256"][key])
            inputs.append(folder / key)
        files[arm["id"]] = folder
    params = {"phase": phase, "selection": False, "exploratory": True, "endpoints_changed": False}
    with record.run("content-audit", inputs, params) as out:
        reports = {}
        for arm, folder in files.items():
            report = p5_level_check.check(folder)
            require(report["agreement"], "Independent level check disagrees")
            counts = inspect(rows(folder / "scores.jsonl"), rows(folder / "raw.jsonl"))
            summary = read(folder / "summary.json")
            require(
                counts["questions"] == summary["n"] == report["questions"]
                and counts["answerable_strict"] + counts["gap_strict"] == summary["strict_count"],
                "Inconsistent denominator or strict total",
            )
            reports[arm] = {
                "run": folder.name,
                "manifest_sha256": sha(folder / "manifest.json"),
                "content": counts,
                "levels": report["levels"],
                "diagnostics": report["counts"],
            }
        record.write(out / "audit.json", {"phase": phase, "arms": reports})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    control(parser.parse_args().phase)
