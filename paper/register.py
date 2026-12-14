"""Construct paper specifications from the sealed study receipts, without inference.

The primary report contains the search, three development candidates and the
registered test matrix. The development matrix is a separate supplement because
one development score was already printed in the model screen.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from agent import screen_dev
from agent.harness import config
from eval import core
from eval.core import read, require, sha
from infra import study_design as design

from . import diagnostics, spec
from .figures import MODELS

STAGES = {
    "s0": "S0 closed book",
    "s1": "S1 text",
    "s2": "S2 text and image",
    "s3": "S3 agent",
    "no_image": "S3 agent without images",
    "without": "Rewrite without skill",
    "with": "Rewrite with skill",
}
CONTRASTS = {
    "step1": "S1 minus S0",
    "step2": "S2 minus S1",
    "step3": "S3 minus S2",
    "images": "S3 with minus without images",
    "skills": "Rewrite with minus without skill",
}


def run_for(record, kind):
    """Match both completed manifests and ensure the replay agrees with the run."""
    folders = []
    for field, digest in (("run_id", "manifest_sha256"), ("replay", "replay_sha256")):
        name = record[field]
        require(spec.NAME.fullmatch(name) and name.startswith("eval-"), "Unexpected evaluation name")
        folder = core.ROOT / "runs" / name
        path = folder / "manifest.json"
        require(folder.resolve() == folder and sha(path) == record[digest], "Changed run or replay")
        info = read(path)
        require(info["kind"] == (kind if field == "run_id" else "replay"), "Unexpected evaluation type")
        require(sha(folder / "summary.json") == info["outputs_sha256"]["summary.json"], "Changed summary")
        folders.append(folder)
    require(sha(folders[0] / "summary.json") == sha(folders[1] / "summary.json"), "Replay disagrees")
    return record["run_id"]


def panel(phase):
    """Follow a named phase. Discovery by modification time could select an old attempt."""
    area = design.location(phase)
    plan = read(area / "design.json")
    selected = config.load_yaml(screen_dev.SELECTED)
    model = selected["selected"]
    expected, pairs = design.matrix(phase, model)
    split = "test" if phase == "test" else "dev"
    require(
        plan["phase"] == phase
        and plan["split"] == split
        and plan["locks"]["benchmark"] == area.parent.name
        and set(plan["arms"]) == set(expected)
        and pairs == plan["comparisons"]
        and all(all(plan["arms"][key][k] == v for k, v in arm.items()) for key, arm in expected.items()),
        "Study design disagrees with the registered matrix",
    )
    if phase == "screen":
        require(
            sha(area / "screen.json") == selected["screen_sha256"]
            and selected["ranking"][0] == model
            and set(selected["candidates"]) == set(expected),
            "Unverified selection",
        )
        closure = None
    else:
        closure = read(area / "complete.json")
        require(
            closure["phase"] == phase
            and closure["design_sha256"] == sha(area / "design.json")
            and plan["locks"]["selected"] == sha(screen_dev.SELECTED),
            "No matching phase closure",
        )

    used = {}

    def recorded(kind, key):
        path = area / f"{kind}-{key}.json"
        used[path.stem] = sha(path)
        name = run_for(read(path), kind)
        if phase == "screen":
            candidate = selected["candidates"][key]
            require(
                candidate["score_run"] == f"runs/{name}"
                and candidate["summary_sha256"] == sha(core.ROOT / "runs" / name / "summary.json"),
                "Screen receipt does not match model selection",
            )
        return name

    def generator(role):
        return "Astra High" if role == "astra" else MODELS[model]

    arms = []
    for key in expected:
        if phase == "screen":
            label = MODELS[key]
        else:
            role, stage = key.split("_", 1)
            label = f"{generator(role)} / {STAGES[stage]}"
        if phase == "dev" and key == "open_s3":
            require("reuse_sha256" in plan["arms"][key], "Development must reuse the chosen score")
            run = recorded_screen(model)
        else:
            run = recorded("score", key)
        arms.append({"id": key, "label": label, "run": run})

    comparisons = []
    for key in pairs:
        if key == "frontier_s3":
            label = "Astra High minus selected S3"
        else:
            role, contrast = key.split("_", 1)
            label = f"{generator(role)} / {CONTRASTS[contrast]}"
        comparisons.append({"id": key, "label": label, "run": recorded("compare", key)})
    require(closure is None or used == closure["receipts"], "Unmatched evaluation receipts")

    result = {
        "id": "dev_screen" if phase == "screen" else phase,
        "split": split,
        "title": {
            "screen": "Development model screen",
            "dev": "Full development matrix",
            "test": "Locked test",
        }[phase],
        "arms": arms,
        "comparisons": comparisons,
    }
    if phase == "test":
        test_plan = area / "evaluation.json"
        require(read(test_plan)["design_sha256"] == sha(area / "design.json"), "Test seal mismatch")
        result["plan"] = test_plan.relative_to(core.ROOT).as_posix()
    return result


def recorded_screen(model):
    return next(arm["run"] for arm in panel("screen")["arms"] if arm["id"] == model)


def specification(report, figure_text_run=None):
    if report == "dev":
        require(figure_text_run is None, "Include the search supplement in the primary report only")
        return {"schema": spec.SCHEMA, "panels": [panel("dev")]}
    phases = {"retrieval": (), "screen": ("screen",), "test": ("screen", "test")}[report]
    return {
        "schema": spec.SCHEMA,
        "retrieval": {"figure_text_run": figure_text_run} if figure_text_run else {},
        "panels": [panel(phase) for phase in phases],
    }


def create(report, out, *, figure_text_run=None, audit_runs=None, concept_run=None):
    data = specification(report, figure_text_run)
    if concept_run is not None:
        require("retrieval" in data, "Concept results require the frozen search")
        entry = read(Path(__file__).with_name("edition.json"))["concept_dev"]
        require(entry["run"] == concept_run, "Different concept diagnostic edition")
        data["retrieval"]["concept_dev"] = entry
    if audit_runs is not None:
        require(report == "test", "Attach the complete diagnostic bundle to the test edition")
        data["diagnostics"] = diagnostics.pin(read(audit_runs))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "spec.json"
        core.write(path, data)
        spec.load(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    core.write(out, data)
    return sha(out)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", choices=("retrieval", "screen", "dev", "test"))
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--figure-text-run", help="Run name only, without the runs/ prefix")
    cli.add_argument("--concept-run", help="Development supplement pinned by the edition")
    cli.add_argument("--audit-runs", type=Path, help="Map of named offline checks to private run names")
    print(create(**vars(cli.parse_args())))
