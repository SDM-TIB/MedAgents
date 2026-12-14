"""Score or compare registered arms, preserving the existing P5 audit trail.

An evaluation is launched on the main thread for the P5 signal handlers.
Use separate invocations for independent arms. Each successful measurement is
replayed from its journal without inference before it can feed a comparison.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from agent import screen_dev
from agent.harness import config
from eval import core
from eval.__main__ import parser as evaluator
from eval.core import ROOT, read, require, sha, write
from infra.study_design import PHASES, check_generation, location, responses, verified


def seal_screen():
    plan = verified("screen")
    for key in plan["arms"]:
        check_generation(plan, key)
    screen_dev.cmd_seal(
        SimpleNamespace(
            response=[f"{key}={responses(arm)}" for key, arm in plan["arms"].items()],
            output=location("screen") / "screen.json",
        )
    )


def receipt(phase, kind, key):
    return location(phase) / f"{kind}-{key}.json"


def score_folder(plan, key):
    arm = plan["arms"][key]
    if "reuse_sha256" in arm:
        selected = config.load_yaml(screen_dev.SELECTED)
        candidate = selected["candidates"][arm["model"]]
        folder = ROOT / candidate["score_run"]
        require(sha(folder / "summary.json") == candidate["summary_sha256"], "Screen score changed")
    else:
        info = read(receipt(plan["phase"], "score", key))
        folder = ROOT / "runs" / info["run_id"]
        require(sha(folder / "manifest.json") == info["manifest_sha256"], "Score manifest changed")
    params = core.checked_run(folder, "score")["parameters"]
    require(
        (ROOT / params["responses"]).resolve() == responses(arm) and params["split"] == plan["split"],
        "Unexpected score input",
    )
    return folder


def select():
    plan = verified("screen")
    screen_dev.cmd_select(
        SimpleNamespace(
            screen=location("screen") / "screen.json",
            score=[f"{key}={score_folder(plan, key)}" for key in plan["arms"]],
            output=screen_dev.SELECTED,
        )
    )


def evaluation_args(plan, kind, key, workers):
    phase = plan["phase"]
    args = [kind]
    if kind == "score":
        arm = plan["arms"][key]
        require("reuse_sha256" not in arm, "Use the existing development evaluation")
        digest = check_generation(plan, key)
        if phase == "screen":
            screen = read(location(phase) / "screen.json")
            reservation = ROOT / "build/eval-seals/dev-screen" / (plan["locks"]["benchmark"] + ".json")
            require(
                screen == read(reservation)
                and screen["commit"] == plan["commit"]
                and screen["locks"] == plan["locks"]
                and screen["runs"][key]["responses_sha256"] == digest,
                "Unverified development screen",
            )
            require(core.now() > screen["created"], "Begin scoring after the seal second")
        args += [
            "--split",
            plan["split"],
            "--questions",
            plan["questions"],
            "--responses",
            str(responses(arm)),
            "--pages",
            "corpus/pages.tsv",
        ]
        if phase != "test":
            args += ["--fallback-provider", plan["judge_fallback"]]
        calls = plan["max_calls"]
    else:
        pair = plan["comparisons"][key]
        for role in ("baseline", "candidate"):
            args += ["--" + role, str(score_folder(plan, pair[role]))]
        calls = plan["preference_max_calls"] if pair["skills"] else 0
        if calls:
            args += ["--skills"]
    if calls:
        args += [
            "--live",
            "--workers",
            str(workers),
            "--provider",
            plan["judge_provider"],
            "--max-calls",
            str(calls),
        ]
    if phase == "test":
        path = location(phase) / "evaluation.json"
        test = read(path)
        require(
            test["design_sha256"] == sha(location(phase) / "design.json")
            and test["comparisons"] == plan["comparisons"]
            and set(test["arms"]) == set(plan["arms"]),
            "Changed test plan",
        )
        args += ["--plan", str(path), "--arm", key]
    return args


def _invoke(argv):
    args = evaluator().parse_args(argv)
    return args.func(args)


def _verify_result(plan, kind, key, folder):
    """Allow a separately authorized P5 continuation to rejoin its original arm."""
    manifest = core.checked_run(folder, kind)
    require(manifest["commit"] == plan["commit"] and not manifest["dirty"], "Changed evaluation checkout")
    p = manifest["parameters"]
    require(
        p["split"] == plan["split"]
        and p["judge_provider"] == plan["judge_provider"]
        and p["judge_fallback"] == plan["judge_fallback"],
        "Different evaluation conditions",
    )
    if kind == "score":
        require(
            (ROOT / p["responses"]).resolve() == responses(plan["arms"][key])
            and p["max_calls"] == plan["max_calls"],
            "Score does not match arm",
        )
    else:
        pair = plan["comparisons"][key]
        require(
            all(p[k] == score_folder(plan, pair[k]).name for k in ("baseline", "candidate"))
            and p["skills"] == pair["skills"]
            and p["max_calls"] == (plan["preference_max_calls"] if pair["skills"] else None),
            "Comparison does not match arms",
        )
    if plan["phase"] == "test":
        require(
            p["arm"] == key and ROOT / p["plan"] == location("test") / "evaluation.json",
            "Wrong test reservation",
        )


def close(phase):
    """Check all registered outputs, journals and byte replays before handover."""
    require(phase in ("dev", "test"), "Only close a complete study phase")
    plan = verified(phase)
    area = location(phase)
    receipts = {}
    for kind, entries in (("score", plan["arms"]), ("compare", plan["comparisons"])):
        for key, item in entries.items():
            if kind == "score":
                check_generation(plan, key)
                if "reuse_sha256" in item:
                    score_folder(plan, key)
                    continue
            path = receipt(phase, kind, key)
            info = read(path)
            run = ROOT / "runs" / info["run_id"]
            replay = ROOT / "runs" / info["replay"]
            require(
                run.parent == replay.parent == ROOT / "runs"
                and sha(run / "manifest.json") == info["manifest_sha256"]
                and sha(replay / "manifest.json") == info["replay_sha256"],
                "Run or replay manifest changed",
            )
            _verify_result(plan, kind, key, run)
            audit = core.checked_run(replay, "replay")
            require(
                audit["inputs_sha256"].get(str((run / "manifest.json").relative_to(ROOT)))
                == info["manifest_sha256"]
                and audit["commit"] == plan["commit"]
                and not audit["dirty"]
                and sha(run / "summary.json") == sha(replay / "summary.json"),
                "Unverified replay",
            )
            receipts[path.stem] = sha(path)
    write(
        area / "complete.json",
        {
            "phase": phase,
            "design_sha256": sha(area / "design.json"),
            "receipts": receipts,
            "completed": core.now(),
        },
    )


def measure(phase, kind, key, workers, completed=None):
    plan = verified(phase)
    require(key in plan["arms" if kind == "score" else "comparisons"], "Unknown arm or comparison")
    target = receipt(phase, kind, key)
    require(not target.exists(), "A verified measurement already exists")
    start = target.with_suffix(".started")
    if completed is None:
        argv = evaluation_args(plan, kind, key, workers)
        # No silent repeat, even if an interrupted or failed run has no final receipt.
        write(start, {"created": core.now(), "argv": argv})
        folder = _invoke(argv)
    else:
        require(start.is_file(), "No initial invocation to continue")
        folder = completed.resolve(strict=True)
        require(folder.parent == ROOT / "runs", "Expected a private evaluation run")
    _verify_result(plan, kind, key, folder)
    replay = _invoke(["replay", "--run", str(folder)])
    write(
        target,
        {
            "run_id": folder.name,
            "manifest_sha256": sha(folder / "manifest.json"),
            "replay": replay.name,
            "replay_sha256": sha(replay / "manifest.json"),
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("seal-screen")
    actions.add_parser("select")
    actions.add_parser("close").add_argument("phase", choices=("dev", "test"))
    for mode in ("score", "compare"):
        sub = actions.add_parser(mode)
        sub.add_argument("phase", choices=PHASES)
        sub.add_argument("key")
        sub.add_argument("--workers", type=int, choices=range(1, 33), default=6)
        sub.add_argument(
            "--completed", type=Path, help="verify an existing run after a controlled continuation"
        )
    options = cli.parse_args()
    if options.action == "seal-screen":
        seal_screen()
    elif options.action == "close":
        close(options.phase)
    elif options.action == "select":
        select()
    else:
        measure(options.phase, options.action, options.key, options.workers, options.completed)
