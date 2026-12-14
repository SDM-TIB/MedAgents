"""Run one finite registered search batch with a preflight and independent lease cleanup.

The outer process owns the search. Its child owns generation, including any
private generator lease. A child terminated by the search deadline might have
too little time to release that lease. The parent checks its exact identity
after the child has exited. No other session is inspected for cleanup.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

from eval.core import ROOT, read, require, sha, write
from infra import record, study_run, vast
from infra.retrieval_gpu import client
from infra.retrieval_gpu.live import live
from infra.study_design import PHASES, location, verified

PROBES = ("sample document heading", "Where is the second row in the example table?")
SESSION_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-study-session-[a-f0-9]{10}")
GENERATION_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-generation-(screen|dev|test)-[a-f0-9]{10}")


def run_folder(name, pattern):
    require(isinstance(name, str) and pattern.fullmatch(name), "Unexpected run name")
    path = ROOT / "runs" / name
    require(
        path.is_dir()
        and path.resolve() == path
        and path.stat().st_uid == os.getuid()
        and path.stat().st_mode & 0o077 == 0,
        "Invalid session owner or permissions",
    )
    return path


def file(folder, name):
    path = folder / name
    require(path.is_file() and path.resolve() == path, "Missing or linked session receipt")
    return path


def check_leases(parent):
    """Use the generation recorded by this parent only, after its subprocess exited."""
    if not (parent / "generation.json").is_file():
        return
    receipt = read(file(parent, "generation.json"))
    folder = run_folder(receipt["id"], GENERATION_ID)
    start = file(folder, "start.json")
    require(sha(start) == receipt["start_sha256"], "Generation receipt changed")
    outer = read(file(parent, "start.json"))
    inner = read(start)
    args = outer["parameters"]
    require(
        inner["run_id"] == folder.name
        and outer["run_id"] == parent.name
        and inner["commit"] == outer["commit"]
        and all(inner["parameters"][k] == args[k] for k in ("phase", "arms", "jobs_per_arm")),
        "Unrelated generation",
    )
    lease = folder / "lfm"
    if not (lease / "intent.json").is_file():
        return
    intent = read(file(lease, "intent.json"))
    label = intent["label"]
    require(args["uses_lfm"] and re.fullmatch(r"cc-lfm3-[0-9a-f]{12}", label), "Unexpected generator lease")
    number = None
    if (lease / "rented.json").is_file():
        rented = read(file(lease, "rented.json"))
        number = rented["instance_id"]
        require(type(number) is int and number > 0 and rented["label"] == label, "Generator lease mismatch")
    if (lease / "released.json").is_file():
        proof = read(file(lease, "released.json"))
        require(
            proof["verified"] is True and (number is None or proof["instance_id"] == number),
            "Invalid release receipt",
        )
        write(parent / "generator-release.json", proof)
        return
    # In a startup interruption a rental receipt may still be missing. Match
    # the exact random label AND the recorded host before acting in that case.
    if number is None:
        for attempt in range(4):
            active = [r for r in vast.instances() if r.get("label") == label]
            if active:
                require(
                    len(active) == 1 and active[0]["machine_id"] == intent["machine"],
                    "Unconfirmed generator host",
                )
                number = active[0]["id"]
                require(type(number) is int and number > 0, "Invalid generator lease ID")
                break
            if attempt < 3:
                time.sleep(4)
        if number is None:
            write(
                parent / "generator-release.json", {"verified": True, "instance_id": None, "found": False}
            )
            return
    # Avoid mutating an existing generation manifest. Recovery receipts are
    # part of the outer session, which is still open.
    write(parent / "recovery.json", {"label": label, "instance_id": number})
    vast.release(parent, label, number)


def worker(name):
    """Check usability before generation reserves any question."""
    parent = run_folder(name, SESSION_ID)
    meta = read(file(parent, "start.json"))
    params = meta["parameters"]
    phase = params["phase"]
    plan = verified(phase)
    require(
        meta["run_id"] == parent.name
        and meta["commit"] == plan["commit"]
        and not (parent / "manifest.json").exists(),
        "Session has ended or changed",
    )
    write(parent / "worker.json", {"started": record.now()})
    durations = []
    for query in PROBES:
        before = time.monotonic()
        client.search(query, language="en", k=10)
        durations.append(time.monotonic() - before)
    jobs = params["jobs_per_arm"]
    keys = params["arms"]
    budget = params["probe_budget_seconds"]
    # This is an upper estimate for a burst of one request from each slot at
    # the measured probe speed, never an assumption about scientific outcomes.
    burst = max(durations) * jobs * len(keys)
    write(parent / "preflight.json", {"probe_seconds": durations, "estimated_serial_burst_seconds": burst})
    print(f"Search probes {durations}, estimated serial burst {burst:.2f} seconds", flush=True)
    require(budget is None or burst <= budget, "Probe budget exceeded before arm reservation")

    def bind(folder):
        write(parent / "generation.json", {"id": folder.name, "start_sha256": sha(folder / "start.json")})

    study_run.generate(phase, keys, jobs, params["lfm_seconds"], on_start=bind)


def start(phase, arms, jobs, seconds, lfm_seconds, probe_budget, skip):
    plan = verified(phase)
    study_run.validate_batch(plan, arms, jobs)
    require(
        all(plan["arms"][arm]["stage"] in study_run.SEARCH for arm in arms),
        "Use the generation controller directly for arms without search",
    )
    require(study_run.PYTHON.is_file(), "Missing native harness environment")
    require(60 <= seconds <= 21600 and 60 <= lfm_seconds <= 21600, "Invalid lease deadline")
    require(probe_budget is None or 0 < probe_budget < 115, "Invalid probe budget")
    params = {
        "phase": phase,
        "arms": arms,
        "jobs_per_arm": jobs,
        "seconds": seconds,
        "lfm_seconds": lfm_seconds,
        "probe_budget_seconds": probe_budget,
        "probes": list(PROBES),
        "uses_lfm": any(plan["arms"][arm]["model"] == "lfm3" for arm in arms),
        "excluded_hosts": list(skip),
    }
    inputs = [Path(__file__), location(phase) / "design.json", ROOT / "retrieval/FROZEN.yaml"]
    with record.run("study-session", inputs, params) as parent:
        try:
            live(
                [sys.executable, "-m", "infra.study_session", "worker", parent.name],
                seconds=seconds,
                skip=skip,
            )
        finally:
            check_leases(parent)
    return parent


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    modes.add_parser("worker", help="internal child process").add_argument("name")
    sub = modes.add_parser("run", help="start a finite live batch")
    sub.add_argument("phase", choices=PHASES)
    sub.add_argument("arms", nargs="+")
    sub.add_argument("--jobs", type=int, required=True)
    sub.add_argument("--seconds", type=int, default=21600)
    sub.add_argument("--lfm-seconds", type=int, default=20000)
    sub.add_argument("--probe-budget", type=float, help="optional serial burst allowance in seconds")
    sub.add_argument("--skip", type=int, nargs="*", default=[])
    args = vars(cli.parse_args())
    if args.pop("action") == "worker":
        worker(**args)
    else:
        start(**args)


if __name__ == "__main__":
    main()
