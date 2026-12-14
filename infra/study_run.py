"""Generate predeclared arms with their native runtimes, on one shared search.

For a search arm run this module inside the finite retrieval controller.
The LFM lease is entered only on the main thread and is released as soon as its
own work ends. The other models never receive the LFM endpoint or its settings.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

from agent.harness import config
from eval.core import ROOT, require
from infra import generation, record
from infra.lfm import serve
from infra.retrieval_gpu.client import COMMAND, CONNECTION
from infra.study_design import PHASES, STAGES, check_generation, location, responses, verified

PYTHON = ROOT / "build/harness-env/venv/bin/python"
SEARCH = ("s1", "s2", "s3")
HOSTED = ("qwen4", "inkling2")


def command(plan, key, jobs, client):
    arm = plan["arms"][key]
    stage = arm["stage"]
    cmd = [
        str(PYTHON),
        "-m",
        "agent.stages." + STAGES[stage],
        "--study-phase",
        plan["phase"],
        "--arm",
        key,
        "--model",
        arm["model"],
        "--run-id",
        arm["run_id"],
        "--benchmark",
        plan["questions"],
        "--images",
        "on" if arm["images"] else "off",
        "--seed",
        str(plan["seed"]),
        "--jobs",
        str(jobs),
    ]
    if plan["split"] == "test":
        cmd.append("--final-test")
    if stage in SEARCH:
        require(client, "Missing live P2 service")
        cmd += ["--retrieval-cmd", client]
    if stage in ("s3", "render"):
        cmd += ["--skills", arm["skills"]]
    if arm["source"]:
        src = responses(plan["arms"][arm["source"]])
        cmd += ["--source", str(src.relative_to(ROOT)), "--language", "en"]
    return cmd


def validate_batch(plan, keys, jobs):
    require(keys and len(keys) == len(set(keys)) and set(keys) <= plan["arms"].keys(), "Invalid batch")
    require(1 <= jobs <= 32 and jobs * len(keys) <= 48, "Invalid process count")
    for key in keys:
        arm = plan["arms"][key]
        require("reuse_sha256" not in arm, "Development S3 is already available")
        require(
            not responses(arm).parent.exists()
            and not (location(plan["phase"]) / f"generate-{key}.json").exists(),
            "Already attempted",
        )
        if arm["source"]:
            check_generation(plan, arm["source"])


def generate(phase, keys, jobs, seconds, *, on_start=None):
    plan = verified(phase)
    validate_batch(plan, keys, jobs)
    require(PYTHON.is_file(), "Set up the native harness environment first")
    client = os.environ.get(COMMAND)
    commands = {key: command(plan, key, jobs, client) for key in keys}
    lfm = [key for key in keys if plan["arms"][key]["model"] == "lfm3"]
    hosted = [key for key in keys if plan["arms"][key]["model"] in HOSTED]
    models = generation.registry() if hosted else {}
    params = {
        "arms": list(keys),
        "phase": phase,
        "jobs_per_arm": jobs,
        "provider_policy": generation.POLICY if hosted else None,
    }
    inputs = [
        location(phase) / "design.json",
        ROOT / "infra/study_run.py",
        ROOT / "infra/generation.py",
        ROOT / "retrieval/FROZEN.yaml",
        ROOT / "benchmark/LOCK.sha256",
    ]
    with record.run("generation-" + phase, inputs, params, models) as folder:
        if on_start is not None:
            on_start(folder)

        def launch(key, environment):
            env = dict(environment)
            if plan["arms"][key]["stage"] in SEARCH:
                env.update({k: os.environ[k] for k in (COMMAND, CONNECTION)})
            with (folder / f"{key}.log").open("xb") as log:
                subprocess.run(
                    commands[key], cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT
                )
            digest = check_generation(plan, key)
            record.write(
                folder / f"{key}.json", {"run_id": plan["arms"][key]["run_id"], "responses_sha256": digest}
            )
            print("Verified", key, flush=True)

        clean = config.base_env()
        clean.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        relay = generation.pinned(folder, clean) if hosted else nullcontext(clean)
        with relay as routed, ThreadPoolExecutor(max_workers=len(keys)) as pool:
            other = [
                pool.submit(launch, key, routed if key in hosted else clean)
                for key in keys
                if key not in lfm
            ]
            if lfm:
                with serve(folder, seconds=seconds, seed=plan["seed"]) as endpoint:
                    endpoint.probe()
                    local = [pool.submit(launch, key, {**clean, **endpoint.env}) for key in lfm]
                    for future in local:
                        future.result()
            for future in other:
                future.result()
        require(verified(phase) == plan, "Registration changed during generation")
    return folder


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--jobs", type=int, default=4, help="parallel questions per arm")
    parser.add_argument("--lfm-seconds", type=int, default=10800)
    args = parser.parse_args()
    generate(args.phase, args.arms, args.jobs, args.lfm_seconds)
