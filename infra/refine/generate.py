"""Run a development variant in both native harnesses. No answer key is read here."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent.harness import config, loop, tracer
from agent.harness.adapters import get_adapter
from eval.core import ROOT, SEED, canonical, read, require, rows, sha, write
from infra import launch_audit, record
from infra.refine import guide
from infra.refine.cohort import PLAN
from infra.refine.qwen import session, worker
from infra.refine.trace_audit import FROZEN, checked, searches
from infra.retrieval_gpu import client

INITIAL = ROOT / "runs/20261214T071531Z-refine-initial-23b6c39b05"
INITIAL_HASH = "824df8f2e847b53d109e17a344e5b6a082baef9765a61346df9d7ae1e7120beb"
MODEL = {"open": "qwen4", "astra": "astra"}


def inputs():
    manifest = INITIAL / "manifest.json"
    require(sha(manifest) == INITIAL_HASH, "Wrong initial search cache")
    meta = read(manifest)
    require(not meta["abort"] and meta["parameters"]["scope"] == "work", "Wrong scope")
    public = checked(INITIAL, meta, "questions.jsonl")
    cache = checked(INITIAL, meta, "cache.jsonl")
    for path in (FROZEN, config.DEFAULT_CORPUS):
        require(sha(path) == meta["inputs_sha256"][str(path.relative_to(ROOT))], "Search inputs changed")
    questions = rows(public)
    rankings = {r["query"]: r["ranking"] for r in rows(cache)}
    require(
        len(rankings) == len(questions) == 66
        and all(q == loop.public_question(q) and q["question"] in rankings for q in questions),
        "Invalid public input",
    )
    return [manifest, public, cache], questions, rankings


def software():
    return [
        PLAN,
        Path(__file__),
        Path(guide.__file__),
        Path(session.__file__),
        Path(worker.__file__),
        Path(launch_audit.__file__),
        FROZEN,
        config.DEFAULT_CORPUS,
        config.BUDGET_FILE,
        *[config.MODELS_DIR / (m + ".yaml") for m in MODEL.values()],
        *sorted(f for f in (ROOT / "agent").rglob("*.py") if "tests" not in f.parts),
    ]


def spec_for(folder, arm, stage, model):
    name = f"{folder.name}-{arm}"
    return loop.RunSpec(
        run_id=name,
        run_dir=folder / name,
        stage=stage,
        model=model,
        budget=config.load_budget(),
        seed=SEED,
        corpus_path=config.DEFAULT_CORPUS,
        retrieval_cmd=os.environ[client.COMMAND] if stage == "s3" else "false",
    )


def verify(spec, row, question, ranking, counts):
    events = rows(spec.run_dir / row["trace"])
    first = searches(events)[0]
    require(
        first["query"] == question["question"] and first["page_ids"] == [p for p, _ in ranking],
        "Unexpected first ranking",
    )
    limit = spec.budget["search"]["calls"] if spec.stage == "s3" else 1
    require(
        row["search_limit"] == limit
        and row["searches_used"] >= 1
        and (limit is None or row["searches_used"] <= limit),
        "Search allowance mismatch",
    )
    meta = {
        "run_id": spec.run_id,
        "model": spec.model,
        "budget": spec.budget,
        "stage": spec.stage,
        "skills_mode": spec.skills_mode,
        "images": spec.images,
        "seed": spec.seed,
    }
    launch_audit.inspect(events, row, meta, counts)


def arm_run(folder, arm, stage, model, jobs, questions, rankings):
    spec = spec_for(folder, arm, stage, model)
    spec.run_dir.mkdir(mode=0o700)

    def one(q):
        return guide.GuidedRun(spec, q, rankings[q["question"]]).execute()

    counts = Counter()
    before = time.monotonic()
    with (folder / f"{arm}-responses.jsonl").open("x") as stream, ThreadPoolExecutor(jobs) as pool:
        for index, (q, result) in enumerate(zip(questions, pool.map(one, questions), strict=True), 1):
            row = tracer.scrub(result)
            print(canonical(row), file=stream, flush=True)
            verify(spec, row, q, rankings[q["question"]], counts)
            counts[row["error_type"] or row["status"]] += 1
            if (
                index <= 3
                and row["error_type"] in ("provider_error", "harness_error")
                and counts[row["error_type"]] == 3
            ):
                pool.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError("Three consecutive initial transport failures")
            if index % 10 == 0 or index == len(questions):
                print(arm, index, dict(counts), flush=True)
    write(
        folder / f"{arm}.json",
        {
            "counts": counts,
            "seconds": time.monotonic() - before,
            "versions": get_adapter(model["harness"]).versions(),
            "run_id": spec.run_id,
        },
    )


def preflight(jobs):
    times = []
    for query in ("sample document heading", "Where is the second row in the example table?"):
        start = time.monotonic()
        client.search(query, language="en", k=10)
        times.append(time.monotonic() - start)
    print("Probe seconds", times, flush=True)
    require(max(times) * jobs <= 60, "Search too slow for the selected concurrency")
    return times


def generate(stage, jobs, roles=("astra",)):
    require(
        Path(sys.prefix).resolve() == (config.ENV_DIR / "venv").resolve(),
        "Use the native harness environment",
    )
    require(1 <= jobs <= 6 and stage in ("s2", "s3"), "Invalid stage or concurrency")
    files, questions, rankings = inputs()
    models = {f"{role}_{stage}": config.load_model(name) for role, name in MODEL.items() if role in roles}
    if "open" in roles:
        files += session.attach(models[f"open_{stage}"])
    params = {
        "arms": list(models),
        "scope": "work",
        "stage": stage,
        "jobs": jobs,
        "hardware": loop.hardware(),
        "budget": config.load_budget(),
        "provider": {
            a: m["endpoint"]["provider"] if a.startswith("open_") else "local_cli"
            for a, m in models.items()
        },
        "first_query": "exact live P2 cache",
        "method_sha256": sha(guide.__file__),
    }
    if stage == "s3":
        params["probes"] = preflight(jobs * len(models))
    with record.run("refine-agent", files + software(), params, models, seed=SEED) as folder:
        with ThreadPoolExecutor(len(models)) as pool:
            jobs_by_arm = [
                pool.submit(arm_run, folder, a, stage, m, jobs, questions, rankings)
                for a, m in models.items()
            ]
            for future in jobs_by_arm:
                future.result()
        require(params["method_sha256"] == sha(guide.__file__), "Method changed during generation")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["s2", "s3"], required=True)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--roles", choices=list(MODEL), nargs="+", default=["astra"])
    args = parser.parse_args()
    generate(args.stage, args.jobs, args.roles)
