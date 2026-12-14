"""Exercise concurrent native generators on fictional fixtures only.

This probe has no benchmark or corpus option. The output describes delivery
and timing. None of these replies can be used to select a study arm.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from agent.harness import config
from agent.harness.tests import synthetic
from infra import generation, record

NATIVE = record.ROOT / "build/harness-env/venv/bin/python"
ROUTES = ("astra", "qwen4", "inkling2")
SEED = 20261213


def questions(slots):
    if not 1 <= slots <= 12:
        raise ValueError("Invalid probe size")
    # Start with the only task whose facts require reading the image.
    return [(1, 0, 2)[i % 3] for i in range(slots)]


def summarize(rows, model, ids):
    if Counter(row["question_id"] for row in rows) != Counter(ids):
        raise ValueError("Missing or repeated probe IDs")
    if any(row["model"] != model or row["stage"] != "s3" for row in rows):
        raise ValueError("Unexpected probe model or stage")
    errors = Counter(row["error_type"] for row in rows if row["status"] == "error")
    return {
        "attempts": len(rows),
        "status": dict(Counter(row["status"] for row in rows)),
        "errors": dict(errors),
        "elapsed_seconds": sorted(row["elapsed_seconds"] for row in rows),
        "with_image": sum(bool(row.get("images_delivered")) for row in rows),
        "with_search": sum(bool(row.get("searches_used")) for row in rows),
    }


def exercise(folder, model, env, fixture, fixture_path, ids):
    argv = [
        str(NATIVE),
        "-m",
        "agent.stages.s3_agent",
        "--model",
        model,
        "--jobs",
        str(len(ids)),
        "--benchmark",
        str(fixture_path),
        "--corpus",
        str(fixture["db"]),
        "--retrieval-cmd",
        fixture["retrieval_cmd"],
        "--runs-dir",
        str(folder),
        "--run-id",
        model,
        "--skills",
        "off",
        "--images",
        "on",
        "--seed",
        str(SEED),
    ]
    with (folder / f"{model}.log").open("xb") as log:
        subprocess.run(
            argv,
            env=env,
            cwd=record.ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1000,
        )
    root = folder / model
    manifest = json.loads((root / "manifest.json").read_text())
    path = root / "responses.jsonl"
    if (
        manifest["state"] != "completed"
        or manifest["outputs_sha256"]["responses.jsonl"] != record.sha(path)
        or manifest["model_file"]["sha256"] != config.load_model(model)["_sha256"]
    ):
        raise ValueError("Probe configuration or evidence changed")
    result = summarize([json.loads(line) for line in path.read_text().splitlines()], model, ids)
    result["runtime_seconds"] = manifest["runtime_seconds"]
    record.write(folder / f"{model}.json", result)
    print(model, json.dumps(result, sort_keys=True), flush=True)
    return result


def probe(models, slots):
    indices = questions(slots)
    if not models or len(set(models)) != len(models) or not set(models) <= set(ROUTES):
        raise ValueError("Specify each native route once")
    if slots * len(models) > 12 or not NATIVE.exists():
        raise ValueError("At most twelve slots and the native environment are required")
    hosted = any(name != "astra" for name in models)
    params = {
        "models": models,
        "slots_per_model": slots,
        "synthetic": True,
        "provider_policy": generation.POLICY if hosted else None,
    }
    inputs = [
        Path(__file__),
        Path(synthetic.__file__),
        Path(generation.__file__),
        record.ROOT / "agent/harness/budget.yaml",
        record.ROOT / "protocols/P3.sha256",
    ]
    inputs.extend(record.ROOT / f"agent/models/{m}.yaml" for m in models)
    with record.run("route-probe", inputs, params, generation.registry() if hosted else {}, SEED) as folder:
        fixture = synthetic.build(folder / "fixture")
        path = folder / "fictional.jsonl"
        ids = []
        with path.open("x", encoding="utf-8") as out:
            for i, index in enumerate(indices):
                ids.append(f"fictional-{i:02d}")
                row = {**fixture["questions"][index], "question_id": ids[-1]}
                out.write(json.dumps(row) + "\n")
        clean = config.base_env()
        clean.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        relay = generation.pinned(folder, clean) if hosted else nullcontext(clean)
        with relay as env, ThreadPoolExecutor(max_workers=len(models)) as pool:
            jobs = {
                m: pool.submit(exercise, folder, m, clean if m == "astra" else env, fixture, path, ids)
                for m in models
            }
            results = {m: job.result() for m, job in jobs.items()}
        failures = 0
        if hosted:
            upstream = (folder / "upstream.jsonl").read_text().splitlines()
            failures = sum(
                row.get("http_status") != 200 or "failure" in row or row.get("stream_error", False)
                for row in map(json.loads, upstream)
            )
        record.write(folder / "result.json", {"models": results, "relay_failures": failures})
        if failures or any(r["errors"] for r in results.values()):
            raise RuntimeError("Probe reported errors. Inspect the retained diagnostics.")


def main(argv=None):
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", required=True, action="store_true")
    cli.add_argument("--slots", type=int, required=True, help="parallel questions per route")
    cli.add_argument("models", nargs="+", choices=ROUTES)
    args = cli.parse_args(argv)
    probe(args.models, args.slots)


if __name__ == "__main__":
    main()
