"""Run one independent wide-context agent per question, using public inputs only."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent.harness import config, loop, tracer
from agent.harness.adapters import get_adapter
from eval.core import ROOT, SEED, canonical, read, require, rows, sha, write
from infra import record
from infra.refine import (
    context,
    evidence,
    figure_context,
    figure_search_agent,
    generate,
    lookup,
    precision,
    source,
    wide_worker,
)
from infra.refine.qwen import batch, native, session
from infra.refine.trace_audit import FROZEN, checked
from infra.refine.wide_cache import METHOD

CACHE = ROOT / "runs/20261214T074442Z-refine-wide-cache-140bdaa771"
CACHE_SHA = "4efb45be12efcf753203e169bf24264d52a79ed8be61b721fda4f873c9152caa"


def public_inputs(folder=CACHE, expected=CACHE_SHA, scope="work"):
    manifest = folder / "manifest.json"
    require(sha(manifest) == expected, "Unexpected cache")
    meta = read(manifest)
    require(
        not meta["abort"] and meta["run_id"] == folder.name and meta["parameters"]["scope"] == scope,
        "Incomplete cache or wrong scope",
    )
    require(meta["inputs_sha256"]["retrieval/FROZEN.yaml"] == sha(FROZEN), "Changed retrieval")
    questions = checked(folder, meta, "questions.jsonl")
    rankings = checked(folder, meta, "cache.jsonl")
    qs = rows(questions)
    rs = {d["query"]: d["ranking"] for d in rows(rankings)}
    require(
        len(rs) == len(qs) == (66 if scope == "work" else 36)
        and len({q["question_id"] for q in qs}) == len(qs)
        and all(q == loop.public_question(q) and len(rs[q["question"]]) == wide_worker.LIMIT for q in qs),
        "Wrong public roster or ranking depth",
    )
    return [manifest, questions, rankings], qs, rs


def software():
    return [
        *generate.software(),
        Path(__file__),
        Path(context.__file__),
        Path(native.__file__),
        Path(batch.__file__),
        Path(wide_worker.__file__),
        METHOD,
        ROOT / "protocols/P6-visual.md",
    ]


def run_arm(folder, model, questions, rankings, jobs, params):
    name = params["arm"]
    spec = generate.spec_for(folder, name, params["stage"], model)
    spec.budget = params["budget"]
    spec.run_dir.mkdir(mode=0o700)

    def one(q):
        args = (spec, q, rankings[q["question"]], params["public_criteria"])
        role = params["role_instruction"]
        agent = (
            figure_search_agent.FigureSearchRun
            if params["variant"] in ("figure_search", "figure_search_focused")
            else figure_context.Illustrated
            if params["variant"] in ("figures", "precision")
            else lookup.Lookup
        )
        runner = agent(*args, role) if role else context.WideRun(*args)
        return runner.execute()

    counts = Counter()
    before = time.monotonic()
    answers = {}
    with ThreadPoolExecutor(jobs) as pool:
        tasks = {pool.submit(one, q): q for q in questions}
        try:
            for index, task in enumerate(as_completed(tasks), 1):
                q = tasks[task]
                row = tracer.scrub(task.result())
                generate.verify(spec, row, q, rankings[q["question"]], counts)
                counts[row["error_type"] or row["status"]] += 1
                answers[q["question_id"]] = row
                if index <= 3 or index % 10 == 0 or index == len(questions):
                    print(name, index, dict(counts), flush=True)
                if index == 3 and counts["provider_error"] + counts["harness_error"] == 3:
                    raise RuntimeError("Initial transport failures")
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
    with (folder / f"{name}-responses.jsonl").open("x") as stream:
        for q in questions:
            print(canonical(answers[q["question_id"]]), file=stream)
    write(
        folder / f"{name}.json",
        {
            "counts": counts,
            "seconds": time.monotonic() - before,
            "versions": get_adapter(model["harness"]).versions(),
            "run_id": spec.run_id,
        },
    )


def guidance(variant, fixed=False):
    if variant == "figure_search_focused":
        return figure_search_agent.FOCUSED_ROLE, figure_search_agent.focused_instructions(fixed)
    if variant == "figure_search":
        return figure_search_agent.ROLE, figure_search_agent.instructions(fixed)
    if variant == "precision":
        return precision.ROLE, precision.instructions(fixed)
    if variant in ("evidence", "figures"):
        return evidence.ROLE, evidence.instructions(fixed)
    if variant == "lookup":
        require(not fixed, "Lookup is a complete agent variant")
        return lookup.ROLE, source.INSTRUCTIONS
    if variant == "source":
        return None, source.STATIC if fixed else source.INSTRUCTIONS
    require(variant in ("focused", "images"), "Unknown instructions")
    return None, context.instructions(variant == "focused", fixed)


def definition(name, jobs, variant, count):
    """The same observable settings can be frozen before loading any questions."""
    role, stage = name.split("_")
    require(role in generate.MODEL and stage in ("s2", "s3"), "Unexpected arm")
    require(1 <= jobs <= 10 and count > 0, "Invalid size")
    fixed = stage == "s2"
    role_text, criteria = guidance(variant, fixed)
    budget = context.budget()
    if fixed:
        budget["search"]["calls"] = 1
    return {
        "stage": stage,
        "arm": name,
        "jobs": jobs,
        "count": count,
        "budget": budget,
        "variant": variant,
        "role_instruction": role_text,
        "public_criteria": criteria,
        "first_full": context.FULL,
        "first_images": context.ATTACH,
        "sdk_round_limit": None,
        "catalogue_sha256": None
        if fixed
        else hashlib.sha256(
            figure_search_agent.enriched_corpus_bytes(config.DEFAULT_CORPUS)
            if variant in ("figure_search", "figure_search_focused")
            else context.catalogue(config.DEFAULT_CORPUS)
        ).hexdigest(),
        "method_sha256": sha(context.__file__),
    }


def experiment(role, jobs, pilot=False, variant="images", fixed=False, regression=False):
    require(Path(sys.prefix).resolve() == (config.ENV_DIR / "venv").resolve(), "Use the native environment")
    require(role in generate.MODEL and 1 <= jobs <= 10, "Unexpected model or concurrency")
    files, questions, rankings = public_inputs()
    if regression:
        require(
            not pilot
            and variant in ("precision", "figure_search", "figure_search_focused")
            and role == "open"
            and not fixed,
            "Wrong check",
        )
        questions = [questions[i] for i in precision.REGRESSION]
    if pilot:
        questions = questions[:4]
    model = config.load_model(generate.MODEL[role])
    if role == "open":
        files += session.attach(model)
    stage = "s2" if fixed else "s3"
    name = role + "_" + stage
    scope = "regression" if regression else "pilot" if pilot else "work"
    params = definition(name, jobs, variant, len(questions))
    if params["role_instruction"]:
        files += [Path(lookup.__file__), ROOT / "protocols/P6-lookup.md"]
    if variant in ("evidence", "figures", "precision"):
        files += [Path(evidence.__file__), ROOT / "protocols/P6-evidence.md"]
    if variant == "precision":
        files += [Path(precision.__file__), ROOT / "protocols/P6-precision.md"]
    if variant in ("figures", "precision"):
        files += figure_context.inputs()
    if variant in ("figure_search", "figure_search_focused"):
        files += figure_search_agent.inputs()
    if variant in ("lookup", "source"):
        files += [Path(source.__file__), ROOT / "protocols/P6-source.md"]
        if fixed:
            files.append(ROOT / "protocols/P6-paired.md")
    params.update(
        scope=scope, hardware=loop.hardware(), search_latency=[] if fixed else generate.preflight(jobs)
    )
    with record.run("refine-wide-agent", files + software(), params, {name: model}, seed=SEED) as folder:
        run_arm(folder, model, questions, rankings, jobs, params)
        require(sha(context.__file__) == params["method_sha256"], "Method changed during generation")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=list(generate.MODEL), required=True)
    parser.add_argument("--jobs", type=int, default=5)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("focused", "source-first", "lookup", "evidence", "figures", "precision"):
        modes.add_argument("--" + flag, dest="variant", action="store_const", const=flag.split("-")[0])
    modes.add_argument("--figure-search", dest="variant", action="store_const", const="figure_search")
    modes.add_argument(
        "--figure-search-focused", dest="variant", action="store_const", const="figure_search_focused"
    )
    parser.set_defaults(variant="images")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--live", action="store_true", required=True)
    args = parser.parse_args()
    experiment(args.role, args.jobs, args.pilot, args.variant, args.fixed, args.regression)
