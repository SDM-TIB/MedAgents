"""Verify the settings and launches recorded in private generation traces.

The design identifies the respondents and their traces. No benchmark or service
is consulted. Hashes refer to the harness boundary, not a provider's internals.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import tomllib
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
from pathlib import Path

from agent.harness import config, tracer
from eval.core import ROOT, read, require
from infra import record
from infra.study_design import PHASES, location
from retrieval.records import rows, verify

FRONTIER_ID = "gpt-6.3-astra"
FRONTIER_BINARY = "/usr/bin/codex"
ALLOWED_KEYS = {
    "approval_policy",
    "web_search",
    "project_doc_max_bytes",
    "project_root_markers",
    "hide_agent_reasoning",
    "skills.bundled.enabled",
    "skills.config",
    "model_reasoning_effort",
    *(
        "mcp_servers.cardiocite." + k
        for k in (
            "command",
            "args",
            "startup_timeout_sec",
            "tool_timeout_sec",
            "enabled_tools",
            "default_tools_approval_mode",
        )
    ),
}


def frontier(settings, launch, image_count, work_suffix=None):
    """Check the executed argument vector, including ambiguous later overrides."""
    argv = launch["argv"]
    require(
        settings["model_id"] == FRONTIER_ID
        and settings["harness"] == "codex_cli"
        and settings["reasoning_effort"] == "high"
        and settings["codex_binary"] == FRONTIER_BINARY
        and settings["auth"]["kind"] == "codex_login",
        "Unexpected frontier configuration",
    )
    require(
        argv[:3] == [FRONTIER_BINARY, "exec", "--json"]
        and "--ignore-user-config" in argv
        and "--ephemeral" in argv
        and argv[-1] == "-"
        and argv.count("--image") == image_count,
        "Unexpected native launch",
    )
    options = defaultdict(list)
    configs = defaultdict(list)
    i = 3
    switches = {"--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check"}
    while i < len(argv) - 1:
        key = argv[i]
        if key in switches:
            i += 1
            continue
        require(
            i + 1 < len(argv) - 1 and key in {"-c", "--cd", "--color", "--model", "--sandbox", "--image"},
            "Unrecognized CLI argument",
        )
        value = argv[i + 1]
        if key == "-c":
            prop, eq, entry = value.partition("=")
            switch = prop.startswith("features.") and prop[9:].isidentifier() and entry == "false"
            require(eq and prop not in configs and (prop in ALLOWED_KEYS or switch), "Unexpected override")
            require(set(tomllib.loads("item=" + entry)) == {"item"}, "Multiple overrides")
            configs[prop].append(entry)
        else:
            options[key].append(value)
        i += 2
    require(
        options["--model"] == [FRONTIER_ID]
        and options["--sandbox"] == ["read-only"]
        and options["--color"] == ["never"]
        and len(options["--cd"]) == 1
        and Path(options["--cd"][0]).is_absolute()
        and configs["model_reasoning_effort"] == ['"high"']
        and configs["web_search"] == ['"disabled"'],
        "Wrong model, effort or execution setting",
    )
    if work_suffix:
        require(
            Path(options["--cd"][0]).parts[-len(work_suffix) :] == work_suffix,
            "Unexpected launch workspace",
        )


def inspect(events, row, meta, counts):
    """Distinguish a real native call from a carried decision or blocked input."""
    loop = defaultdict(list)
    foreign = 0
    for event in events:
        require(
            event["question_id"] == row["question_id"] and event["run_id"] == meta["run_id"],
            "Mismatched trace",
        )
        if event["source"] == "loop":
            loop[event["type"]].append(event)
        if (event["source"], event["type"]) == ("adapter", "native_tool_call") and event.get("foreign"):
            foreign += 1
            counts[
                "resource_listings" if event.get("name") == "list_mcp_resources" else "other_foreign"
            ] += 1
    require(foreign == row["foreign_tool_calls"], "Mismatched outside tool count")
    counts["questions_with_foreign_calls"] += int(foreign > 0)
    require(len(loop["final"]) == len(loop["run_end"]) == 1, "Missing or duplicate outcome")
    final = loop["final"][0]
    require(
        all(final.get(k) == row.get(k) for k in ("status", "parse_status", "error_type", "claims"))
        and loop["run_end"][0]["status"] == row["status"],
        "Result differs from final trace",
    )
    blocked = row.get("error_type") == "source_not_completed"
    carried = bool(row.get("carried_abstention"))
    if blocked or carried:
        require(
            meta["stage"] == "render"
            and not (blocked and carried)
            and row["status"] == ("error" if blocked else "insufficient"),
            "Invalid inherited outcome",
        )
    expected = int(not blocked and not carried)
    require(
        len(loop["harness_start"]) == len(loop["harness_end"]) == expected,
        "Missing or duplicate native invocation",
    )
    require(len(loop["run_start"]) == len(loop["prompt"]) == int(not blocked), "Unexpected prompt count")
    if blocked:
        counts["blocked"] += 1
        return None

    model = meta["model"]
    start, prompt = loop["run_start"][0], loop["prompt"][0]
    budget = deepcopy(meta["budget"])
    if meta["stage"] in ("s1", "s2"):
        budget["search"]["calls"] = 1
    require(
        all(start[k] == meta[k] for k in ("stage", "seed", "skills_mode", "images"))
        and start["model"] == model["name"]
        and start["harness"] == model["harness"]
        and start["model_id"] == model["model_id"]
        and start["budget"] == budget,
        "Unexpected settings at question start",
    )
    digest = hashlib.sha256(prompt["text"].encode()).hexdigest()
    require(
        digest == start["prompt_sha256"] == prompt["text_sha256"]
        and len(prompt["images"]) == row["prompt_images"],
        "Prompt mismatch",
    )
    if carried:
        counts["carried"] += 1
    else:
        launch = loop["harness_start"][0]
        require(launch["wall_clock_s"] == budget["wall_clock_s"], "Changed time limit")
        if model["name"] == "astra":
            work_suffix = (meta["run_id"], "work", Path(row["trace"]).stem, "workspace")
            frontier(model, launch, len(prompt["images"]), work_suffix)
            counts["checked_cli_high"] += 1
        counts["launches"] += 1
        counts["nonzero_exit"] += int(loop["harness_end"][0]["exit_code"] != 0)
    return digest


def collect(folder, meta):
    counts, ids, used = Counter(), {}, set()
    for row in rows(folder / "responses.jsonl"):
        qid = row["question_id"]
        require(
            qid not in ids
            and row["run_id"] == meta["run_id"]
            and row["stage"] == meta["stage"]
            and row["model"] == meta["model"]["name"],
            "Unexpected assignment",
        )
        name = row["trace"]
        trace = folder / name
        require(
            trace.resolve() == trace and trace.parent == folder / "traces" and trace not in used,
            "Invalid or repeated trace",
        )
        used.add(trace)
        verify(trace, meta["outputs_sha256"][name])
        ids[qid] = inspect(rows(trace), row, meta, counts)
        counts[row["status"]] += 1
        counts["foreign_tool_calls"] += row.get("foreign_tool_calls") or 0
    require(len(ids) == meta["benchmark"]["questions"] > 0, "Incomplete assignment")
    require(
        used == {folder / k for k in meta["outputs_sha256"] if k.startswith("traces/")},
        "Unmatched manifest traces",
    )
    return ids, {"n": len(ids), **counts}


def audit(phase):
    design = location(phase) / "design.json"
    plan = read(design)
    require(plan["phase"] == phase, "Wrong phase")
    inputs = [Path(__file__), design, config.BUDGET_FILE]
    budget = config.load_budget()
    jobs = {}
    for key, arm in plan["arms"].items():
        folder = ROOT / "runs" / arm["run_id"]
        manifest, responses = folder / "manifest.json", folder / "responses.jsonl"
        require(
            folder.parent == ROOT / "runs"
            and manifest.resolve() == manifest
            and responses.resolve() == responses,
            "Indirect input",
        )
        meta = read(manifest)
        require(arm["model"] in ("qwen4", "inkling2", "lfm3", "astra"), "Unknown generator")
        model = config.load_model(arm["model"])
        inputs.append(Path(model["_file"]))
        require(
            meta["state"] == "completed"
            and meta["run_id"] == arm["run_id"]
            and meta["stage"] == arm["stage"]
            and meta["seed"] == plan["seed"]
            and meta["skills_mode"] == arm["skills"]
            and meta["images"] == arm["images"]
            and meta["model"]["name"] == arm["model"]
            and meta["model_file"]["sha256"] == arm["model_sha256"] == model["_sha256"]
            and meta["model"] == tracer.scrub({k: v for k, v in model.items() if not k.startswith("_")})
            and meta["budget"] == budget
            and meta["budget_sha256"] == config.canonical_sha256(budget)
            and meta["benchmark"]["sha256"] == plan["question_sha256"],
            "Generation differs from registration",
        )
        verify(responses, meta["outputs_sha256"][responses.name])
        if "reuse_sha256" in arm:
            verify(responses, arm["reuse_sha256"])
        inputs.extend((manifest, responses))
        jobs[key] = folder, meta
    with record.run("launch-audit", inputs, {"phase": phase, "selection": False}, seed=plan["seed"]) as out:
        reports, prompts, matches = {}, {}, {}
        for key, (folder, meta) in jobs.items():
            prompts[key], reports[key] = collect(folder, meta)
        for a, b in combinations(jobs, 2):
            left, right = prompts[a], prompts[b]
            require(left.keys() == right.keys(), "Different assignments")
            ma, mb = jobs[a][1], jobs[b][1]
            if ma["stage"] == "render" or (ma["stage"], ma["images"]) != (mb["stage"], mb["images"]):
                continue
            matches[f"{a}__{b}"] = {"same_text": sum(left[k] == right[k] for k in left), "n": len(left)}
        record.write(out / "audit.json", {"arms": reports, "same_stage_prompts": matches})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    audit(parser.parse_args().phase)
