"""Bind three development runs before P5 scoring and select by the P3 rule.

See protocols/P3-selection.md for the required sequence and audit limitations.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import sys
from collections import Counter
from pathlib import Path

import yaml

from .harness import cli as stage_cli
from .harness import config
from .harness.tracer import sha256_file

CANDIDATES = ("qwen4", "inkling2", "lfm3")  # fixed order, also the last tie-break
STAGE = "s3"
SELECTED = config.MODELS_DIR / "SELECTED.yaml"
TECHNICAL_FAILURES = ("abort", "error", "format", "missing", "duplicate")
RULE = (
    "highest pooled strict success on the development split (summary.strict.estimate of the P5 evaluator); "
    "ties: fewer technical failures (abort, error, format, missing, duplicate), then the fixed order qwen4, inkling2, lfm3"
)


def _stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _refuse_test(path: Path) -> None:
    if "test" in path.name.lower():
        raise SystemExit(f"refusing {path.name}: the screening runs on the development split only")


def cmd_run(args) -> int:
    benchmark = Path(args.benchmark)
    _refuse_test(benchmark)
    stamp = args.stamp or _stamp()
    index_dir = Path(args.runs_dir).resolve() / f"harness-screen-{stamp}"
    index_dir.mkdir(parents=True, exist_ok=False)
    index = {
        "kind": "development screening",
        "stage": STAGE,
        "images": True,
        "skills": "off",
        "benchmark": str(benchmark.resolve()),
        "benchmark_sha256": sha256_file(benchmark),
        "budget": str(Path(args.budget).resolve()),
        "budget_sha256": config.canonical_sha256(config.load_budget(args.budget)),
        "git": config.git_commit(),
        "started": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runs": {},
    }
    exit_code = 0
    for name in args.models:
        run_id = f"harness-screen-{stamp}-{name}"
        argv = [
            "--model",
            name,
            "--benchmark",
            str(benchmark),
            "--run-id",
            run_id,
            "--runs-dir",
            args.runs_dir,
            "--images",
            "on",
            "--skills",
            "off",
            "--budget",
            args.budget,
            "--seed",
            str(args.seed),
            "--jobs",
            str(args.jobs),
            "--corpus",
            args.corpus,
            "--retrieval-cmd",
            args.retrieval_cmd,
            "--retrieval-mode",
            args.retrieval_mode,
            "--retrieval-cwd",
            args.retrieval_cwd,
        ]
        if args.limit is not None:
            argv += ["--limit", str(args.limit)]
        try:
            status = stage_cli.main(STAGE, "development screening", argv)
        except SystemExit as exc:  # configuration problems of one candidate are recorded, not hidden
            status = exc.code if isinstance(exc.code, int) else 1
            print(f"{name}: {exc}", file=sys.stderr)
        except Exception as exc:
            status = 1
            print(f"{name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        index["runs"][name] = {
            "run_id": run_id,
            "responses": f"{run_id}/responses.jsonl",
            "exit_status": status,
        }
        exit_code = exit_code or status
    index["finished"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (index_dir / "generation-index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"index": str(index_dir / "generation-index.json"), "runs": index["runs"]}, indent=2))
    return exit_code


def _pairs(items, label):
    pairs = [x.split("=", 1) for x in items if "=" in x]
    if len(pairs) != 3 or len({x[0] for x in pairs}) != 3 or {x[0] for x in pairs} != set(CANDIDATES):
        raise ValueError(f"need exactly one {label} NAME=PATH for each candidate")
    return {k: Path(v).resolve() for k, v in pairs}


def _locks():
    from eval import core

    questions = config.REPO_ROOT / "benchmark/dev.jsonl"
    pages = config.REPO_ROOT / "corpus/pages.tsv"
    core.locked_files("dev", questions, pages)
    locks = {}
    for name in ("P2", "P3", "P4", "P5"):
        lock = config.REPO_ROOT / f"protocols/{name}.sha256"
        entries = {}
        for line in lock.read_text().splitlines():
            value, path = line.split(maxsplit=1)
            path = path.removeprefix("*").removeprefix("./")
            core.require(core.DIGEST.fullmatch(value) and path not in entries, "Invalid protocol lock")
            file = (config.REPO_ROOT / path).resolve()
            core.require(
                file.is_relative_to(config.REPO_ROOT) and file.is_file() and core.sha(file) == value,
                "Changed protocol lock entry",
            )
            entries[path] = value
        core.require(f"protocols/{name}.md" in entries, "Protocol missing from lock")
        if name == "P3":
            required = {
                "protocols/P3-selection.md",
                "agent/screen_dev.py",
                "agent/models/screen_dev.py",
                "agent/harness/budget.yaml",
                "agent/harness/prompts.py",
            }
            required.update(
                str(p.relative_to(config.REPO_ROOT))
                for p in (config.REPO_ROOT / "agent/models").glob("*.yaml")
                if p.name != "SELECTED.yaml"
            )
            core.require(
                required <= entries.keys(), "Selection implementation or P3 inputs missing from lock"
            )
        if name == "P4":
            required = {
                "agent/.agents/skills/writing-for-experts/SKILL.md",
                "agent/.agents/skills/writing-for-patients/SKILL.md",
                "agent/.agents/skills/audience_adapter.py",
                "agent/stages/render.py",
            }
            core.require(required <= entries.keys(), "P4 inputs missing from lock")
        if name == "P5":
            required = {str(p.relative_to(config.REPO_ROOT)) for p in core.program_files()}
            core.require(required <= entries.keys(), "P5 inputs missing from lock")
        locks[name] = core.sha(lock)
    frozen_path = config.REPO_ROOT / "retrieval/FROZEN.yaml"
    frozen = core.read(frozen_path)
    integrity = frozen.pop("integrity_sha256", None)
    core.require(
        integrity == core.digest(core.canonical(frozen).encode())
        and frozen.get("schema") == "cardiocite-p2-freeze-v1"
        and frozen.get("phase") == "dev",
        "Invalid frozen search",
    )
    locks["retrieval"] = core.sha(frozen_path)
    locks["benchmark"] = core.sha(config.REPO_ROOT / "benchmark/LOCK.sha256")
    return locks


def _ids(rows):
    ids = [r.get("question_id") for r in rows]
    if not ids or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("empty, invalid or duplicate question IDs")
    return sorted(ids)


def _head():
    from eval import core

    state = config.git_commit()
    core.require(
        isinstance(state, dict)
        and isinstance(state.get("commit"), str)
        and not state.get("dirty_agent_or_protocols"),
        "Commit unavailable or agent/protocols dirty",
    )
    return state["commit"]


def _time(value):
    from eval import core

    try:
        parsed = dt.datetime.fromisoformat(value)
        core.require(parsed.tzinfo is not None, "Timestamp must include timezone")
        return parsed
    except (ValueError, TypeError):
        raise ValueError("Invalid timestamp") from None


def _search_method(retrieval):
    """Only a local translator port is transport, and only for the P2 CLI."""
    from eval import core

    core.require(
        isinstance(retrieval, dict) and retrieval.get("mode") in ("oneshot", "server"),
        "Invalid search configuration",
    )
    command = retrieval.get("command")
    core.require(isinstance(command, str), "Missing search command")
    words = shlex.split(command)
    if (
        len(words) >= 6
        and Path(words[0]).name.startswith("python")
        and words[1:4] == ["-m", "infra.retrieval_gpu", "search"]
    ):
        core.require(words[4] == "--connection", "Missing private connection")
        socket_file = Path(words[5])
        core.require(
            socket_file.name == "endpoint.json"
            and socket_file.parent.name.startswith("retrieval-socket-")
            and socket_file.parent.parent.resolve() == (config.REPO_ROOT / "build").resolve(),
            "Invalid private connection",
        )
        return {"command": words[:5] + ["<private connection>"] + words[6:], "mode": retrieval["mode"]}
    if (
        len(words) >= 4
        and Path(words[0]).name.startswith("python")
        and words[1:3] == ["-m", "retrieval"]
        and words[3] in ("search", "serve")
    ):
        normalized = []
        i = 0
        while i < len(words):
            word = words[i]
            if word == "--local-port":
                core.require(i + 1 < len(words) and words[i + 1].isdigit(), "Invalid local port")
                normalized.append("--local-port=<transport>")
                i += 2
            elif word.startswith("--local-port="):
                core.require(word.partition("=")[2].isdigit(), "Invalid local port")
                normalized.append("--local-port=<transport>")
                i += 1
            else:
                normalized.append(word)
                i += 1
        return {"command": normalized, "mode": retrieval["mode"]}
    return {"command": words, "mode": retrieval["mode"]}


def _generation(name, path, ids, commit):
    from eval import core

    core.require(
        path.name == "responses.jsonl" and path.is_file() and not path.is_symlink(),
        "Invalid responses path",
    )
    mpath = path.with_name("manifest.json")
    m = core.read(mpath)
    model = config.load_model(name)
    core.require(_time(m.get("started")) <= _time(m.get("finished")), "Invalid generation times")
    core.require(
        m.get("run_id") == path.parent.name and m.get("state") == "completed" and m.get("finished"),
        "Incomplete generation",
    )
    core.require(
        m.get("git") == {"commit": commit, "dirty_agent_or_protocols": False}
        and m.get("stage") == "s3"
        and m.get("images") is True
        and m.get("skills_mode") == "off"
        and m.get("skills") == [],
        "Wrong generation configuration",
    )
    core.require(
        m.get("model", {}).get("name") == name
        and m.get("model_file", {}).get("sha256") == model["_sha256"],
        "Wrong model",
    )
    bench = m.get("benchmark") or {}
    dev = (config.REPO_ROOT / "benchmark/dev.jsonl").resolve()
    core.require(
        Path(bench.get("path") or ".").resolve() == dev
        and bench.get("sha256") == core.sha(dev)
        and bench.get("questions") == len(ids),
        "Wrong development input",
    )
    argv = (m.get("extra") or {}).get("argv")
    core.require(
        isinstance(argv, list)
        and not any(
            x == "--limit"
            or x.startswith("--limit=")
            or x == "--question-id"
            or x.startswith("--question-id=")
            or x == "--final-test"
            for x in argv
        ),
        "Limited or test generation",
    )
    core.require(
        m.get("source_responses") is None
        and m.get("outputs_sha256", {}).get("responses.jsonl") == core.sha(path),
        "Altered generation output",
    )
    rows = core.rows(path)
    core.require(
        _ids(rows) == ids
        and all(
            r.get("model") == name
            and r.get("stage") == "s3"
            and r.get("error_type") not in ("configuration", "invalid_input")
            for r in rows
        ),
        "Invalid generation records",
    )
    core.require(
        not any(x.get("error_type") in ("configuration", "invalid_input") for x in m.get("aborted", [])),
        "Invalid generation",
    )
    common = {
        k: m.get(k)
        for k in ("benchmark", "budget", "budget_sha256", "seed", "corpus", "retrieval", "prompts_sha256")
    }
    core.require(all(common[k] is not None for k in common), "Missing generation configuration")
    core.require(m["budget_sha256"] == config.canonical_sha256(m["budget"]), "Invalid budget hash")
    expected = core.sha(config.REPO_ROOT / "retrieval/FROZEN.yaml")
    core.require(
        common["retrieval"].get("frozen_sha256") == expected,
        "Search configuration was not bound to this run",
    )
    common["retrieval"] = {**_search_method(common["retrieval"]), "frozen_sha256": expected}
    return {
        "responses": str(path),
        "responses_sha256": core.sha(path),
        "manifest_sha256": core.sha(mpath),
        "common": common,
    }


def cmd_seal(args):
    from eval import core

    locks = _locks()
    commit = _head()
    ids = _ids(core.rows(config.REPO_ROOT / "benchmark/dev.jsonl"))
    paths = _pairs(args.response, "--response")
    runs = {n: _generation(n, paths[n], ids, commit) for n in CANDIDATES}
    core.require(
        len({core.canonical(r["common"]) for r in runs.values()}) == 1, "Different generation configuration"
    )
    output = Path(args.output).resolve()
    core.require(output.name == "screen.json" and not output.exists(), "Use a new screen.json")
    created = core.now()
    core.require(
        all(
            _time(core.read(paths[n].with_name("manifest.json"))["finished"]) < _time(created)
            for n in CANDIDATES
        ),
        "Generation must finish before the seal second",
    )
    screen = {"version": 1, "created": created, "commit": commit, "locks": locks, "ids": ids, "runs": runs}
    area = config.REPO_ROOT / "build/eval-seals/dev-screen"
    area.mkdir(parents=True, exist_ok=True)
    reservation = area / (locks["benchmark"] + ".json")
    # Exclusive creation is the one-screen-per-lock reservation; never silently replace it.
    core.write(reservation, screen)
    output.parent.mkdir(parents=True, exist_ok=True)
    core.write(output, screen)
    print(json.dumps({"screen": str(output), "sha256": core.sha(output)}))
    return 0


def _load_score(name, directory, screen):
    from eval import core

    recorded = core.read(directory / "manifest.json")
    core.require(
        not any("test" in Path(k).name.lower() for k in recorded.get("inputs_sha256", {})),
        "Test input in score manifest",
    )
    m = core.checked_run(directory, "score")
    core.require(
        {"summary.json", "scores.jsonl", "response_audit.jsonl"} <= m["outputs_sha256"].keys(),
        "Missing score output hashes",
    )
    p = m["parameters"]
    from eval import transport

    core.require(
        p.get("judge") == core.CONFIG and p.get("route") == transport.profile(p.get("provider")),
        "Wrong judge configuration",
    )
    transport.routes(p)
    expected = screen["runs"][name]
    core.require(
        m.get("commit") == screen["commit"]
        and _time(m.get("started")) > _time(screen["created"])
        and _time(m.get("finished")) >= _time(m.get("started")),
        "Score must start after seal at the same commit",
    )
    core.require(
        p.get("split") == "dev"
        and (config.REPO_ROOT / p["responses"]).resolve() == Path(expected["responses"]),
        "Wrong score responses or split",
    )
    core.require(
        m["inputs_sha256"].get(p["responses"]) == expected["responses_sha256"], "Wrong score input hash"
    )
    manifest_key = str(Path(p["responses"]).with_name("manifest.json"))
    core.require(
        m["inputs_sha256"].get(manifest_key) == expected["manifest_sha256"], "Wrong source manifest hash"
    )
    core.require(
        all(k in m["inputs_sha256"] for k in (p["questions"], p["pages"])), "Missing score input hashes"
    )
    core.require(
        (config.REPO_ROOT / p["questions"]).resolve()
        == (config.REPO_ROOT / "benchmark/dev.jsonl").resolve()
        and (config.REPO_ROOT / p["pages"]).resolve() == (config.REPO_ROOT / "corpus/pages.tsv").resolve(),
        "Wrong score inputs",
    )
    core.require(not core.rows(directory / "response_audit.jsonl"), "Response audit is not empty")
    summary = core.read(directory / "summary.json")
    rows = core.rows(directory / "scores.jsonl")
    core.require(
        summary.get("generator") == name and _ids(rows) == screen["ids"] and summary.get("n") == len(rows),
        "Wrong score identity or IDs",
    )
    core.require(
        all(type(r.get("strict")) is bool and isinstance(r.get("judge_errors"), dict) for r in rows),
        "Invalid score rows",
    )
    questions = {q["question_id"]: q for q in core.rows(config.REPO_ROOT / "benchmark/dev.jsonl")}
    core.require(
        all(
            all(
                r.get(k) == questions[r["question_id"]].get(k)
                for k in ("family_id", "audience", "answerable")
            )
            for r in rows
        ),
        "Score question metadata mismatch",
    )
    observed_judge_errors = dict(
        sorted(
            Counter(
                f"{layer}/{reason}" for r in rows for layer, reason in r["judge_errors"].items()
            ).items()
        )
    )
    core.require(
        summary.get("response_audit_entries") == 0
        and summary.get("judge_errors") == observed_judge_errors
        and summary.get("judge_error_questions") == sum(bool(r["judge_errors"]) for r in rows)
        and summary.get("complete_judgments") == (not observed_judge_errors),
        "Inconsistent judgment audit",
    )
    lower = sum(r["strict"] for r in rows)
    uncertain = sum(not r["strict"] and bool(r["judge_errors"]) for r in rows)
    core.require(
        summary.get("strict_count") == lower
        and summary.get("strict", {}).get("estimate") == lower / len(rows),
        "Inconsistent strict score",
    )
    counts = summary.get("error_counts") or {}
    core.require(
        all(
            type(counts.get(k)) is int and counts[k] == sum(r.get("decision_reason") == k for r in rows)
            for k in TECHNICAL_FAILURES
        ),
        "Inconsistent technical failures",
    )
    errors = sum(counts[k] for k in TECHNICAL_FAILURES)
    audience = {
        a: {
            "n": sum(r.get("audience") == a for r in rows),
            "strict": sum(r["strict"] for r in rows if r.get("audience") == a),
            "judge_error_questions": sum(bool(r["judge_errors"]) for r in rows if r.get("audience") == a),
        }
        for a in ("expert", "patient")
    }
    return {
        "score_run": os.path.relpath(directory, config.REPO_ROOT),
        "summary_sha256": core.sha(directory / "summary.json"),
        "n": len(rows),
        "strict": lower / len(rows),
        "strict_ci95": summary["strict"].get("ci95"),
        "strict_count": lower,
        "upper_bound": (lower + uncertain) / len(rows),
        "judge_error_questions": summary.get("judge_error_questions"),
        "judge_errors": summary.get("judge_errors"),
        "errors": errors,
        "audience": audience,
        "config": {
            k: p.get(k)
            for k in ("questions", "pages", "judge", "judge_provider", "judge_fallback", "max_calls")
        },
    }


def cmd_select(args):
    from eval import core

    output = Path(args.output)
    core.require(not output.exists(), "Selection fixed once; output exists")
    screen_path = Path(args.screen).resolve()
    screen = core.read(screen_path)
    locks = _locks()
    core.require(
        screen.get("version") == 1 and screen.get("locks") == locks and screen.get("commit") == _head(),
        "Changed screen, locks or commit",
    )
    reservation = config.REPO_ROOT / "build/eval-seals/dev-screen" / (locks["benchmark"] + ".json")
    core.require(core.read(reservation) == screen, "Screen does not match reservation")
    ids = _ids(core.rows(config.REPO_ROOT / "benchmark/dev.jsonl"))
    core.require(ids == screen["ids"], "Changed question IDs")
    for name in CANDIDATES:
        core.require(
            _generation(name, Path(screen["runs"][name]["responses"]), ids, screen["commit"])
            == screen["runs"][name],
            "Changed generation",
        )
    given = _pairs(args.score, "--score")
    scores = {n: _load_score(n, given[n], screen) for n in CANDIDATES}
    core.require(
        len({core.canonical(s["config"]) for s in scores.values()}) == 1, "Different judge configuration"
    )
    ranked = sorted(
        CANDIDATES, key=lambda n: (-scores[n]["strict"], scores[n]["errors"], CANDIDATES.index(n))
    )
    chosen = ranked[0]
    invariant = all(
        scores[a]["strict"] > scores[b]["upper_bound"]
        or (
            scores[a]["strict"] == scores[b]["upper_bound"]
            and (scores[a]["errors"], CANDIDATES.index(a)) < (scores[b]["errors"], CANDIDATES.index(b))
        )
        for a, b in zip(ranked, ranked[1:])
    )
    model = config.load_model(chosen)
    record = {
        "selected": chosen,
        "model_id": model["model_id"],
        "harness": model["harness"],
        "model_file_sha256": model["_sha256"],
        "split": "dev",
        "stage": STAGE,
        "rule": RULE,
        "screen": os.path.relpath(screen_path, config.REPO_ROOT),
        "screen_sha256": core.sha(screen_path),
        "decided_by_tie_break": any(scores[n]["strict"] == scores[chosen]["strict"] for n in ranked[1:]),
        "ranking": ranked,
        "ranking_invariant": invariant,
        "candidates": scores,
        "selected_utc": core.now(),
        "git": _head(),
        "note": "Development measurement; judge-error upper bounds are sensitivity bounds, not confidence intervals.",
    }
    with open(output, "x", encoding="utf-8") as handle:
        yaml.safe_dump(record, handle, sort_keys=False, allow_unicode=True)
    print(
        json.dumps(
            {"selected": chosen, "ranking": ranked, "ranking_invariant": invariant, "written": str(output)}
        )
    )
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser(
        "run", help="generate stage 3 responses of the candidates on the development split"
    )
    run.add_argument("--benchmark", required=True)
    run.add_argument("--models", nargs="+", default=list(CANDIDATES), choices=CANDIDATES)
    run.add_argument("--runs-dir", default=str(config.RUNS_DIR))
    run.add_argument("--budget", default=str(config.BUDGET_FILE))
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--jobs", type=int, default=1)
    run.add_argument("--limit", type=int, help="first N questions only (technical check, not a screening)")
    run.add_argument("--corpus", default=str(config.DEFAULT_CORPUS))
    run.add_argument("--retrieval-cmd", default=config.DEFAULT_RETRIEVAL_CMD)
    run.add_argument("--retrieval-mode", choices=("oneshot", "server"), default="oneshot")
    run.add_argument("--retrieval-cwd", default=str(config.REPO_ROOT))
    run.add_argument("--stamp", help=argparse.SUPPRESS)
    run.set_defaults(func=cmd_run)
    seal = sub.add_parser("seal", help="bind three complete generation runs before scoring")
    seal.add_argument("--response", action="append", default=[], metavar="NAME=PATH")
    seal.add_argument("--output", required=True)
    seal.set_defaults(func=cmd_seal)
    select = sub.add_parser("select", help="fix the choice from three development score runs")
    select.add_argument("--screen", required=True)
    select.add_argument("--score", action="append", default=[], metavar="NAME=DIR")
    select.add_argument("--output", default=str(SELECTED))
    select.set_defaults(func=cmd_select)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
