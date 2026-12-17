"""Command line shared by the stage modules.

    python -m step3.s2_answer_stages.s3_agent --model astra --benchmark step1/s6_question_set/dev.jsonl

Every stage takes the same options, so that stages differ only in the module
that is started. ``--images off`` is the counter-check without page images.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from step3.s3_agent_loop import config
from step3.s3_agent_loop.loop import RunSpec, read_jsonl, run


def parser(stage: str, description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True,
                   help="model name in step3/s1_model_selection (qwen4, inkling2, lfm3, astra) or path to a model YAML")
    p.add_argument("--benchmark", required=True,
                   help="JSON Lines file with question_id, question, audience (other fields are ignored)")
    p.add_argument("--study-phase", choices=("screen", "dev", "test"), help="registered generation phase")
    p.add_argument("--arm", help="registered generation arm")
    p.add_argument("--run-id", help="default: harness-<stage>-<model>-<UTC time>")
    p.add_argument("--runs-dir", default=str(config.RUNS_DIR), help="parent of the run directory")
    p.add_argument("--images", choices=("on", "off"), default="on",
                   help="off: no page images reach the model (counter-check)")
    p.add_argument("--budget", default=str(config.BUDGET_FILE), help="budget file (default: step3/s2_answer_stages/budget.yaml)")
    p.add_argument("--seed", type=int, default=0, help="seed passed to backends that accept one")
    p.add_argument("--limit", type=int, help="run only the first N questions")
    p.add_argument("--question-id", action="append", help="run only this question (repeatable)")
    p.add_argument("--jobs", type=int, default=1, help="questions run in parallel")
    p.add_argument("--final-test", action="store_true",
                   help="required to run on a benchmark file whose name starts with 'test'")
    if stage != "s0":
        p.add_argument("--corpus", default=str(config.DEFAULT_CORPUS), help="corpus SQLite database")
        p.add_argument("--image-path-template",
                       help="only for corpora without an image_relpath column, e.g. 'images/{image_sha256}.webp'")
    if stage in ("s1", "s2", "s3"):
        p.add_argument("--retrieval-cmd", default=config.DEFAULT_RETRIEVAL_CMD,
                       help="external retrieval program; {query} and {k} are substituted in its arguments")
        p.add_argument("--retrieval-mode", choices=("oneshot", "server"), default="oneshot")
        p.add_argument("--retrieval-cwd", default=str(config.REPO_ROOT))
    if stage in ("s3", "render"):
        p.add_argument("--skills", choices=("off", "auto", "oracle"), default="off",
                       help="off: no skill present | auto: both audience skills present, the agent chooses | "
                            "oracle: only the skill matching the audience is present and its use is requested")
        p.add_argument("--skills-dir", default=str(config.SKILLS_DIR))
    if stage == "render":
        p.add_argument("--source", required=True,
                       help="responses.jsonl of the run whose claims are re-rendered")
        p.add_argument("--language", help="language of the questions when the benchmark has no 'language' field")
    return p


def select_questions(args) -> list[dict]:
    path = Path(args.benchmark)
    if path.name.lower().startswith("test") and not args.final_test:
        raise SystemExit("refusing to run on a test file without --final-test "
                         "(the locked test set is used once, after all choices are frozen)")
    questions = read_jsonl(path)
    if args.question_id:
        wanted = set(args.question_id)
        questions = [q for q in questions if str(q.get("question_id")) in wanted]
        missing = wanted - {str(q.get("question_id")) for q in questions}
        if missing:
            raise SystemExit(f"question_id not in benchmark: {sorted(missing)}")
    if args.limit is not None:
        questions = questions[: args.limit]
    if not questions:
        raise SystemExit("no questions selected")
    return questions


def main(stage: str, description: str, argv: list[str] | None = None) -> int:
    args = parser(stage, description).parse_args(argv)
    model = config.load_model(args.model)
    budget = config.load_budget(args.budget)
    locked_test = config.REPO_ROOT / "step1/s6_question_set/test.jsonl"
    if args.study_phase or args.arm:
        from step3.s2_answer_stages.study_design import admit
        admit(stage, args)
    elif Path(args.benchmark).resolve() == locked_test or (
        Path(args.benchmark).stat().st_nlink > 1 and locked_test.is_file()
        and Path(args.benchmark).samefile(locked_test)
    ):
        raise SystemExit("the locked test set requires a registered design and an unused arm")
    questions = select_questions(args)
    run_id = args.run_id or "harness-{}-{}-{}".format(
        stage, model["name"], dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    spec = RunSpec(
        run_id=run_id, run_dir=Path(args.runs_dir).resolve() / run_id, stage=stage, model=model, budget=budget,
        images=args.images == "on", skills_mode=getattr(args, "skills", "off"),
        corpus_path=Path(args.corpus).resolve() if stage != "s0" else None,
        image_path_template=getattr(args, "image_path_template", None),
        retrieval_cmd=getattr(args, "retrieval_cmd", None), retrieval_mode=getattr(args, "retrieval_mode", "oneshot"),
        retrieval_cwd=getattr(args, "retrieval_cwd", None),
        skills_dir=Path(getattr(args, "skills_dir", config.SKILLS_DIR)).resolve(), seed=args.seed,
        default_language=getattr(args, "language", None), extra={"argv": sys.argv[1:] if argv is None else argv},
    )
    sources = source_path = None
    if stage == "render":
        source_path = Path(args.source).resolve()
        sources = {str(r["question_id"]): r for r in read_jsonl(source_path)}
    outcome = run(spec, questions, benchmark_path=Path(args.benchmark).resolve(), sources=sources,
                  jobs=args.jobs, source_path=source_path)
    manifest = outcome["manifest"]
    print(json.dumps({"run_id": run_id, "run_dir": str(spec.run_dir), "state": manifest["state"],
                      "counts": manifest["counts"], "runtime_seconds": manifest.get("runtime_seconds")}, indent=2))
    return 0 if manifest["state"] == "completed" else 1
