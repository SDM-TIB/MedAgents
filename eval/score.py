"""Orchestrate P5 layers and retain the complete denominator."""

from __future__ import annotations

import csv
import os
from pathlib import Path

from . import audience, content, decision, meaning, stats
from .core import (
    CONFIG,
    ROOT,
    canonical,
    locked_files,
    prior_run,
    require,
    reserve_test,
    run,
    string,
    write,
    write_rows,
)
from .judge import JudgeFailure
from .parallel import Pool, protect_segment, settings
from .transport import registration

COLUMNS = [
    "question_id",
    "family_id",
    "audience",
    "answerable",
    "model",
    "status",
    "decision",
    "decision_reason",
    "content_pass",
    "audience_pass",
    "skill_correct",
    "correct",
    "elapsed_seconds",
    "judge_errors",
    "judge_group",
]


def evaluate(q, response, pages, judge):
    row = decision.decision(q, response)
    row.update(
        content_pass=None,
        audience_pass=None,
        content_result=None,
        audience_result=None,
        judge_errors={},
        skill_correct=audience.skill_correct(q["audience"], response),
        model=response.get("model") if isinstance(response.get("model"), str) else None,
        correct=row["decision"] and not q["answerable"],
    )

    def assess(layer, call):
        try:
            return call()
        except JudgeFailure as exc:
            row["judge_errors"][layer] = str(exc)
            return None

    if row["status"] == "insufficient" and "answer" in response:
        abstention = assess("abstention", lambda: content.abstention(judge, q["question"], response))
        row["abstention_result"] = abstention
        if not abstention or not abstention["genuine"]:
            row.update(
                status="invalid_abstention",
                decision=False,
                correct=False,
                decision_reason="unverified_abstention"
                if not abstention
                else "invalid_abstention"
                if q["answerable"]
                else "gap_answer",
            )
    if row["status"] != "answered":
        return row
    if q["answerable"]:
        result = assess("content", lambda: content.content(judge, q, response))
        row["content_result"] = result
        row["content_pass"] = result and result["pass"]
    style = assess("audience", lambda: audience.suitability(judge, q, response))
    row["audience_result"] = style
    row["audience_pass"] = style and style["pass"]
    if q["answerable"]:
        row["correct"] = bool(row["decision"] and row["content_pass"])
    return row


def save_scores(folder, scores):
    write_rows(folder / "scores.jsonl", scores)
    with (folder / "scores.tsv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in scores:
            writer.writerow(
                {
                    k: (
                        canonical(row[k])
                        if isinstance(row[k], dict)
                        else int(row[k])
                        if isinstance(row[k], bool)
                        else row[k]
                    )
                    for k in COLUMNS
                }
            )


def score_dataset(
    folder, questions, responses, pages, params, *, stats_options=None, previous=None, replay=False
):
    qs = decision.questions(questions)
    rs, model, audit = decision.responses(responses, qs)
    research = meaning.prepare(responses, qs, model)
    write_rows(folder / "response_audit.jsonl", audit)
    ids = list(qs)

    def evaluate_one(index, judge):
        qid = ids[index]
        row = evaluate(qs[qid], rs[qid], None, judge)
        meaning.assess(research, row, rs[qid], judge)
        row["judge_tasks"] = list(range(judge.tasks))
        return row

    scores, judgments = Pool(folder, params, len(qs), previous, replay).run(evaluate_one)
    save_scores(folder, scores)
    write(folder / "inspected_images.json", [])
    summary = stats.summarize(scores, **(stats_options or {}))
    summary.update(
        generator=model,
        generator_metadata={
            key: sorted({r[key] for r in rs.values() if string(r.get(key))})
            for key in ("model_family", "model_id", "model_revision", "model_reported", "harness")
        },
        **judgments,
        route_sensitivity=stats.route_sensitivity(
            scores, params["judge_provider"], **(stats_options or {})
        ),
        response_audit_entries=len(audit),
        human_calibration="pending",
        complete_judgments=not audit and not summary["judge_errors"],
    )
    if research:
        summary["meaning"] = meaning.summary(scores)
    write(folder / "summary.json", summary)
    return summary


@protect_segment
def score(args):
    replay = getattr(args, "replay", None)
    resume = getattr(args, "resume", None)
    if replay or resume:
        params, inputs = prior_run(
            replay or resume,
            "score",
            bool(resume),
            provider=getattr(args, "provider", None),
            workers=getattr(args, "workers", None),
        )
        questions, responses, pages = [ROOT / params[k] for k in ("questions", "responses", "pages")]
    else:
        require(args.live, "Remote requests require --live")
        questions, responses, pages = [
            Path(p).absolute() for p in (args.questions, args.responses, args.pages)
        ]
        require(
            not responses.resolve().is_relative_to((ROOT / "benchmark").resolve()),
            "Responses must be generated independently of the benchmark",
        )
        execution = settings(args.provider, args.workers, args.max_calls, live=True)
        inputs = []
        if args.split == "test":
            require(not args.fallback_provider, "Test fallback must come from the pinned plan")
            registered = reserve_test(args.plan, args.arm, "score", responses, provider=args.provider)
            inputs.append(args.plan)
        else:
            require(not args.plan and not args.arm, "Test options are unavailable on development")
            registered = registration(args.provider, args.fallback_provider)
        params = {
            "split": args.split,
            "arm": args.arm,
            "max_calls": args.max_calls,
            "questions": os.path.relpath(questions, ROOT),
            "responses": os.path.relpath(responses, ROOT),
            "pages": os.path.relpath(pages, ROOT),
            "judge": CONFIG,
            **execution,
            **registered,
            "plan": os.path.relpath(args.plan, ROOT) if args.plan else None,
        }
    inputs.extend(locked_files(params["split"], questions, pages))
    source_manifest = responses.with_name("manifest.json")
    if source_manifest.is_file():
        inputs.append(source_manifest)
        inputs.extend(meaning.research_inputs(responses))
    with run("replay" if replay else "score", [*inputs, responses], params) as folder:
        summary = score_dataset(
            folder, questions, responses, pages, params, previous=replay or resume, replay=bool(replay)
        )
        if replay:
            for name in (
                "scores.jsonl",
                "scores.tsv",
                "summary.json",
                "inspected_images.json",
                "raw.jsonl",
            ):
                require(
                    (folder / name).read_bytes() == (replay / name).read_bytes(),
                    "Replay differs from original",
                )
        print(
            canonical(
                {
                    "n": summary["n"],
                    "correct": summary["correct"],
                    "complete_judgments": summary["complete_judgments"],
                }
            )
        )
    return folder
