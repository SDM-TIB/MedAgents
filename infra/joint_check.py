"""Synthetic native research, two writing arms, blinded grading and byte replay.

This fixture never reads the benchmark. It exercises the question/claim/page/box joins
on generated pages and sends only the fictional corpus to the two pinned routes.
"""

import argparse
import csv
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

from agent.harness.tests import synthetic
from eval import ab_skills, core, score, stats
from eval.parallel import Pool, settings
from eval.transport import registration
from infra.generation import POLICY, pinned, registry
from infra.record import ROOT, run, sha, write


def fixture(folder):
    generated = synthetic.build(folder / "fixture")
    db = generated["db"]
    with closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(x) for x in conn.execute("SELECT * FROM pages ORDER BY page_id")]
    p = folder / "pages.tsv"
    with p.open("x", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t")
        out.writeheader()
        out.writerows(rows)

    def e(page, coords):
        target = generated["page_ids"]["guideline"][page - 1]
        r = next(row for row in rows if row["page_id"] == target)
        return {
            "page_id": target,
            "image_sha256": r["image_sha256"],
            "image": r["image_relpath"],
            "box": coords,
        }

    qtext, qvisual, qgap = generated["questions"]
    qtext.update(
        audience="patient",
        question="Which Zephyr score puts me in the high tier?",
        criteria=["The score is 12 or higher."],
        reference="At least 12.",
        answerable=True,
        evidence=[e(2, [100, 100, 1150, 420])],
    )
    qvisual.update(
        criteria=["Review after 47 days.", "The code word is KESTREL-7."],
        reference="47 days, KESTREL-7.",
        answerable=True,
        evidence=[e(3, synthetic.TABLE_BOX), e(3, synthetic.FOOTNOTE_BOX)],
    )
    qgap.update(criteria=[], reference=None, answerable=False, evidence=[])
    questions = folder / "synthetic.jsonl"
    core.write_rows(questions, [{**q, "family_id": "synthetic-lumen"} for q in (qvisual, qtext, qgap)])
    return db, generated["retrieval_cmd"], questions, p


def pair_summary(pairs, ratings):
    """Account for each question once, keeping failed research outside the packet count."""
    core.require(
        [r["question_id"] for r in ratings] == [x["question_id"] for x, _ in pairs],
        "Missing or reordered preference rows",
    )
    verified = sum(
        r["equal_input_protocol"] is True and r["reason"] != "source_not_completed" for r in ratings
    )
    failures = sum(
        r["equal_input_protocol"] is False
        and r["reason"] == "source_not_completed"
        and core.string(r.get("source_error_type"))
        for r in ratings
    )
    core.require(verified + failures == len(pairs), "Unverified pair")
    return {
        "pairs": verified,
        "source_not_completed": failures,
        "rates": {r["question_id"]: r["reason"] for r in ratings},
    }


def check(args):
    provider = "gemma-openrouter"
    models = registry()
    params = {
        **registration(provider, "gemma-vllm"),
        **settings(provider, 2, 30, live=True),
        "max_calls": 30,
        "synthetic": True,
        "generation_policy": POLICY,
    }
    inputs = [
        Path(__file__),
        ROOT / "infra/generation.py",
        ROOT / "agent/harness/tests/synthetic.py",
        ROOT / "agent/.agents/skills/audience_adapter.py",
        ROOT / "agent/harness/loop.py",
        ROOT / "agent/harness/prompts.py",
        *core.program_files(),
    ]
    with run("joint-check", inputs, params, models) as folder:
        db, search, qs, pages = fixture(folder)
        py = "build/harness-env/venv/bin/python"
        inputs = {}
        with pinned(folder) as env:
            for stage in ("research", "without", "with"):
                step = "s3_agent" if stage == "research" else "render"
                target = folder / stage
                cmd = [
                    py,
                    "-m",
                    "agent.stages." + step,
                    "--model",
                    args.model,
                    "--benchmark",
                    str(qs),
                    "--runs-dir",
                    str(folder),
                    "--run-id",
                    stage,
                    "--corpus",
                    str(db),
                    "--jobs",
                    "3",
                    "--seed",
                    "20261213",
                ]
                if stage == "research":
                    cmd += ["--retrieval-cmd", search]
                else:
                    cmd += [
                        "--source",
                        str(inputs["research"]),
                        "--skills",
                        "auto" if stage == "with" else "off",
                    ]
                subprocess.run(cmd, check=True, env=env, stdin=subprocess.DEVNULL, timeout=960)
                inputs[stage] = target / "responses.jsonl"
        summaries = {}
        for stage, responses in inputs.items():
            dest = folder / ("checked-" + stage)
            dest.mkdir()
            result = score.score_dataset(dest, qs, responses, pages, params)
            summaries[stage] = {
                k: result.get(k) for k in ("n", "complete_judgments", "judge_errors", "meaning")
            }
            print(stage, result["n"], result["complete_judgments"], result["judge_errors"], flush=True)
            replica = folder / ("replay-" + stage)
            replica.mkdir()
            score.score_dataset(replica, qs, responses, pages, params, previous=dest, replay=True)
            for name in (
                "scores.jsonl",
                "scores.tsv",
                "summary.json",
                "inspected_images.json",
                "raw.jsonl",
            ):
                core.require(sha(dest / name) == sha(replica / name), "Replay mismatch")
        pairs = stats.pair_rows(
            *(core.rows(folder / ("checked-" + s) / "scores.jsonl") for s in ("without", "with"))
        )
        preference = ab_skills.prepare_preferences(
            qs, [inputs["without"], inputs["with"]], pairs, expected_source=inputs["research"]
        )

        dest = folder / "paired"
        dest.mkdir()
        ratings, _ = Pool(dest, params, len(pairs), None, False).run(preference)
        core.write_rows(dest / "preferences.jsonl", ratings)
        summaries.update(pair_summary(pairs, ratings))
        write(folder / "check.json", summaries)
        print(
            "Fixed-input pairs:", summaries["pairs"], "Source failures:", summaries["source_not_completed"]
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=["inkling2", "qwen4"], default="inkling2")
    cli.add_argument("--live", action="store_true", required=True)
    check(cli.parse_args())
