"""S5 · Levels · Independent, bidirectional P4 audit integrated into the P5 journal."""

from collections import Counter
from pathlib import Path

from study_support.s1_judge.grouping import keyed_schema, normalize
from study_support.s1_judge.judge import JudgeFailure
from study_support.s2_levels import decision
from study_support.s3_scoring import core


def research_inputs(responses):
    """Bind the unedited S3 to a native writing arm by private input hashes."""
    manifest = Path(responses).with_name("manifest.json")
    if not manifest.is_file():
        return []
    run = core.read(manifest)
    if run.get("stage") != "render":
        return []
    source = run["source_responses"]
    path = (core.ROOT / source["path"]).resolve()
    core.require(path.is_relative_to((core.ROOT / "runs").resolve()), "S3 path outside private runs")
    core.require(path.name == "responses.jsonl" and core.sha(path) == source["sha256"], "S3 input changed")
    info = path.with_name("manifest.json")
    src = core.read(info)
    core.require(
        src.get("stage") == "s3"
        and src.get("images") is True
        and src.get("skills_mode") == "off"
        and src.get("state") == "completed"
        and src["model_file"]["sha256"] == run["model_file"]["sha256"]
        and src["benchmark"]["sha256"] == run["benchmark"]["sha256"]
        and src["outputs_sha256"]["responses.jsonl"] == source["sha256"],
        "Writing needs the successful acquisition of a matching research batch",
    )
    return [
        path,
        info,
        core.ROOT / "protocols/P4.md",
        core.ROOT / "step4/s1_skills/audience_adapter.py",
        core.ROOT / "step3/s2_answer_stages/prompts.py",
        core.ROOT / "step3/s3_agent_loop/loop.py",
    ]


def prepare(responses, questions, current_model):
    files = research_inputs(responses)
    if not files:
        return None
    from step3.s3_agent_loop.loop import load_audience_adapter

    sources, model, audit = decision.responses(files[0], questions)
    core.require(not audit and current_model == model, "Missing or mismatched research batch")
    return sources, load_audience_adapter()


def assess(pair, row, rendered, judge):
    if not pair:
        return
    sources, adapter = pair
    row.update(meaning_pass=None, meaning_result=None, meaning_status="not_rewritten")
    if row["status"] != "answered":
        return
    src = sources[row["question_id"]]
    try:
        def bound_judge(kind, instruction, data, schema, images=()):
            if kind != "p4_meaning":
                return judge(kind, instruction, data, schema, images)
            ids = [pair["id"] for pair in data["pairs"]]
            item = schema["properties"]["items"]["items"]["properties"]
            wire_schema = {**schema, "properties": {**schema["properties"],
                "items": keyed_schema(ids, {**schema["properties"]["items"]["items"],
                    "properties": {key: value for key, value in item.items() if key != "id"},
                    "required": [key for key in item if key != "id"]})}}
            instruction += " Return items as an object keyed by the exact local IDs."
            return normalize(judge(kind, instruction, data, wire_schema, images), "items", ids, wire_schema)

        answer = adapter.review_records(src, rendered, judge=bound_judge)
    except JudgeFailure as exc:
        row["judge_errors"]["meaning"] = str(exc)
        row["meaning_status"] = "unresolved"
    except (ValueError, KeyError, TypeError):
        row["judge_errors"]["meaning"] = "input_alignment"
        row["meaning_status"] = "unverified"
    else:
        row.update(meaning_pass=answer["pass"], meaning_result=answer, meaning_status="assessed")


def summary(rows):
    by_reader = {}
    for audience in ("all", "patient", "expert"):
        subset = [r for r in rows if r["audience"] == audience or audience == "all"]
        complete = [r for r in subset if r["meaning_status"] == "assessed"]
        statements = [v for r in complete for v in r["meaning_result"]["items"]]
        by_reader[audience] = {
            "n": len(subset),
            "status": dict(Counter(r["meaning_status"] for r in subset)),
            "assessed_answers": len(complete),
            "equivalent_answers": sum(r["meaning_pass"] is True for r in complete),
            "assessed_claims": len(statements),
            "source_entails_rewrite": dict(Counter(v["source_entails_rewrite"] for v in statements)),
            "rewrite_entails_source": dict(Counter(v["rewrite_entails_source"] for v in statements)),
        }
    return by_reader
