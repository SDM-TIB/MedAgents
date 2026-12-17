"""Replay only correctness. No network, generated verdicts, or style scores."""

import json
import statistics
from collections import Counter, defaultdict
from random import Random

from step5.s1_inputs.roster import SEAL, STEP, check, roster, sha
from study_support.s1_judge.judge import payload
from study_support.s2_levels import content, decision

GEN = STEP / "s2_generation"
SCORES = STEP / "s3_correctness"
RESULTS = STEP / "results"
ARMS = ("qwen4", "astra")


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def paired(data):
    """Resample whole families so related questions stay together."""
    groups = defaultdict(list)
    for row in data:
        groups[row["family"]].append(int(row["astra"]) - int(row["qwen4"]))
    rng = Random(20261213)
    draws = []
    for _ in range(10000):
        sample = [d for group in rng.choices(list(groups.values()), k=len(groups)) for d in group]
        draws.append(100 * sum(sample) / len(sample))
    p = statistics.quantiles(draws, n=1000, method="inclusive")
    return {
        "n": len(data),
        "families": len(groups),
        "answerable": sum(r["answerable"] for r in data),
        "both": sum(r["astra"] and r["qwen4"] for r in data),
        "neither": sum(not r["astra"] and not r["qwen4"] for r in data),
        "only_qwen": sum(r["qwen4"] and not r["astra"] for r in data),
        "only_astra": sum(r["astra"] and not r["qwen4"] for r in data),
        "delta_pp": 100 * sum(map(sum, groups.values())) / len(data),
        "family_bootstrap_95_pp": [p[24], p[974]],
    }


def replay_arm(name, questions):
    base = GEN / "records" / name
    scores = SCORES / "records" / name
    check(sha((base / "responses.jsonl").read_bytes()) == SEAL["arms"][name], "Response seal")
    manifest = json.loads((base / "manifest.json").read_text())
    refs = rows(scores / "correctness.jsonl")
    answers = rows(base / "responses.jsonl")
    calls = rows(scores / "content.jsonl")
    pending = {c["question_index"]: c for c in calls}
    check(len(pending) == len(calls), "Duplicate verdict")
    result, rankings = [], []
    failures = Counter()
    technical = Counter()
    for i, (q, response, ref) in enumerate(zip(questions, answers, refs, strict=True)):
        qid = q["question_id"]
        check(qid == response["question_id"] == ref["question_id"] and response["model"] == name, "Pairing")
        trace = base / f"traces/{qid}.jsonl"
        (digest,) = [
            v for k, v in manifest["outputs_sha256"].items() if k.endswith("/traces/" + trace.name)
        ]
        check(sha(trace.read_bytes()) == digest, "Trace integrity")
        events = rows(trace)
        check(all(e["question_id"] == qid for e in events), "Trace ID")
        first = next(e for e in events if e["type"] == "tool_result" and e["name"] == "search_corpus")
        check(first["query"] == q["question"] and len(first["page_ids"]) == 10, "Initial search")
        rankings.append(first["page_ids"])
        (prompt,) = [e for e in events if e["type"] == "prompt"]
        check(
            (GEN / "instruction.md").read_text().strip() in prompt["text"] and len(prompt["images"]) == 3,
            "Prompt",
        )

        # Reconstruct the exact content request, including reference and schema.
        # Only accept a stored reply bound to that request by its original digest.
        def stored(kind, instruction, data, schema, index=i):
            raw = pending.pop(index)
            check(raw["kind"] == kind == "content" and not raw["error"], "Invalid content call")
            check(
                sha(payload(instruction, data, schema, ())) == raw["request_sha256"],
                "Content request mismatch",
            )
            return json.loads(raw["candidate"])

        d = decision.decision(q, response)
        verdict = content.content(stored, q, response) if d["decision"] and q["answerable"] else None
        ok = d["decision"] and (not q["answerable"] or verdict["pass"])
        check(
            ref
            == {
                "question_id": qid,
                "correct": ok,
                "decision": d["decision"],
                "decision_reason": d["decision_reason"],
                "content_result": verdict,
            },
            "Score mismatch",
        )
        if not ok:
            failures[d["decision_reason"] if not d["decision"] else "content"] += 1
        if response["error_type"]:
            technical[response["error_type"]] += 1
        result.append(ok)
    check(not pending, "Unused content verdict")
    return (
        result,
        rankings,
        {
            "correct": sum(result),
            "n": len(result),
            "failures": dict(failures),
            "technical": dict(technical),
            "answerable_correct": sum(v and q["answerable"] for v, q in zip(result, questions)),
            "abstained_correct": sum(v and not q["answerable"] for v, q in zip(result, questions)),
        },
    )


def summary():
    """Verify public results independently of the restricted text and images."""
    data = rows(RESULTS / "paired.jsonl")
    expected = json.loads((RESULTS / "comparison.json").read_text())
    for name in ARMS:
        check(all(type(r[name]) is bool for r in data), "Expected binary outcomes")
        check(sum(r[name] for r in data) == expected[name]["correct"], "Total")
        for answerable, key in [(True, "answerable_correct"), (False, "abstained_correct")]:
            check(sum(r[name] for r in data if r["answerable"] is answerable) == expected[name][key], key)
    for key, value in paired(data).items():
        check(expected[key] == value, key)
    return data


def replay():
    import csv

    from step5.s2_generation.generate import SETTINGS, SKILLS

    plan = json.loads((STEP / "s1_inputs/records/plan.json").read_text())
    for model in plan["models"].values():
        model.pop("_file")
    check(all(plan[key] == value for key, value in SETTINGS.items()), "Model or budget drift")
    for path in SKILLS.glob("*/SKILL.md"):
        check(
            sha(path.read_bytes()) == plan["inputs"]["../cardiocite/" + str(path.relative_to(STEP.parent))],
            "Skill drift",
        )
    for directory in (STEP / "s1_inputs", GEN, SCORES):
        index = directory / "records/INDEX.tsv"
        with index.open() as stream:
            for entry in csv.DictReader(stream, delimiter="\t"):
                path = index.parent / entry["file"]
                check(sha(path.read_bytes()) == entry["sha256"], "Record integrity: " + str(path))

    questions = roster()
    expected = json.loads((RESULTS / "comparison.json").read_text())
    data = [{"family": q["family_id"], "answerable": q["answerable"]} for q in questions]
    rankings = []
    for name in ARMS:
        passed, ranking, stats = replay_arm(name, questions)
        check(
            stats == {k: v for k, v in expected[name].items() if k not in ("generation", "scoring")}, name
        )
        rankings.append(ranking)
        for row, ok in zip(data, passed, strict=True):
            row[name] = ok
    stats = paired(data)
    for k in (3, 10):
        stats[f"same_top{k}"] = sum(x[:k] == y[:k] for x, y in zip(*rankings, strict=True))
    check(stats == {k: v for k, v in expected.items() if k not in ARMS}, "Paired statistics")
    errors = [
        {"id": q["question_id"], "qwen4": r["qwen4"], "astra": r["astra"]}
        for q, r in zip(questions, data)
        if not (r["qwen4"] and r["astra"])
    ]
    check(errors == json.loads((RESULTS / "error_ids.json").read_text()), "Error IDs")
    families = {}
    for row in data:
        row["family"] = families.setdefault(row["family"], len(families) + 1)
    check(data == summary(), "Released rows differ")
    return data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Verify all restricted records")
    data = replay() if parser.parse_args().full else summary()
    for name in ARMS:
        print(name, sum(x[name] for x in data), "/", len(data))
