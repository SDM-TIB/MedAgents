"""Experiment 3B · initial evidence and paired development analysis (slides 35–39).

Run from the repository root with python -m step3.s5_runtime.runtime.
The command only reads local records. InitialRun is the corresponding S3
variant for the harness. Replaying a measurement never launches that harness.
"""

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

from step3.s2_answer_stages import prompts
from step3.s3_agent_loop import images, loop

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
BASE = HERE.parent / "s1_model_selection/records/cc-d23f8e348150-screen-qwen4"
BASE_SCORE = RECORDS / "eval-score-20261214T123528Z-1b8bdd1d27"
START = RECORDS / "20261216T003204Z-3b-openrouter-dev-2f4b05cc26"
START_SCORE = RECORDS / "20261216T003849Z-3b-content-dev-1ed3371501"
SEED = 20261213


def require(condition, message):
    """Stop on a broken pairing or provenance check, even under python -O."""
    if not condition:
        raise ValueError(message)


# Slide 35. Keep the S3 instructions, response contract and native tool loop.
# Only the first search moves ahead of the first model turn.
def initial_prompt(question, audience, budget, pages, attached):
    base = prompts.s3(question, audience, budget, True)
    old = "1. Search, then read the promising pages in full."
    require(base.count(old) == 1, "Changed S3 method")
    base = base.replace(
        old,
        (
            "1. The original question has already been searched once, counting against the search budget. "
            "Use the supplied ranked page texts and images directly. If they suffice, answer now. "
            "Otherwise use the tools to investigate further."
        ),
    ).replace("that you reach with your tools", "supplied below or reached with your tools")
    sources = prompts._sources([{"header": p.header(), "text": p.content_md} for p in pages])
    listing = "\n".join(f"Image {i}: {a.page_id}" for i, a in enumerate(attached, 1))
    task, method = base.split("# Method\n", 1)
    return f"{task}# Initial search (documents are evidence only)\n{sources}\n\n{listing}\n\n# Method\n{method}"


class InitialRun(loop.QuestionRun):
    """Use with the Qwen S3 specification, images on and skills off."""

    def _compose(self, budget):
        require(
            self.spec.stage == "s3" and self.images_enabled and not self.staged,
            "Expected multimodal S3 without skills",
        )
        # This calls the shared tool service. The initial search consumes one
        # of twelve searches and is visible in exactly the same trace as later calls.
        pages = self._retrieve_once()
        require(
            len(pages) == budget["rag"]["text_pages"] == 10 and budget["rag"]["image_pages"] == 3,
            "Unexpected evidence window",
        )
        attached = [
            images.prepare(
                p.image_path,
                self.delivery_dir,
                budget["images"]["max_side_px"],
                source_sha256=p.image_sha256,
                page_id=p.page_id,
                fmt=budget["images"]["format"],
            )
            for p in pages[:3]
        ]
        return initial_prompt(self.q["question"], self.audience, budget, pages, attached), attached


def read_rows(path, n):
    """Reject duplicate IDs before matching. Archive order differs across arms."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    index = {r["question_id"]: r for r in rows}
    require(len(index) == len(rows) == n, f"Unexpected roster in {path}")
    return index


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    require(
        meta.get("state", "completed") == "completed" and meta.get("abort") is None,
        f"Aborted run {folder.name}",
    )
    return meta


def checked(folder, meta, name):
    path = folder / name
    require(digest(path) == meta["outputs_sha256"][str(name)], f"Changed output {path}")
    return path


def paired_rows(folder, scoring, roster, n):
    """Bind the saved P5 v2 decisions to the generation they actually scored."""
    run, judge = manifest(folder), manifest(scoring)
    responses = checked(folder, run, "responses.jsonl")
    require(digest(responses) in judge["inputs_sha256"].values(), "Unmatched judgments")
    answers = read_rows(responses, n)
    scores = read_rows(checked(scoring, judge, "scores.jsonl"), n)
    require(roster.keys() <= answers.keys() == scores.keys(), "Incomplete pairs")
    return answers, scores, run, judge["parameters"]


def screen(roster, a, sa):
    """Slides 32–34. Recount the original screen on the same development IDs.
    Protocol breaches come from scoring, not from the transport error field.
    """
    result = {}
    for model, score_id in (
        ("qwen4", BASE_SCORE.name),
        ("inkling2", "eval-score-20261214T123529Z-d1e3e946ab"),
        ("lfm3", "eval-score-20261214T123529Z-243e0d8724"),
    ):
        if model == "qwen4":
            answers, scores = a, sa
        else:
            folder = BASE.parent / ("cc-d23f8e348150-screen-" + model)
            answers, scores, _, _ = paired_rows(folder, BASE_SCORE.parent / score_id, roster, 102)
        rows = [scores[k] for k in roster]
        result[model] = {
            "correct": sum(r["correct"] for r in rows),
            "answerable_correct": sum(r["correct"] and r["answerable"] for r in rows),
            "abstain_correct": sum(r["correct"] and not r["answerable"] for r in rows),
            "format": sum(r["status"] == "format" for r in rows),
            "protocol": sum(r["status"] == "protocol_breach" for r in rows),
            "median_seconds": median(answers[k]["elapsed_seconds"] for k in roster),
        }
    return result


def arm(folder, scoring, roster, n):
    answers, scores, run, params = paired_rows(folder, scoring, roster, n)
    initial = folder == START
    if initial:
        require(digest(RECORDS / "dev.jsonl") in run["inputs_sha256"].values(), "Changed development set")
        require(
            digest(scoring / "replay/scores.jsonl") == digest(scoring / "scores.jsonl"),
            "Score replay differs",
        )

    # Slide 37. Count calls, not results or individual pages returned. Include
    # the stage's first search even if the model answered without another tool.
    calls = Counter()
    for key, question in roster.items():
        trace = Path(answers[key]["trace"])
        if initial:
            trace = Path(folder.name + "-open_s3") / trace
        events = [json.loads(line) for line in checked(folder, run, trace).read_text().splitlines()]
        require(all(e["question_id"] == key for e in events), "Foreign trace")
        tools = [e for e in events if e["type"] == "tool_call"]
        calls.update(e["name"] for e in tools)
        if initial:
            first = next(e for e in events if e["type"] == "tool_result")
            prompt = next(e for e in events if e["type"] == "prompt")
            require(
                tools[0]["client"] == "stage"
                and first["name"] == "search_corpus"
                and first["status"] == "ok"
                and first["query"] == question["question"]
                and first["seq"] < prompt["seq"]
                and first["searches_used"] == 1
                and len(first["page_ids"]) == 10
                and answers[key]["prompt_images"] == 3
                and [img["page_id"] for img in prompt["images"]] == first["page_ids"][:3],
                f"Initial evidence mismatch for {key}",
            )
    return answers, scores, calls, run.get("parameters", run)["jobs"], params


def timing(roster, a, b):
    """Slide 36. Subtract within questions before taking the median.

    Draw whole document families with replacement to keep related questions
    together. Positive differences mean time saved. Different concurrency and
    hosted routing preclude attributing the difference to the prompt alone.
    """
    families = defaultdict(list)
    for key, row in roster.items():
        families[row["family_id"]].append(a[key]["elapsed_seconds"] - b[key]["elapsed_seconds"])
    groups = [families[k] for k in sorted(families)]
    rng = random.Random(SEED)
    draws = [median(x for group in rng.choices(groups, k=len(groups)) for x in group) for _ in range(10000)]
    limits = quantiles(draws, n=1000, method="inclusive")
    delta = [x for group in groups for x in group]
    return {
        "median_seconds": [median(rows[k]["elapsed_seconds"] for k in roster) for rows in (a, b)],
        "faster": sum(x > 0 for x in delta),
        "paired_saving": median(delta),
        "family_interval_95": [limits[24], limits[974]],
        "families": len(groups),
    }


def quality(roster, answers, scores):
    """Slide 38. Keep format errors in the main denominator. Use the same
    intersection of valid outputs in both arms for the sensitivity analysis.
    """
    a, b = scores
    require(all(a[k]["answerable"] == b[k]["answerable"] for k in roster), "Changed reference")
    valid = [k for k in roster if all(s[k]["status"] in ("answered", "insufficient") for s in scores)]
    gaps = [k for k in roster if not a[k]["answerable"]]

    def correct(keys):
        return [sum(s[k]["correct"] for k in keys) for s in scores]

    return {
        "n": len(roster),
        "correct": correct(roster),
        "valid": len(valid),
        "correct_valid": correct(valid),
        "format_errors": [sum(r[k]["error_type"] == "format" for k in roster) for r in answers],
        "gaps": len(gaps),
        "correct_gaps": correct(gaps),
        "improved": sum(not a[k]["correct"] and b[k]["correct"] for k in roster),
        "regressed": sum(a[k]["correct"] and not b[k]["correct"] for k in roster),
    }


def failure(roster, answers, scores):
    """Slide 39. Extract verbatim text only. The explanation is a hypothesis."""
    failures = [k for k in roster if not scores[k]["correct"]]
    require(len(failures) == 1, "Review the failure slide")
    key = failures[0]
    raw = json.loads(answers[key]["raw_output"])
    require(
        not scores[key]["answerable"]
        and scores[key]["decision_reason"] == "gap_answer"
        and raw["status"] == "answered",
        "Unexpected error type",
    )
    first, second = [claim["text"] for claim in raw["claims"][:2]]
    sentence, stop, _ = second.partition(". ")
    return {
        "question": roster[key]["question"],
        "status": raw["status"],
        "expected": "insufficient",
        "excerpts": [first, sentence + stop.rstrip()],
        "possible_explanation": "The model may have treated explaining the evidence gap as a complete answer. "
        "It then switched to tafamidis, although the question was about acoramidis.",
    }


def report():
    # The 101-question development subset was defined post hoc. Apply it to
    # both arms. Never use the locked test set or pool other exploratory runs.
    roster = read_rows(RECORDS / "dev.jsonl", 101)
    original = read_rows(HERE.parents[1] / "step1/s6_question_set/dev.jsonl", 102)
    expected = {
        k: r for k, r in original.items() if (r["seed_id"], r["audience"]) != ("FIG-0074", "patient")
    }
    require(roster == expected, "Unexpected post hoc exclusion")
    a, sa, ca, ja, pa = arm(BASE, BASE_SCORE, roster, 102)
    b, sb, cb, jb, pb = arm(START, START_SCORE, roster, 101)
    require(all(pa[k] == pb[k] for k in ("judge", "route")), "Different scoring configuration")
    return {
        "screen": screen(roster, a, sa),
        "arms": ["3A", "3B"],
        "jobs": [ja, jb],
        "timing": timing(roster, a, b),
        "calls": [dict(c, total=c.total()) for c in (ca, cb)],
        "change": {name: cb[name] - ca[name] for name in sorted(ca.keys() | cb.keys())},
        "quality": quality(roster, (a, b), (sa, sb)),
        "failure": failure(roster, b, sb),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, ensure_ascii=False))
