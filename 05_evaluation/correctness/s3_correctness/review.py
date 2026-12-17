"""Prepare a blinded review or compute correctness from completed human verdicts."""

import argparse
import json
import os
from pathlib import Path

from step5.s1_inputs.roster import check, roster, sha
from step5.s3_correctness.replay import rows
from study_support.s2_levels.decision import decision, displayed


def packet(q, answer):
    # Bind the review to the visible answer and its rubric, without exposing the arm.
    return {
        "question_id": q["question_id"],
        "question": q["question"],
        "reference": q["reference"],
        "response": displayed(answer),
        "criteria": q["criteria"],
        "verdicts": [""] * len(q["criteria"]),
    }


def evaluate(questions, answers, review=None):
    """Keep failures in the denominator. Never interpret missing ratings as failures."""
    check(len({q["question_id"] for q in questions}) == len(questions), "Duplicate question")
    packets = []
    scores = []
    for q, a in zip(questions, answers, strict=True):
        check(q["question_id"] == a["question_id"], "Question order mismatch")
        check("answer" not in a, "Only structured research answers are eligible")
        d = decision(q, a)
        passed = d["decision"]
        if passed and q["answerable"]:
            item = packet(q, a)
            check(bool(item["criteria"]), "No criteria")
            if review is not None:
                check(len(packets) < len(review), "Missing review")
                filled = review[len(packets)]
                ratings = filled["verdicts"]
                check(dict(filled, verdicts=item["verdicts"]) == item, "Question or answer changed")
                check(
                    isinstance(ratings, list)
                    and len(ratings) == len(item["criteria"])
                    and all(v in ("met", "missing", "wrong", "uncertain") for v in ratings),
                    "Incomplete review",
                )
                passed = all(v == "met" for v in ratings)
            packets.append(item)
        scores.append({"question_id": q["question_id"], "correct": passed})
    if review is None:
        return packets
    check(len(packets) == len(review), "Extra reviews")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    data = evaluate(roster(), rows(args.responses), rows(args.review) if args.review else None)
    with args.out.open("x") as stream:
        for record in data:
            print(json.dumps(record, ensure_ascii=False), file=stream)
    if args.review:
        print(
            sum(r["correct"] for r in data), "/", len(data), "review SHA-256", sha(args.review.read_bytes())
        )
    else:
        print(len(data), "answers require review")


if __name__ == "__main__":
    main()
