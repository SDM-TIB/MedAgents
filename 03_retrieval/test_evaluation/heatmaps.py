"""Rebuild both test heatmaps from a single question-level results table.

Run python3 heatmaps.py outputs/per_question.csv build/heatmaps after installing
requirements.txt. The benchmark complexity_judging directory supplies the reference
labels and question roster. No rankings, inference, or HTML files are needed.

The new directory contains scores.csv, the supplementary difficulty.csv and
the two-panel figure in PNG, SVG and editable LaTeX formats.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from difficulty import build
from evaluate import METHODS, METRICS, roster, summarize, write

# Each method must describe the same wording and difficulty assignment.
FIELDS = ("seed_id", "family_id", "audience", "label", "label_source", "answerable")


def read_results(source: Path) -> list[dict]:
    """Recover numeric scores and boolean eligibility, checking each join by ID."""
    questions = {q["question_id"]: q for q in roster()}
    pending = {(qid, method) for qid in questions for method in METHODS}
    rows = []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        required = {"question_id", "method", *FIELDS, *METRICS}
        if len(set(columns)) != len(columns) or not required.issubset(columns):
            raise ValueError("Missing or repeated columns in per_question.csv")
        for row in reader:
            key = row["question_id"], row["method"]
            if key not in pending:
                raise ValueError(f"Unknown or duplicate question and method: {key}")
            pending.remove(key)
            question = questions[key[0]]
            for field in FIELDS:
                expected = question[field]
                if row[field] != ("" if expected is None else str(expected)):
                    raise ValueError(f"Inconsistent {field} for {key}")
            # CSV strings such as 'False' would otherwise be truthy in summarize.
            row["answerable"] = question["answerable"]
            for metric in METRICS:
                value = row[metric]
                if row["answerable"]:
                    if not value or not 0 <= float(value) <= 1:
                        raise ValueError(f"Invalid {metric} for {key}")
                    row[metric] = float(value)
                elif value != "":
                    raise ValueError(f"Unexpected {metric} for evidence gap {key}")
            rows.append(row)
    if pending:
        raise ValueError(f"Missing {len(pending)} question and method pairs")
    return rows


def generate(source: Path, destination: Path) -> None:
    """Aggregate the validated table and export with the study's shared renderer."""
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    rows = read_results(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)
        # Both the bootstrap and the headline scores use the same validated rows.
        write(stage / "per_question.csv", rows)
        write(stage / "scores.csv", list(summarize(rows)))
        build(stage)
        destination.mkdir()
        for name in (
            "scores.csv",
            "difficulty.csv",
            "difficulty.png",
            "difficulty.svg",
            "difficulty.tex",
        ):
            (stage / name).rename(destination / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Question-level results CSV")
    parser.add_argument("destination", type=Path, help="New output directory")
    args = parser.parse_args()
    generate(args.source, args.destination)
