"""Family bootstrap against the preselected baseline, plus an auditable workbook."""

import csv
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from evaluate import METHODS, roster, write

out = Path(sys.argv[1])


def read(name):
    with (out / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


data = read("per_question")
q = roster()
base = "late_image"
lookup = {(r["question_id"], r["method"]): r for r in data}
intervals = []
for label in ["All", "Hard", "Not hard"]:
    chosen = [x for x in q if x["answerable"] and label in ["All", x["label"]]]
    families = sorted({x["family_id"] for x in chosen})
    # One shared family draw across all arms preserves pairing within each stratum.
    rng = np.random.default_rng(20261213)
    draws = rng.integers(len(families), size=(10000, len(families)))
    groups = [
        [x["question_id"] for x in chosen if x["family_id"] == f] for f in families
    ]
    denom = np.array(list(map(len, groups)))[draws].sum(1)
    for metric in ("mrr", "recall_10"):
        for method in METHODS:
            if method == base:
                continue
            sums = np.array(
                [
                    sum(
                        float(lookup[i, method][metric])
                        - float(lookup[i, base][metric])
                        for i in ids
                    )
                    for ids in groups
                ]
            )
            lo, hi = np.quantile(sums[draws].sum(1) / denom, [0.025, 0.975])
            intervals.append(
                dict(
                    method=method,
                    reference=base,
                    label=label,
                    metric=metric,
                    n=len(chosen),
                    families=len(groups),
                    delta=float(sums.sum() / len(chosen)),
                    low=float(lo),
                    high=float(hi),
                )
            )
write(out / "paired.csv", intervals)

book = Workbook()
book.remove(book.active)
for name, records in [
    ("Scores", read("scores")),
    (
        "Questions",
        [
            {
                k: x[k]
                for k in [
                    "number",
                    "question_id",
                    "category",
                    "audience",
                    "label",
                    "label_source",
                    "question",
                    "reference",
                    "seed_id",
                    "family_id",
                    "answerable",
                ]
            }
            for x in q
        ],
    ),
    ("Per question", data),
    ("Top 10", read("top10")),
    ("Paired", intervals),
    ("Methods", [dict(method=k, description=v) for k, v in METHODS.items()]),
]:
    sheet = book.create_sheet(name)
    sheet.append(list(records[0]))
    for record in records:
        for i, k in enumerate(record):
            if (
                k
                in [
                    "number",
                    "rank",
                    "n",
                    "seeds",
                    "families",
                    "pages_ranked",
                    "gold_count",
                    "first_gold_rank",
                    "gold",
                ]
                and record[k] != ""
            ):
                record[k] = int(record[k])
            if (
                k in ["mrr", "recall_1", "recall_3", "recall_10", "score"]
                and record[k] != ""
            ):
                record[k] = float(record[k])
        sheet.append(list(record.values()))
    sheet.auto_filter.ref = sheet.dimensions
    sheet.freeze_panes = "B2"
    for i, c in enumerate(sheet[1], 1):
        c.fill = PatternFill("solid", fgColor="183D64")
        c.font = Font(color="FFFFFF", bold=True)
        sheet.column_dimensions[get_column_letter(i)].width = min(
            65,
            max(
                14,
                len(c.value) + 5,
                max(len(str(r[c.value])) for r in records[:120]) + 2,
            ),
        )
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            if isinstance(cell.value, float):
                cell.number_format = "0.0000"
            if cell.data_type == "f":
                cell.data_type = "s"
book.save(out / "retrieval.xlsx")
