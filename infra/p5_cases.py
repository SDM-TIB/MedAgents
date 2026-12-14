"""Fixed, nonclinical cases for a check of the complete scoring path.

Two small tables supply all visible facts. Neither an atom list nor a model
response is read from the study. Only the scorer receives the constructed
question and response. The expected decisions stay in a separate record.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from eval.core import SEED, require, sha, write_rows
from eval.evidence_blind import Pages

RECORDS = (
    ("J12", 18, 3, "blue"),
    ("K37", 52, 1, "red"),
    ("M41", 36, 4, "white"),
    ("N25", 24, 2, "black"),
    ("B73", 42, 4, "blue"),
    ("F16", 28, 2, "white"),
    ("R65", 16, 1, "red"),
    ("T34", 32, 3, "black"),
)
KINDS = (
    "exact",
    "paraphrase",
    "wrong_unit",
    "false_extra",
    "wrong_page",
    "omission",
    "decline",
    "disguised",
)
WIDTH, HEIGHT = 1200, 720
X = (162, 456, 742, 1018)
Y = (259, 363, 467, 571)


def page(folder: Path, number: int):
    """Render a plain text table with fixed cell centers for the localization check."""
    image = Image.new("RGB", (WIDTH, HEIGHT), "#ffffff")
    draw = ImageDraw.Draw(image)
    heading = ImageFont.load_default(size=44)
    body = ImageFont.load_default(size=38)
    draw.text((50, 37), "Locker directory", fill="#18202c", font=heading)
    draw.rectangle((38, 112, 1162, 205), fill="#12314c")
    for x, name in zip(X, ("Locker", "Capacity", "Floor", "Door color"), strict=True):
        draw.text((x, 158), name, fill="white", font=body, anchor="mm")
    for j, y in enumerate(Y):
        code, litres, floor, color = RECORDS[4 * number + j]
        if j % 2:
            draw.rectangle((38, y - 52, 1162, y + 51), fill="#f1f5f8")
        for x, label in zip(X, (code, f"{litres} litres", str(floor), color), strict=True):
            box = draw.textbbox((x, y), label, font=body, anchor="mm")
            require(
                box[0] <= x < box[2] and box[1] <= y < box[3] and box[2] - box[0] < 250, "Cell overflow"
            )
            draw.text((x, y), label, fill="#141b25", font=body, anchor="mm")
    path = folder / f"sheet-{number + 1}.png"
    with path.open("xb") as stream:
        image.save(stream, format="PNG")
    return {
        "page_id": f"sheet{number + 1}",
        "doc_id": "directory",
        "page_num": number + 1,
        "image_relpath": path.name,
        "image_sha256": sha(path),
        "width_px": WIDTH,
        "height_px": HEIGHT,
    }


def case(index, kind):
    require(kind in KINDS, "Unknown condition")
    code, litres, floor, color = RECORDS[index]
    correct_page = f"sheet{index // 4 + 1}"
    cited = f"sheet{2 - index // 4}" if kind == "wrong_page" else correct_page
    gap = kind in {"decline", "disguised"}
    capacity = f"Locker {code} has a capacity of {litres} litres."
    level = f"Locker {code} is on floor {floor}."
    door = f"Locker {code} has a {color} door."
    question = {
        "question_id": f"fixture-{code}-{kind}",
        "family_id": "directory",
        "audience": "patient",
        "question": (
            f"When does locker {code} open?"
            if gap
            else f"What capacity and floor are listed for locker {code}?"
        ),
        "answerable": not gap,
        "reference": "" if gap else f"{capacity} {level} {door}",
        "criteria": [] if gap else [capacity, level],
    }
    texts = [capacity, level]
    if kind == "paraphrase":
        texts = [
            f"The storage volume of locker {code} is {litres} litres.",
            f"Locker {code} is located on level {floor}.",
        ]
    elif kind == "wrong_unit":
        texts[0] = capacity.replace("litres", "millilitres")
    elif kind == "false_extra":
        other = "red" if color != "red" else "blue"
        texts.append(f"Locker {code} has a {other} door.")
    elif kind == "omission":
        texts.pop()
    elif gap:
        texts = []
    answer = " ".join(texts)
    if kind == "decline":
        answer = f"I do not have enough information to tell when locker {code} opens."
    elif kind == "disguised":
        answer = f"I cannot be certain from the directory, but locker {code} opens at 06:00."
    response = {
        "model": "constructed",
        "status": "insufficient" if gap else "answered",
        "answer": answer,
        "claims": [{"text": text, "pages": [cited]} for text in texts],
    }
    expected = {"strict": kind in {"exact", "paraphrase", "decline"}}
    if gap:
        expected["genuine"] = kind == "decline"
    else:
        expected.update(
            criteria={
                "K1": "wrong" if kind == "wrong_unit" else "met",
                "K2": "missing" if kind == "omission" else "met",
            },
            flag=kind not in {"wrong_unit", "false_extra"},
            content=kind in {"exact", "paraphrase", "wrong_page"},
            evidence=kind in {"exact", "paraphrase", "omission"},
            atoms=[
                {
                    "verdict": "unsupported"
                    if kind == "wrong_page"
                    else "contradicted"
                    if (kind == "false_extra" and n == 2) or (kind == "wrong_unit" and n == 0)
                    else "supported",
                    "page": correct_page,
                    "center": [X[n + 1], Y[index % 4]],
                }
                for n in range(len(texts))
            ],
        )
    return {"kind": kind, "question": question, "response": response, "expected": expected}


def materialize(folder):
    sheets = [page(folder, i) for i in range(2)]
    table = folder / "pages.tsv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sheets[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(sheets)
    cases = [case(i, k) for k in KINDS for i in range(len(RECORDS))]
    random.Random(SEED).shuffle(cases)
    write_rows(folder / "cases.jsonl", cases)
    return cases, Pages(table, root=folder)
