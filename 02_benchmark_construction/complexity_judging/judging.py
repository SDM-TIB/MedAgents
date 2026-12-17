"""Replay the released question selection or run a separate paid experiment."""

import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "models.json").read_text())
PROMPT = (ROOT / "prompt.txt").read_text()
EXAMPLES = json.loads((ROOT / "inputs/examples.json").read_text())
MODELS = CONFIG["models"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def inputs():
    """Only expert BRINK wordings can serve as demonstrations."""
    rows = lines(ROOT / "inputs/testset.jsonl")
    require(
        len(rows) == len({r["question_id"] for r in rows}) == 112, "Roster mismatch"
    )
    require([r["number"] for r in rows] == list(range(1, 113)), "Order changed")
    pairs = Counter((r["seed_id"], r["audience"]) for r in rows)
    require(
        all(pairs[s, a] == 1 for s, _ in pairs for a in ["expert", "patient"]),
        "Incomplete pair",
    )
    demos = {
        (r["seed_id"], r["question"])
        for r in rows
        if r["origin"] == "brink" and r["audience"] == "expert"
    }
    require(
        len(demos) == 31 and demos == {(e["seed"], e["question"]) for e in EXAMPLES},
        "Example mismatch",
    )
    require(
        Counter(e["label"] for e in EXAMPLES) == {"complex": 20, "simple": 11},
        "Label mismatch",
    )
    require(len(set(MODELS)) == len(MODELS) == 3, "Three different models required")
    require(
        PROMPT
        == (ROOT / ".agents/skills/predict-review-selection/SKILL.md").read_text(),
        "Skill and prompt differ",
    )
    return rows


def request(row, model):
    """Build the exact request. No target identifiers, gold or provenance go to judges."""
    shots = [{"question": e["question"], "label": e["label"]} for e in EXAMPLES]
    require(
        row["origin"] != "brink"
        and row["seed_id"] not in {e["seed"] for e in EXAMPLES},
        "BRINK target",
    )
    require(row["question"] not in {e["question"] for e in EXAMPLES}, "Example overlap")
    payload = {"examples": shots, "target": row["question"]}
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "max_tokens": CONFIG["max_tokens"],
        "response_format": {"type": "json_object"},
        "provider": {"require_parameters": True},
    }
    if model in CONFIG["temperature_unsupported"]:
        body["max_tokens"] = CONFIG["haiku_tokens"]
    else:
        body["temperature"] = CONFIG["temperature"]
    return body


def digest(body):
    return hashlib.sha256(
        json.dumps(
            body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def validate(v):
    require(
        v["label"] in ("simple", "complex") and v["confidence"] in ("low", "high"),
        "Invalid label or confidence",
    )
    require(isinstance(v["reason"], str) and v["reason"].strip(), "Missing rationale")


def live(targets, folder):
    """Explicit opt-in only. Keep successful records when a later call fails."""
    import requests

    key = os.environ["OPENROUTER_API_KEY"]
    folder.mkdir()
    tasks = [(j, r) for j in range(3) for r in targets]
    random.Random(CONFIG["seed_order"]).shuffle(tasks)
    for j, r in tasks:
        body = request(r, MODELS[j])
        for attempt in range(CONFIG["attempts"]):
            t = time.monotonic()
            utc = datetime.now(UTC).isoformat()
            try:
                reply = requests.post(
                    CONFIG["endpoint"],
                    headers={"Authorization": "Bearer " + key},
                    json=body,
                    timeout=(10, 80),
                )
                reply.raise_for_status()
                result = reply.json()
                c = result["choices"][0]
                require(
                    c["finish_reason"] == "stop" and result["model"] == MODELS[j],
                    "Unexpected response",
                )
                v = json.loads(c["message"]["content"])
                require(
                    set(v) == {"label", "confidence", "reason"}, "Invalid vote fields"
                )
                validate(v)
                usage = result["usage"]
                record = dict(
                    question_id=r["question_id"],
                    model=result["model"],
                    request_sha256=digest(body),
                    **v,
                    utc=utc,
                    seconds=round(time.monotonic() - t, 3),
                    cost_usd=usage.get("cost"),
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"],
                )
                break
            except (
                requests.RequestException,
                KeyError,
                IndexError,
                ValueError,
                TypeError,
            ) as err:
                with (folder / "failures.jsonl").open("a") as log:
                    print(
                        json.dumps(
                            {
                                "id": r["question_id"],
                                "judge": j + 1,
                                "attempt": attempt + 1,
                                "error": type(err).__name__,
                            }
                        ),
                        file=log,
                    )
                if attempt + 1 == CONFIG["attempts"]:
                    raise RuntimeError("Incomplete panel. No vote imputed.") from None
                time.sleep(2**attempt)
        with (folder / f"judge_{j + 1}.jsonl").open("a") as f:
            print(json.dumps(record, ensure_ascii=False), file=f)


def evaluate(rows, folder):
    """Bind all 150 labels to the exact input before computing a majority."""
    targets = {r["question_id"]: r for r in rows if r["origin"] != "brink"}
    require(len(targets) == 50, "Unexpected target count")
    votes = {}
    for j, model in enumerate(MODELS, 1):
        path = folder / f"judge_{j}.jsonl"
        records = lines(path)
        require(
            len(records) == 50 and {v["question_id"] for v in records} == set(targets),
            "Missing or duplicate votes",
        )
        for line, v in enumerate(records, 1):
            qid = v["question_id"]
            validate(v)
            require(
                v["model"] == model
                and v["request_sha256"] == digest(request(targets[qid], model)),
                "Request mismatch",
            )
            votes[qid, j] = dict(**v, file=path.name, line=line)
    examples = {e["seed"]: e for e in EXAMPLES}
    results = []
    for r in rows:
        qid = r["question_id"]
        demo = r["origin"] == "brink" and r["audience"] == "expert"
        role = (
            "Prediction"
            if qid in targets
            else ("Example" if demo else "Paired wording")
        )
        panel = [votes[qid, j] for j in (1, 2, 3)] if qid in targets else []
        count = sum(v["label"] == "complex" for v in panel)
        label = ("Hard" if count >= 2 else "Not hard") if panel else ""
        exemplar = (
            ("Hard" if examples[r["seed_id"]]["label"] == "complex" else "Not hard")
            if demo
            else ""
        )
        method = {
            "brink": "BRINK",
            "kg_figure": "Figure",
            "gap": "Evidence gap",
            "kg_multihop": "Two statements",
        }[r["origin"]]
        results.append(
            dict(
                number=r["number"],
                method=method,
                audience=r["audience"],
                role=role,
                prediction=label,
                hard_votes=count if panel else None,
                example_label=exemplar,
                question=r["question"],
                gold=r["reference"] or "[insufficient evidence]",
                **{
                    f"judge_{j}": ("Hard" if v["label"] == "complex" else "Not hard")
                    for j, v in enumerate(panel, 1)
                },
                question_id=qid,
                seed_id=r["seed_id"],
                task=r["task_type"],
                hops=r["hops_declared"],
                family=r["family_id"],
                origin=r["origin"],
                derivation=r["derived"],
                verbalizer=r["verbalizer"],
                pages=" | ".join(r["pages"]),
                statements=" | ".join(r["statement_ids"]),
            )
        )
    return results, votes


def export(rows, votes, out):
    predictions = [r for r in rows if r["role"] == "Prediction"]
    hard = [r for r in predictions if r["prediction"] == "Hard"]
    examples = [r for r in rows if r["role"] == "Example"]
    traces = [
        dict(number=r["number"], judge=j, **votes[r["question_id"], j])
        for r in predictions
        for j in (1, 2, 3)
    ]

    def totals(group):
        return {
            "total": len(group),
            "hard": sum(r["prediction"] == "Hard" for r in group),
            "unanimous": sum(r["hard_votes"] in (0, 3) for r in group),
        }

    summary = dict(
        **totals(predictions),
        by_method={
            m: totals([r for r in predictions if r["method"] == m])
            for m in sorted({r["method"] for r in predictions})
        },
        by_audience={
            a: totals([r for r in predictions if r["audience"] == a])
            for a in ("expert", "patient")
        },
        model_order=MODELS,
        reported_cost_usd=sum(v["cost_usd"] or 0 for v in traces),
        costs_missing=sum(v["cost_usd"] is None for v in traces),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    fields = list(predictions[0])
    for name, group in [("all_112", rows), ("hard", hard)]:
        with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(group)
    book = Workbook()
    book.remove(book.active)

    def sheet(title, items, fields):
        ws = book.create_sheet(title)
        ws.append([s.replace("_", " ").title() for s in fields])
        for x in items:
            ws.append([x.get(k) for k in fields])
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = False
        for i, k in enumerate(fields, 1):
            ws.column_dimensions[get_column_letter(i)].width = (
                64
                if k
                in (
                    "reason",
                    "gold",
                    "question",
                    "pages",
                    "statements",
                    "request_sha256",
                )
                else 33
                if k
                in ("model", "question_id", "family", "verbalizer", "utc", "derivation")
                else 18
            )
        for i, row in enumerate(ws.rows, 1):
            ws.row_dimensions[i].height = 30 if i == 1 else 145
            for c in row:
                if c.data_type == "f":
                    c.data_type = "s"
                color = (
                    "183956"
                    if i == 1
                    else "FFE6BC"
                    if c.value == "Hard"
                    else "CDEFE7"
                    if c.value == "Not hard"
                    else "F3F7FB"
                    if i % 2 == 0
                    else "FFFFFF"
                )
                c.fill = PatternFill("solid", fgColor=color)
                c.font = Font(
                    name="Calibri",
                    size=11,
                    color="FFFFFF" if i == 1 else "183956",
                    bold=i == 1,
                )
                c.alignment = Alignment(wrap_text=True, vertical="center")
        return ws

    sheet("Votes", traces, list(traces[0]))
    trace_pos = {(t["question_id"], t["judge"]): i for i, t in enumerate(traces, 2)}
    for title, items in [
        ("All 112", rows),
        ("Predictions", predictions),
        ("Hard", hard),
        ("Examples", examples),
    ]:
        ws = sheet(title, items, fields)
        for i, r in enumerate(items, 2):
            if r["role"] == "Prediction":
                for j in (1, 2, 3):
                    cell = ws.cell(i, fields.index(f"judge_{j}") + 1)
                    cell.hyperlink = Hyperlink(
                        ref=cell.coordinate,
                        location="Votes!A" + str(trace_pos[r["question_id"], j]),
                    )
    book.move_sheet("Votes", offset=4)
    book.active = 0

    def safe(data):
        return json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")

    html = (
        (ROOT / "view.html")
        .read_text()
        .replace("__ROWS__", safe(rows))
        .replace("__VOTES__", safe(traces))
    )
    (out / "index.html").write_text(html)
    book.save(out / "testset_judging.xlsx")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for results"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send 150 paid requests instead of reading saved votes",
    )
    args = parser.parse_args()
    roster = inputs()
    args.out.mkdir(parents=True, exist_ok=False)
    folder = ROOT / "traces"
    if args.live:
        folder = args.out / "traces"
        live([r for r in roster if r["origin"] != "brink"], folder)
    export(*evaluate(roster, folder), args.out)
