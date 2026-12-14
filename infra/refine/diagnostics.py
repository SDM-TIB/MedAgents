"""Replay trace and string diagnostics in the working cohort without model calls."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median

from agent.harness import config, corpus
from eval import stats
from eval.core import ROOT, read, require, rows, write, write_rows
from infra.record import run, sha
from infra.refine import cohort, figure_labels, literal, observations, quantities, signals, trace_audit as traces

METHOD = ROOT / "protocols/P6-visual.md"
REPEATS = ("repeat_12_any", "repeat_12_all", "repeat_12_alternative", "repeat_12_terms", "repeat_20_terms")


def enrich(questions, responses, records, page, sources=None):
    if sources is None:
        sources = quantities.Sources()
    for row, answer in zip(records, responses, strict=True):
        q = questions[row["question_id"]]
        require(q["question_id"] == answer["question_id"], "Different question order")
        first = row.pop("initial_page_ids", [])
        if not q["answerable"]:
            continue
        claims = answer["claims"] if answer["status"] == "answered" else []
        row.update(
            task=q["task_type"],
            **literal.wording(q, claims),
            **literal.duplication(q, claims, page),
            **signals.inspect(q, claims, page),
        )
        quantities.enrich(q, claims, row["checks"], page, sources)
        row["direct_grade"] = (row["opening_grade"] or row["requested_grade"]) == "same"
        row["has_figure"] = any(hit.get("kind") == "figure" for hit in q["evidence"])
        if row["mode"] == "phrase":
            refs = {hit["page_id"] for hit in q["evidence"]}
            cited = {p for claim in claims for p in claim["pages"]}
            phrase = literal.ocr_tokens(q["reference"])
            for name, ids in (("reference", refs), ("cited", cited), ("top10", first)):
                row[name + "_ocr"] = any(
                    literal.contains(phrase, literal.ocr_tokens(source.content_md))
                    for pid in ids
                    if (source := page(pid)) is not None
                )
    return records


def collect(folder, arm, questions, scope="work"):
    files, records = observations.collect(folder, arm, questions, scope)
    meta = read(folder / "manifest.json")
    key = "build/corpus/corpus.sqlite"
    if key in meta["inputs_sha256"]:
        require(meta["inputs_sha256"][key] == sha(config.DEFAULT_CORPUS), "Different OCR database")
    source = traces.checked(folder, meta, f"{arm}-responses.jsonl")
    db = corpus.Corpus(config.DEFAULT_CORPUS)
    try:
        layers = quantities.Sources()
        data = enrich(questions, rows(source), records, lru_cache(maxsize=256)(db.get_page), layers)
        return [*files, *layers.files.values()], data
    finally:
        db.close()


def group(data):
    positive = [r for r in data if r["answerable"]]
    missing = [r for r in positive if r["missing_pages"]]
    typed = [r for r in positive if r["mode"] == "ordered_labels"]
    phrases = [r for r in positive if r["mode"] == "phrase"]
    counts = observations.summary(data)
    counts["signals"] = {**signals.summary(positive), **quantities.summary(positive)}

    def rate(rows, field):
        return [sum(r[field] for r in rows), len(rows)]

    counts.update(
        {
            "reference_not_parsed": sum(not r["reference_readable"] for r in positive),
            "literal": rate(positive, "literal"),
            "labels": rate(typed, "literal"),
            "direct_grade": rate(typed, "direct_grade"),
            "diagram_phrase": rate([r for r in phrases if r["has_figure"]], "literal"),
            "other_label_on_grade_questions": rate(typed, "other_label"),
            "phrase": rate(phrases, "literal"),
            **{name + "_ocr": rate(phrases, name + "_ocr") for name in ("reference", "cited", "top10")},
            "median_words_answerable": median([r["words"] for r in positive]) if positive else None,
            "cited_page_count": dict(Counter(r["cited_pages"] for r in positive)),
            "missed_reference": len(missing),
            **{k: rate(missing, k) for k in REPEATS},
        }
    )
    return counts


def summarize(data):
    return {
        "overall": group(data),
        **{
            field: {
                k: group([r for r in data if r.get(field) == k])
                for k in sorted({r[field] for r in data if field in r})
            }
            for field in ("audience", "task", "family_id")
        },
    }


def compare(baseline, candidate):
    deltas = observations.compare(baseline, candidate)
    pairs = stats.pair_rows(baseline, candidate)
    for field in ("literal", "other_label", "direct_grade"):
        deltas[field] = stats.paired(
            [
                (a, b)
                for a, b in pairs
                if a["answerable"] and (field == "literal" or a["mode"] == "ordered_labels")
            ],
            field=field,
        )
    return deltas


def software():
    return [
        Path(__file__),
        Path(literal.__file__),
        Path(signals.__file__),
        Path(figure_labels.__file__),
        Path(quantities.__file__),
        ROOT / "protocols/P6-quantities.md",
        ROOT / "protocols/P6-labels.md",
        ROOT / "protocols/P6-evidence.md",
        Path(observations.__file__),
        Path(stats.__file__),
        Path(cohort.__file__),
        Path(traces.__file__),
        Path(corpus.__file__),
        config.DEFAULT_CORPUS,
        cohort.DEV,
        traces.FROZEN,
        METHOD,
        observations.METHOD,
    ]


def measure(folder, arm, baseline=None, control=None):
    questions = cohort.working()
    inputs, data = collect(folder, arm, questions)
    params = {"source": folder.name, "arm": arm, "scope": "work"}
    require(not control or baseline, "Specify the baseline run")
    if baseline:
        ctrl = control or arm
        require(ctrl.split("_")[0] == arm.split("_")[0], "Different model arms")
        more, old = collect(baseline, ctrl, questions)
        inputs.extend(more)
        params.update(baseline=baseline.name, control=ctrl)
    with run("refine-diagnostics", [*inputs, *software()], params) as output:
        write_rows(output / "observations.jsonl", data)
        summary = summarize(data)
        write(output / "summary.json", summary)
        if baseline:
            write(output / "paired.json", compare(old, data))
        print(
            {
                k: summary["overall"][k]
                for k in (
                    "literal",
                    "labels",
                    "phrase",
                    "other_label_on_grade_questions",
                    "repeat_12_all",
                    "repeat_12_alternative",
                    "repeat_12_terms",
                )
            }
        )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("arm", choices=traces.ARMS)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--control", choices=traces.ARMS)
    args = parser.parse_args()
    measure(**vars(args))
