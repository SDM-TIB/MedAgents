"""Offline evaluation. The ranking stage has no access to difficulty or evidence."""

import argparse
import csv
import gzip
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IN = Path(os.environ.get("RANKINGS", ROOT / "inputs"))
JUDGE = ROOT.parents[1] / "02_benchmark_construction/complexity_judging"
METHODS = {
    "late_image": "Page image · late",
    "late_page": "Page text · late",
    "rrf+bm25_context+late_page": "BM25 context + page text · late",
    "rrf+bm25_context+dense_crop+late_page": "BM25 context + crop · dense + text · late",
    "dense_image": "Page image · dense",
    "dense_page": "Page text · dense",
    "bm25_context": "BM25 · contextual chunks",
    "frozen+umls": "Page image · late + UMLS",
    "frozen+editor": "Page image · late + BM25 editor text",
    "frozen+lettering": "Page image · late + BM25 lettering",
    "rrf+dense_crop+late_page": "Crop · dense + page text · late",
    "dense_crop": "Figure crop · dense",
}
CHANNELS = [
    "late_image",
    "late_page",
    "dense_image",
    "dense_page",
    "dense_crop",
    "bm25_context",
    "umls",
    "editor",
    "lettering",
]
METRICS = ["recall_1", "recall_3", "recall_10", "mrr"]


def roster():
    questions = list(
        map(json.loads, (JUDGE / "inputs/testset.jsonl").read_text().splitlines())
    )
    with (JUDGE / "outputs/all_112.csv").open(encoding="utf-8-sig") as f:
        labels = list(csv.DictReader(f))
    by_id = {r["question_id"]: r for r in labels}
    examples = {r["seed_id"]: r["example_label"] for r in labels if r["example_label"]}
    assert (
        len(questions)
        == len(labels)
        == len(by_id)
        == len({q["question_id"] for q in questions})
        == 112
    )
    assert Counter(examples.values()) == {"Hard": 20, "Not hard": 11}
    for q in questions:
        r = by_id[q["question_id"]]
        assert all(q[k] == r[k] for k in ["seed_id", "audience", "question"])
        assert bool(q["pages"]) == q["answerable"]
        if r["method"] == "BRINK":
            source = "expert selection" if q["audience"] == "expert" else "paired seed"
            label = examples[q["seed_id"]]
        else:
            source = "majority vote"
            label = r["prediction"]
        assert label in ["Hard", "Not hard"]
        q.update(label=label, label_source=source, category=r["method"])
    assert Counter(q["label"] for q in questions if q["answerable"]) == {
        "Hard": 65,
        "Not hard": 27,
    }
    return questions


def combine(lists):
    """Unweighted RRF over complete rankings. A missing image contributes zero."""
    votes = defaultdict(list)
    representatives = {}
    for ranking in lists:
        for i, (sha, page, _) in enumerate(ranking, 1):
            votes[sha].append(1 / (60 + i))
            representatives[sha] = min((i, page), representatives.get(sha, (i, page)))
    return sorted(
        ((s, representatives[s][1], math.fsum(v)) for s, v in votes.items()),
        key=lambda x: (-x[2], x[0]),
    )


def rankings(channels):
    for method in METHODS:
        names = method.replace("frozen+", "rrf+late_image+").split("+")
        yield (
            method,
            combine([channels[k] for k in names[1:]])
            if names[0] == "rrf"
            else channels[method],
        )


def measure(ranking, gold):
    positions = {sha: i for i, (sha, _, _) in enumerate(ranking, 1)}
    assert len(positions) == len(ranking)
    ranks = [positions.get(s) for s in sorted(gold)]
    found = [x for x in ranks if x]
    first = min(found, default=None)
    values = (
        [sum(x <= k for x in found) / len(gold) for k in (1, 3, 10)]
        + [1 / first if first else 0]
        if gold
        else [None] * 4
    )
    return dict(
        pages_ranked=len(ranking),
        gold_count=len(gold),
        gold_ranks=json.dumps(ranks),
        first_gold_rank=first,
        **dict(zip(METRICS, values)),
    )


def evaluate(out):
    pages = dict(csv.reader((IN / "pages.tsv").open(), delimiter="\t"))
    questions = roster()
    with ExitStack() as stack:
        streams = {
            k: stack.enter_context(gzip.open(IN / (k + ".jsonl.gz"), "rt"))
            for k in CHANNELS
        }
        top = stack.enter_context((out / "top10.csv").open("x", newline=""))
        writer = csv.writer(top, lineterminator="\n")
        writer.writerow(
            [
                "number",
                "question_id",
                "method",
                "rank",
                "page_id",
                "image_sha256",
                "score",
                "gold",
            ]
        )
        for q in questions:
            qid = q["question_id"]
            channels = {}
            for name, f in streams.items():
                key, data = json.loads(next(f))
                assert key == qid
                hits = [(pages[p], p, v) for p, v in data]
                assert len(hits) == len({h[0] for h in hits}) and all(
                    math.isfinite(v) for _, _, v in hits
                )
                assert hits == sorted(hits, key=lambda h: (-h[2], h[0]))
                if name in ["late_image", "dense_image"]:
                    assert len(hits) == 2392
                if name in ["late_page", "dense_page"]:
                    assert len(hits) == 2389
                if name == "dense_crop":
                    assert len(hits) == 477
                channels[name] = hits
            gold = {pages[p] for p in q["pages"]}
            for method, ranking in rankings(channels):
                for i, (sha, page, score) in enumerate(ranking[:10], 1):
                    writer.writerow(
                        [
                            q["number"],
                            qid,
                            method,
                            i,
                            page,
                            sha,
                            score,
                            int(sha in gold) if gold else "",
                        ]
                    )
                yield (
                    {
                        k: q[k]
                        for k in [
                            "number",
                            "question_id",
                            "seed_id",
                            "family_id",
                            "audience",
                            "category",
                            "label",
                            "label_source",
                            "answerable",
                        ]
                    }
                    | dict(method=method, gold_images=" ".join(sorted(gold)))
                    | measure(ranking, gold)
                )
        assert not any(f.readline() for f in streams.values())


def summarize(data):
    for method in METHODS:
        subset = [r for r in data if r["method"] == method and r["answerable"]]
        for view in ["all_wordings", "direct_only"]:
            for label in ["Hard", "Not hard", "All"]:
                group = [
                    r
                    for r in subset
                    if (label == "All" or r["label"] == label)
                    and (view == "all_wordings" or r["label_source"] != "paired seed")
                ]
                yield dict(
                    method=method,
                    view=view,
                    label=label,
                    n=len(group),
                    seeds=len({r["seed_id"] for r in group}),
                    families=len({r["family_id"] for r in group}),
                    **{m: statistics.mean(r[m] for r in group) for m in METRICS},
                )


def write(path, records):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    data = list(evaluate(out))
    assert len(data) == 1344
    write(out / "per_question.csv", data)
    write(out / "scores.csv", list(summarize(data)))
