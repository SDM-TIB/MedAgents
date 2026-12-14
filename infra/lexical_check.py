"""Cross-check P2 BM25 using document-at-a-time scoring on development data.

The reference uses the P2 tokenizer and input checks but has no dependency on
the production index, ranking, or metric implementation. It never selects a
retriever. After the primary run, compare the exact question records.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from math import log1p
from pathlib import Path

from retrieval.channels.bm25 import tokens
from retrieval.metrics import LEXICAL
from retrieval.pipeline import _check_run, _load
from retrieval.records import ROOT, checked_dir, digest, inputs, read, require, rows, run, write, write_rows

SLICES = ("all", "text", "figure")


def rank(documents, queries, items):
    """Keep lengths of entire units, but count terms only in the query vocabulary."""
    terms = {key: sorted(set(tokens(text))) for key, text in queries.items()}
    vocabulary = {word for words in terms.values() for word in words}
    units = []
    frequency = Counter()
    for key, text in documents.items():
        words = tokens(text)
        counter = Counter(word for word in words if word in vocabulary)
        frequency.update(counter.keys())
        units.append((key, len(words), counter))
    total = sum(size for _, size, _ in units)
    n = len(units)
    idf = {word: log1p((n - count + 0.5) / (count + 0.5)) for word, count in frequency.items()}
    weighted = []
    if total:
        for key, size, counts in units:
            norm = 1.2 * (1 - 0.75 + 0.75 * size / (total / n))
            scores = {word: idf[word] * tf * 2.2 / (tf + norm) for word, tf in counts.items()}
            entry = items[key]
            weighted.append((entry["image_sha256"], entry["page_id"], scores))
    for qid, words in terms.items():
        best = {}
        for image, page, scores in weighted:
            value = 0.0
            for word in words:
                value += scores.get(word, 0.0)
            if value and (image not in best or (-value, page) < best[image]):
                best[image] = (-value, page)
        yield (
            qid,
            [
                {"image_sha256": image, "page_id": page, "score": -negative}
                for negative, image, page in sorted((v, k, p) for k, (v, p) in best.items())
            ],
        )


def metrics(hits, gold):
    images = [row["image_sha256"] for row in hits]
    require(len(images) == len(set(images)), "Repeated image after lexical aggregation")
    result = {}
    for key in SLICES:
        required = sorted(getattr(gold, key))
        if not required:
            continue
        places = [images.index(x) + 1 if x in images else None for x in required]
        result[key] = {
            "gold": len(required),
            "ranks": places,
            "first": min((i for i in places if i is not None), default=None),
            **{f"r{k}": len(set(required).intersection(images[:k])) for k in (1, 3, 10)},
        }
    return result


def channel(index, method, queries, gold):
    items = read(index / "items.json")
    path = "text_en.jsonl" if method.startswith("bm25_en_") else "text.jsonl"
    unit = method.rsplit("_", 1)[-1]
    expected = {key for key, value in items.items() if value["unit"] == unit}
    documents = {}
    for row in rows(index / path):
        if row["id"] in expected:
            require(row["id"] not in documents, "Repeated unit")
            documents[row["id"]] = row["text"]
    require(documents.keys() == expected, "Missing unit")
    output = []
    for qid, hits in rank(documents, queries, items):
        output.append(
            {
                "method": method,
                "question_id": qid,
                "family_id": gold[qid].family,
                "n_ranked": len(hits),
                "hits": hits[:10],
                "metrics": metrics(hits, gold[qid]),
            }
        )
    return output


def summary(records):
    answerable = [r["metrics"]["all"] for r in records if "all" in r["metrics"]]
    require(answerable, "Missing answerable questions")
    recall = sum(Fraction(r["r10"], r["gold"]) for r in answerable) / len(answerable)
    return {
        "queries": len(records),
        "eligible": len(answerable),
        "recall_10": float(recall),
        "recall_10_exact": str(recall),
        "complete_10": sum(r["r10"] == r["gold"] for r in answerable),
    }


def compute(index, workers):
    index = checked_dir(ROOT, index, "build")
    source = inputs(ROOT)
    hashes = {"source": source, "index": digest(index / "index.json"), "checker": digest(Path(__file__))}
    params = {"index": index.name, "workers": workers, "channels": LEXICAL, "selection": False}
    with run(ROOT, "lexical-check", params, hashes) as folder:
        _, _, queries, gold, translations = _load(ROOT, index, source)
        require(not translations, "Reference assumes the registered English queries")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {m: pool.submit(channel, index, m, queries, gold) for m in LEXICAL}
            results = {m: future.result() for m, future in jobs.items()}
        write_rows(folder / "records.jsonl", (r for batch in results.values() for r in batch))
        write(folder / "summary.json", {m: summary(batch) for m, batch in results.items()})
        require(inputs(ROOT) == source, "Development inputs changed")
    return folder


def compare_records(reference, primary):
    records = {}
    for row in reference:
        key = (row["method"], row["question_id"])
        require(key[0] in LEXICAL and key not in records, "Unexpected lexical reference row")
        records[key] = row
    questions = {qid for _, qid in records}
    require(questions and len(records) == len(LEXICAL) * len(questions), "Incomplete reference")
    for row in primary:
        if row["method"] in LEXICAL:
            key = (row["method"], row["question_id"])
            require(records.pop(key, None) == row, "Lexical record mismatch")
    require(not records, "Primary run missing lexical rows")
    return len(questions) * len(LEXICAL)


def verify(reference, primary):
    reference, primary = [checked_dir(ROOT, p, "runs") for p in (reference, primary)]
    source = inputs(ROOT)
    hashes = {
        "source": source,
        "checker": digest(Path(__file__)),
        **{p.name: digest(p / "manifest.json") for p in (reference, primary)},
    }
    with run(ROOT, "lexical-verify", {"selection": False}, hashes) as folder:
        left = _check_run(reference, "lexical-check")["inputs_sha256"]
        right = _check_run(primary, "evaluate")["inputs_sha256"]
        require(
            left["index"] == right["index"] and left["source"] == right["source"] == source,
            "Input identity mismatch",
        )
        require(left["checker"] == hashes["checker"], "Checker changed")
        count = compare_records(rows(reference / "records.jsonl"), rows(primary / "responses.jsonl"))
        write(folder / "match.json", {"identical_records": count, "channels": len(LEXICAL)})
    return folder


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_subparsers(dest="action", required=True)
    first = mode.add_parser("compute")
    first.add_argument("--index", type=Path, required=True)
    first.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    second = mode.add_parser("verify")
    second.add_argument("--reference", type=Path, required=True)
    second.add_argument("--primary", type=Path, required=True)
    args = vars(cli.parse_args())
    fn = compute if args.pop("action") == "compute" else verify
    print(fn(**args).relative_to(ROOT))


if __name__ == "__main__":
    main()
