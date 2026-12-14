"""Check the frozen development ranking against the delivered live top ten.

No additional searches or models. All four fixed-input arms must be accounted
for by the selected live log. Never consult a held-out question or relevance key.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from eval.core import ROOT, read, require, sha
from infra import delivery_audit as delivery
from infra import record
from infra.study_design import location
from retrieval.records import LOCK, lock_hashes, rows, verify

ARMS = {"astra_s1", "astra_s2", "open_s1", "open_s2"}


def coverage(gold, rankings, k):
    require(gold.keys() == rankings.keys(), "Incomplete ranking set")
    scores = {}
    for qid, targets in gold.items():
        hits = {x["image_sha256"] for x in rankings[qid][:k]}
        require(len(hits) == k, "Missing or repeated hit")
        if targets:
            scores[qid] = len(hits & targets) / len(targets)
    require(scores, "Missing positive development questions")
    return scores


def compare(gold, stored, live, k):
    a = coverage(gold, stored, k)
    b = coverage(gold, live, k)
    orders = Counter()
    for qid in gold:
        left, right = ([x["page_id"] for x in r[qid][:k]] for r in (stored, live))
        orders["identical" if left == right else "reordered" if set(left) == set(right) else "changed"] += 1
    return {
        "n": len(gold),
        "orders": dict(orders),
        "answerable": len(a),
        "stored_mean_recall": math.fsum(a.values()) / len(a),
        "live_mean_recall": math.fsum(b.values()) / len(b),
        "stored_complete": sum(v == 1 for v in a.values()),
        "live_complete": sum(v == 1 for v in b.values()),
        "recall_increased": sum(a[qid] < b[qid] for qid in a),
        "recall_decreased": sum(a[qid] > b[qid] for qid in a),
    }


def observed(log, by_query):
    visits = Counter()
    selected = {}
    for item in log:
        qid = by_query.get(item["query_sha256"])
        if qid is None:
            continue
        require(
            item["k"] == 10 and [v["rank"] for v in item["results"]] == list(range(1, 11)),
            "Unexpected top ten",
        )
        visits[qid] += 1
        require(
            selected.setdefault(qid, item["results"]) == item["results"], "Unequal live rankings or scores"
        )
    require(
        visits == Counter({qid: len(ARMS) for qid in by_query.values()}), "Missing fixed retrieval request"
    )
    return selected


def audit(live):
    live = (ROOT / live).resolve(strict=True)
    require(live.parent == ROOT / "runs" and "-retrieval-live-" in live.name, "Unexpected log path")
    meta = read(live / "manifest.json")
    require(meta["run_id"] == live.name and meta["abort"] is None, "Incomplete live search")
    for filename in ("searches.jsonl", "intent.json"):
        verify(live / filename, meta["outputs_sha256"][filename])
    design = location("dev") / "design.json"
    plan = read(design)
    freeze = ROOT / "retrieval/FROZEN.yaml"
    verify(freeze, plan["locks"]["retrieval"])
    verify(ROOT / LOCK, plan["locks"]["benchmark"])
    frozen = read(freeze)
    require(
        frozen["selected"] == "late_image"
        and meta["parameters"]["channels"] == frozen["channels"]
        and meta["inputs_sha256"][frozen["index"] + "/index.json"] == frozen["index_sha256"],
        "Unexpected live index",
    )
    inputs = [
        Path(__file__),
        Path(delivery.__file__),
        design,
        freeze,
        ROOT / LOCK,
        live / "manifest.json",
        live / "intent.json",
        live / "searches.jsonl",
    ]
    reference = delivery.load_reference(frozen, inputs)
    queries = {q: qid for qid, (q, _) in reference.items()}
    require(len(queries) == len(reference), "Duplicate development query")
    actual = observed(rows(live / "searches.jsonl"), queries)
    lock = lock_hashes(ROOT / LOCK)
    for name in ("benchmark/dev.jsonl", "corpus/pages.tsv"):
        verify(ROOT / name, lock[name])
        inputs.append(ROOT / name)
    gold = {
        q["question_id"]: {x["image_sha256"] for x in q["evidence"]}
        for q in rows(ROOT / "benchmark/dev.jsonl")
    }
    with (ROOT / "corpus/pages.tsv").open(encoding="utf-8-sig", newline="") as stream:
        pages = {r["page_id"]: r["image_sha256"] for r in csv.DictReader(stream, delimiter="\t")}
    source = ROOT / "runs" / frozen["run_id"] / "responses.jsonl"
    stored = {r["question_id"]: r["hits"] for r in rows(source) if r["method"] == frozen["selected"]}
    for key in ARMS:
        arm = plan["arms"][key]
        pair = delivery.files(arm, plan["locks"]["retrieval"], plan["question_sha256"])
        inputs.extend(pair)
        ranks, report = delivery.collect(arm, *pair, pages, defaultdict(list))
        require(
            not report["issues"]
            and ranks.keys() == actual.keys()
            and all(
                ranks[qid] == (reference[qid][0], tuple(v["page_id"] for v in entries))
                for qid, entries in actual.items()
            ),
            "Log differs from delivered hits",
        )
    differences = []
    for qid, items in actual.items():
        previous = {x["image_sha256"]: x["score"] for x in stored[qid]}
        for hit in items:
            image = hit["image_sha256"]
            require(pages[hit["page_id"]] == image, "Bad live image digest")
            if image in previous:
                differences.append(abs(hit["score"] - previous[image]))
    worker = ROOT / frozen["index"] / "gpu/late-image/manifest.json"
    require(sha(worker) == frozen["gpu"]["late-image"]["manifest"], "Unmatched GPU manifest")
    inputs.append(worker)
    with record.run(
        "dev-alignment", inputs, {"phase": "dev", "selection": False, "arms": sorted(ARMS)}
    ) as out:
        record.write(
            out / "summary.json",
            {
                "stored_device": read(worker)["hardware"]["gpu_name"],
                "live_device": read(live / "intent.json")["gpu"],
                "shared_hits": len(differences),
                "max_absolute_difference": max(differences),
                "median_absolute_difference": median(differences),
                "top3": compare(gold, stored, actual, 3),
                "top10": compare(gold, stored, actual, 10),
            },
        )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live", type=Path)
    audit(parser.parse_args().live)
