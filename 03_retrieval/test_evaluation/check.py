"""Verify every visible hit, all denominators and summaries independently."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from evaluate import METHODS, combine, measure, roster

folder = Path(sys.argv[1])


def read(name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


questions = roster()
rows = read("per_question")
assert len(rows) == len({(r["number"], r["method"]) for r in rows}) == 112 * 12
hits = defaultdict(list)
for h in read("top10"):
    key = (h["number"], h["method"])
    assert int(h["rank"]) == len(hits[key]) + 1 <= 10
    hits[key].append(h)
for r in rows:
    q = questions[int(r["number"]) - 1]
    assert q["question_id"] == r["question_id"]
    gold = set(r["gold_images"].split())
    top = hits[r["number"], r["method"]]
    assert len(top) == min(int(r["pages_ranked"]), 10)
    assert len(top) == len({h["image_sha256"] for h in top})
    if not q["answerable"]:
        assert not gold and not r["mrr"] and not r["recall_10"]
        continue
    ranks = json.loads(r["gold_ranks"])
    assert len(ranks) == len(gold)
    found = [k for k in ranks if k]
    assert float(r["mrr"]) == (1 / min(found) if found else 0)
    for k in (1, 3, 10):
        assert len(gold.intersection(h["image_sha256"] for h in top[:k])) / len(
            gold
        ) == float(r[f"recall_{k}"])
    assert [int(h["rank"]) for h in top if h["image_sha256"] in gold] == sorted(
        v for v in found if v <= 10
    )
scores = read("scores")
assert len(scores) == 72
for s in scores:
    sub = [
        r
        for r in rows
        if r["method"] == s["method"]
        and r["mrr"]
        and s["label"] in ("All", r["label"])
        and (s["view"] == "all_wordings" or r["label_source"] != "paired seed")
    ]
    assert len(sub) == int(s["n"])
    for k in ["mrr", "recall_1", "recall_3", "recall_10"]:
        assert math.isclose(sum(float(r[k]) for r in sub) / len(sub), float(s[k]))
assert measure([("x", "a", 1)], {"x", "y"})["recall_10"] == 0.5
assert measure([], {"x"})["mrr"] == 0
assert combine([[("b", "p", 2)], [("a", "q", 3)]])[0][0] == "a"
assert set(METHODS) == {r["method"] for r in rows}
print(len(rows), "rankings validated,", len(scores), "summaries validated")
