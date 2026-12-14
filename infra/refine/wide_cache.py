"""Read the full first-query ranks for the working roster from the sealed P2 scores."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

from eval.core import ROOT, read, require, rows, sha, write, write_rows
from infra import p2_ranking_check as check
from infra.record import run
from infra.refine import generate
from infra.refine.trace_audit import FROZEN
from infra.refine.wide_worker import CHANNEL, LIMIT
from retrieval.records import checked_dir, stamp

METHOD = ROOT / "protocols/P6-agent.md"


def prefix(old, new):
    a, b = [r[0] for r in old], [r[0] for r in new[: len(old)]]
    return "identical" if a == b else "reordered" if set(a) == set(b) else "different_set"


def reconstruct(questions):
    frozen = read(FROZEN)
    integrity = frozen.pop("integrity_sha256")
    require(stamp(frozen) == integrity and frozen["channels"] == [CHANNEL], "Different freeze")
    folder = checked_dir(ROOT, Path(frozen["index"]), "build")
    require(sha(folder / "index.json") == frozen["index_sha256"], "Different index")
    meta, items = check.load_items(folder)
    source = check.load_source(folder, "late-image", meta, items)
    locked = frozen["gpu"]["late-image"]
    require(
        not source["pending"]
        and source["rankings_sha256"] == locked["rankings"]
        and source["manifest_sha256"] == locked["manifest"],
        "Scores do not match the freeze",
    )
    public = folder / "queries.jsonl"
    require(sha(public) == meta["files"]["queries.jsonl"], "Different query collection")
    by_id = {q["id"]: q["text"] for q in rows(public)}
    results = {}
    for q in questions:
        qid, text = q["question_id"], q["question"]
        require(text == by_id[qid] and text not in results, "Unmatched or duplicate question")
        record = check.line_at(source["path"], source["offsets"][qid])
        require(record["query_id"] == qid, "Mismatched query")
        units = check.partition(record, source, items)[CHANNEL]
        ranked, _ = check.collapse(units)
        require(len(ranked) >= LIMIT, "Incomplete visual ranking")
        results[text] = [[page, -neg] for neg, _, page in ranked[:LIMIT]]
    return [
        FROZEN,
        folder / "index.json",
        folder / "items.json",
        public,
        source["path"],
        source["path"].with_name("manifest.json"),
        Path(check.__file__),
    ], results


def main():
    files, questions, online = generate.inputs()
    extra, rankings = reconstruct(questions)
    prefix_check = {
        q["question_id"]: prefix(online[q["question"]], rankings[q["question"]]) for q in questions
    }
    params = {"scope": "work", "channel": CHANNEL, "k": LIMIT, "source": "P2 batch rankings"}
    with run(
        "refine-wide-cache", [*files, *extra, Path(__file__), METHOD, Path(generate.__file__)], params
    ) as folder:
        write_rows(folder / "questions.jsonl", questions)
        write_rows(
            folder / "cache.jsonl", ({"query": text, "ranking": ranks} for text, ranks in rankings.items())
        )
        write(folder / "online_top10.json", prefix_check)
        print(Counter(prefix_check.values()))


if __name__ == "__main__":
    os.umask(0o077)
    main()
