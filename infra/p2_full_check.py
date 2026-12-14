"""Audit every neural and fusion ranking, including mixed fusions, on development data.

The standalone ranking checker only needs hashes and raw scores. This extension
also reads the verified, private development and document exports for the BM25
constituents of the proposed fusions. It runs neither an encoder nor a selection.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from infra import lexical_check, p2_ranking_check
from retrieval.pipeline import _check_run, _load
from retrieval.records import DEV, ROOT, checked_dir, digest, inputs, require, rows, run, write


def lexical_lists(index, names, items, queries):
    result = {}
    for method in sorted(names):
        require(method in p2_ranking_check.BM25, "Unknown lexical channel")
        path = "text_en.jsonl" if method.startswith("bm25_en_") else "text.jsonl"
        unit = method.rsplit("_", 1)[-1]
        keys = {k for k, item in items.items() if item["unit"] == unit}
        documents = {}
        for record in rows(index / path):
            key = record["id"]
            if key in keys:
                require(key not in documents, "Repeated unit in lexical channel")
                documents[key] = record["text"]
        require(documents.keys() == keys, "Missing lexical unit")
        result[method] = {
            qid: [(-h["score"], h["image_sha256"], h["page_id"]) for h in hits]
            for qid, hits in lexical_check.rank(documents, queries, items)
        }
    return result


def audit(index, primary):
    index = checked_dir(ROOT, index, "build")
    primary = checked_dir(ROOT, primary, "runs")
    source = inputs(ROOT)
    evaluated = _check_run(primary, "evaluate")
    require(evaluated["inputs_sha256"]["source"] == source, "Evaluation inputs differ")
    require(evaluated["inputs_sha256"]["index"] == digest(index / "index.json"), "Index mismatch")
    _, items, queries, _, translations = _load(ROOT, index, source)
    require(not translations, "This audit uses the English development export")
    methods = {row["method"] for row in rows(primary / "responses.jsonl")}
    singles = set(p2_ranking_check.NEURAL + p2_ranking_check.BM25)
    require(singles <= methods, "Isolated channels missing")
    fusions = methods - singles
    parts = {method: p2_ranking_check.components(method) for method in fusions}
    require(len(parts) <= 3 and all(parts.values()), "Unexpected fusion")
    lexical = {c for group in parts.values() for c in group if c in p2_ranking_check.BM25}
    hashes = {
        "source": source,
        "index": digest(index / "index.json"),
        "evaluation": digest(primary / "manifest.json"),
        "checkers": {
            p.name: digest(p)
            for p in (Path(__file__), Path(lexical_check.__file__), Path(p2_ranking_check.__file__))
        },
    }
    parameters = {"index": index.name, "evaluation": primary.name, "selection": False, "fusions": parts}
    with run(ROOT, "ranking-audit", parameters, hashes) as out:
        extra = lexical_lists(index, lexical, items, queries)
        findings = p2_ranking_check.check(index, primary, ROOT / DEV, lexical=extra)
        write(out / "report.json", findings)
        require(
            findings["verdict"] == "agreement" and not findings["skipped_fusions"], "Incomplete agreement"
        )
        channels = findings["channels"]
        require(
            {row["method"] for row in channels} == set(p2_ranking_check.NEURAL) | fusions
            and all(row["identical"] == row["target_ranks"] == len(queries) for row in channels),
            "Missing reconstruction",
        )
        require(
            hashes["evaluation"] == digest(primary / "manifest.json") and source == inputs(ROOT),
            "Sources changed during audit",
        )
    return out


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    args = cli.parse_args()
    print(audit(args.index, args.run).relative_to(ROOT))
