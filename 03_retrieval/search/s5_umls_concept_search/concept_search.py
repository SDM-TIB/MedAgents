"""S2 · Slides 16–19 · UMLS concept search: rank page images by the concepts linked in the question.

Each distinct question CUI gives one vote per page image that carries it, weighted
log((N + 1)/(df + 0.5)) with N distinct images and df images carrying the CUI (protocol umls-dev.md).
Also fused with the full frozen ranking as one equal RRF vote (k = 60). Development data only;
the frozen baseline is replayed from the stored study artifacts, no model is called.
Run: python -m step2.s5_umls_concept_search.concept_search --queries runs/<…-concept-queries-…>
"""

from __future__ import annotations

import argparse
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from step2.s4_combined_search.frozen_search import _configuration
from step2.s4_combined_search.fusion import Hit, rrf
from step2.s4_combined_search.metrics import REPLICATES, SLICES, _summary, measure, paired, tsv
from step2.s4_combined_search.run_comparison import _check_run, _load
from step2.s4_combined_search.search_jobs import lexical_indices, lexical_rankings, neural_rankings
from step2.s5_umls_concept_search import link_questions as queries_job
from step2.shared.records import (
    DB,
    DEV,
    ROOT,
    checked_dir,
    digest,
    inputs,
    lock_hashes,
    read,
    require,
    rows,
    run,
    verify,
    write,
    write_rows,
)
from step2.shared.study_map import FROZEN, same_source

SIDE = "protocols/umls-dev.sha256"  # study lock of the concept protocol and software (archive names)
STUDY_NAME = {DEV: "benchmark/dev.jsonl"}
ARMS = ("frozen", "umls", "frozen+umls")


def postings(db):
    n = db.execute("select count(distinct image_sha256) from page").fetchone()[0]
    pairs = set(db.execute("select cui, image_sha256 from posting"))
    table = defaultdict(dict)
    for cui, sha, page in db.execute(
        "select cui,image_sha256,min(page_id) from links where cui is not null group by cui,image_sha256"
    ):
        require((cui, sha) in pairs, "Unconfirmed linked concept")
        pairs.remove((cui, sha))
        table[cui][sha] = page
    require(n > 0 and not pairs, "Incomplete concept index")
    return n, dict(table)


def rank(cuis, n, table):
    """One vote per distinct matched CUI per image, irrespective of posting flags."""
    totals = defaultdict(list)
    pages = {}
    for cui in sorted(set(cuis) - {None}):
        matched = table.get(cui, {})
        if matched:
            weight = math.log((n + 1) / (len(matched) + 0.5))
            for sha, page in matched.items():
                totals[sha].append(weight)
                pages[sha] = min(pages.get(sha, page), page)
    hits = [Hit(pages[s], s, math.fsum(totals[s])) for s in totals]
    return sorted(hits, key=lambda hit: (-hit.score, hit.image_sha256))


def checked_links(directory, index, queries, files):
    folder = (ROOT / directory).absolute()
    require(
        folder.resolve() == folder
        and folder.parent == ROOT / "runs"
        and re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-concept-queries-[a-f0-9]{10}", folder.name),
        "Expected an original development linker run",
    )
    meta = read(folder / "manifest.json")
    params = meta["parameters"]
    require(
        meta["run_id"] == folder.name
        and not meta["abort"]
        and meta["seed"] == queries_job.SEED
        and params["scope"] == "development"
        and params["index"] == index.name
        and params["count"] == len(queries)
        and params["eligible_for_selection"] is False
        and params["device"] == "cuda"
        and params["precision"] == "bf16",
        "Incompatible development linking run",
    )
    recorded = meta["inputs_sha256"]
    study = "infra/concept_queries.py" in recorded
    if study:  # the study run: its software digests must equal the sealed study lock
        sealed = lock_hashes(ROOT / SIDE)
        require(all(recorded[n] == sealed[n] for n in queries_job.STUDY_SOFTWARE), "Unsealed linker software")
    else:
        for path in queries_job.SOFTWARE:
            verify(path, recorded[path.relative_to(ROOT).as_posix()])
    paths = [
        index / "index.json",
        index / "queries.jsonl",
        queries_job.EDITION / "SHA256SUMS",
        queries_job.EDITION / "index.json",
        queries_job.FIGURES,
        ROOT / DEV,
        ROOT / DB,
    ]
    for path in paths:
        name = path.relative_to(ROOT).as_posix()
        verify(path, recorded[STUDY_NAME.get(name, name) if study else name])
    outputs = meta["outputs_sha256"]
    require(
        {"requests.json", "detect.json", "unknown.json", "links.jsonl"} <= outputs.keys(),
        "Missing expected linker outputs",
    )
    for name, sha in outputs.items():
        path = folder / name
        require(path.resolve() == path and path.parent == folder, "Unexpected linker artifact")
        verify(path, sha)
    require(not read(folder / "unknown.json") or "search.json" in outputs, "Missing neighbor record")
    require("released.json" not in outputs or read(folder / "released.json")["verified"], "Unconfirmed release")
    require(read(folder / "requests.json") == queries_job.requests(queries), "Query projection changed")
    result = {}
    for i, (qid, row) in enumerate(zip(queries, rows(folder / "links.jsonl"), strict=True), 1):
        require(
            row["id"] == str(i)
            and row["index_sha256"] == files["index.sqlite"]
            and row["device"] == "cuda"
            and row["precision"] == "bf16"
            and row["cuis"] == sorted({m["cui"] for m in row["mentions"] if m["cui"]})
            and all(queries[qid][m["start"] : m["end"]] == m["text"] for m in row["mentions"]),
            "Unexpected concept assignment",
        )
        result[qid] = row
    return folder, result


def frozen_lists(index, frozen, evaluation, items, queries, translations, gold):
    neural, hashes = neural_rankings(index, items, queries)
    require(hashes == frozen["gpu"], "Different neural sources")
    channels = frozen["channels"]
    lexical = lexical_indices(index, items, channels)
    baseline = {}
    for row in rows(evaluation / "responses.jsonl"):
        if row["method"] == frozen["selected"]:
            require(row["question_id"] not in baseline, "Duplicate baseline query")
            baseline[row["question_id"]] = row
    require(set(baseline) == set(queries), "Missing baseline query")
    for qid, query in queries.items():
        ranks = lexical_rankings(lexical, items, query, translations.get(qid, query), channels)
        lists = [neural[c][qid] if c in neural else ranks[c] for c in channels]
        ranking = lists[0] if len(lists) == 1 else rrf(lists)
        original = baseline[qid]
        require(
            original["hits"] == [asdict(h) for h in ranking[:10]]
            and original["metrics"] == measure(ranking, gold[qid])
            and original["n_ranked"] == len(ranking),
            "Frozen development ranks did not reproduce",
        )
        yield qid, ranking


def evaluate(baselines, linked, gold, n, table):
    for qid, baseline in baselines:
        extra = rank(linked[qid]["cuis"], n, table)
        combined = rrf([baseline, extra])
        for method, hits in zip(ARMS, (baseline, extra, combined), strict=True):
            yield {
                "method": method,
                "question_id": qid,
                "family_id": gold[qid].family,
                "metrics": measure(hits, gold[qid]),
                "hits": [asdict(h) for h in hits[:10]],
                "n_ranked": len(hits),
            }


def coverage(linked, scores, gold, table):
    result = {}
    for label, subset in (
        ("all", list(gold)),
        ("answerable", [q for q, g in gold.items() if g.all]),
        ("gap", [q for q, g in gold.items() if not g.all]),
    ):
        mentions = [m for q in subset for m in linked[q]["mentions"]]
        result[label] = {
            "questions": len(subset),
            "with_mention": sum(bool(linked[q]["mentions"]) for q in subset),
            "with_cui": sum(bool(linked[q]["cuis"]) for q in subset),
            "with_posting": sum(any(c in table for c in linked[q]["cuis"]) for q in subset),
            "distinct_cuis": len({c for q in subset for c in linked[q]["cuis"]}),
            "mentions": len(mentions),
            "linked_mentions": sum(bool(m["cui"]) for m in mentions),
            "decisions": dict(Counter(m["reason"] for m in mentions)),
            "source": dict(Counter(m["source"] for m in mentions)),
        }
        if label == "answerable":
            for arm, metrics in scores.items():
                result[label][arm] = {
                    "any_target": sum(metrics[q]["all"]["first"] is not None for q in subset),
                    "any_target_10": sum(metrics[q]["all"]["r10"] > 0 for q in subset),
                }
    return result


def table_rows(scores, gold, selected):
    for arm in ARMS:
        for name in SLICES:
            summary = _summary(scores[arm], name, gold)
            if summary:
                delta = paired(scores[arm], scores["frozen"], name, gold)
                del delta["adjusted_low"]
                yield dict(method=arm, stratum=name, reference=selected, **summary, **delta)


def compare(directory):
    source = inputs(ROOT)
    index, _, frozen = _configuration(ROOT, worker=False)
    require(same_source(frozen["inputs_sha256"], source, ROOT), "Stale search")
    evaluation = checked_dir(ROOT, ROOT / "runs" / frozen["run_id"], "runs")
    verify(evaluation / "manifest.json", frozen["evaluation_manifest_sha256"])
    _check_run(evaluation, "evaluate")
    # Code is bound by inputs() through protocols/P2-repo.sha256; the protocol text by the study lock.
    verify(ROOT / queries_job.PROTOCOL, lock_hashes(ROOT / SIDE)[queries_job.PROTOCOL])
    files = queries_job.manifest(source)
    _, items, queries, gold, translations = _load(ROOT, index, source)
    folder, linked = checked_links(directory, index, queries, files)
    provenance = {
        "source": source,
        "protocol": digest(ROOT / SIDE),
        "package": queries_job.SUMS,
        "queries": digest(folder / "manifest.json"),
        "frozen": digest(ROOT / FROZEN),
    }
    parameters = {
        "arms": ARMS,
        "selected": frozen["selected"],
        "queries": folder.name,
        "rrf_k": 60,
        "eligible_for_selection": False,
        "bootstrap": REPLICATES,
        "phase": "dev",
    }
    with run(ROOT, "concept-diagnostic", parameters, provenance) as out:
        with queries_job.database() as db:
            n, table = postings(db)
        baselines = frozen_lists(index, frozen, evaluation, items, queries, translations, gold)
        records = list(evaluate(baselines, linked, gold, n, table))
        write_rows(out / "responses.jsonl", records)
        write_rows(out / "gaps.jsonl", (r for r in records if not r["metrics"]))
        scores = {a: {r["question_id"]: r["metrics"] for r in records if r["method"] == a} for a in ARMS}
        require(all(set(s) == set(gold) for s in scores.values()), "Missing development response")
        write(out / "coverage.json", coverage(linked, scores, gold, table))
        with (out / "scores.tsv").open("x") as stream:
            stream.write(tsv(list(table_rows(scores, gold, frozen["selected"]))))
        require(inputs(ROOT) == source, "Changed development data")
        verify(folder / "manifest.json", provenance["queries"])
        verify(ROOT / FROZEN, provenance["frozen"])
        verify(ROOT / SIDE, provenance["protocol"])
    return out


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--queries", type=Path, required=True)
    print(compare(cli.parse_args().queries).relative_to(ROOT))
