"""Read-only replay of supplemental tables for the registered whole-page development search."""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from infra import concept_queries, concept_search, figure_search, lexical_check, record
from infra import p2_ranking_check as raw
from infra import p2_statistics_check as stats
from retrieval.corpus import pages_from_db
from retrieval.live import _configuration
from retrieval.pipeline import _check_run, _load
from retrieval.records import DEV, ROOT, checked_dir, inputs, require, rows, verify


def independent_concepts(linked):
    # Rebuild from the unique page-concept view and catalogue, without posting or links.
    with concept_queries.database() as db:
        population = db.execute("select count(distinct image_sha256) from page").fetchone()[0]
        per_image = defaultdict(dict)
        for cui, page, image in db.execute(
            "select c.cui,c.page_id,p.image_sha256 from page_concepts as c join page as p using(page_id) order by c.page_id"
        ):
            per_image[image].setdefault(cui, page)
    df = Counter(c for concepts in per_image.values() for c in concepts)
    for qid, row in linked.items():
        concepts = {m["cui"] for m in row["mentions"] if m["cui"]}
        found = []
        for image, matched in per_image.items():
            overlap = concepts.intersection(matched)
            if overlap:
                weight = math.fsum(math.log((population + 1) / (df[c] + 0.5)) for c in sorted(overlap))
                found.append((-weight, image, min(matched[c] for c in overlap)))
        yield qid, sorted(found)


def check_table(path, records, dev, selected):
    cells = 0
    keys = set()
    hops = {qid: q["multihop"] for qid, q in dev.items()}
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            target, method, name = row["reference"], row["method"], row["stratum"]
            require((method, name) not in keys, "Duplicate stratum")
            keys.add((method, name))
            ref = records["frozen" if target == selected else target]
            expected = stats.summarize(records[method], name, hops)
            expected.update(stats.compare(records[method], ref, name))
            del expected["adjusted_low"]
            for k, v in expected.items():
                require(stats.same(row[k], v), f"Different {k} in {method}/{name}")
                cells += 1
    return cells, len(keys)


def replay(figure, concept):
    source = inputs(ROOT)
    index, _, frozen = _configuration(ROOT, worker=False)
    require(frozen["selected"] == "late_image" and frozen["inputs_sha256"] == source, "Different baseline")
    _, _, queries, gold, _ = _load(ROOT, index, source)
    pages = pages_from_db(ROOT)
    figure_dir = figure_search._edition(ROOT, figure_search.EDITION)
    terms = concept_queries.manifest(source)
    artifacts = []
    for dirname, phase in ((figure, "figure-diagnostic"), (concept, "concept-diagnostic")):
        folder = checked_dir(ROOT, dirname, "runs")
        meta = _check_run(folder, phase)
        require(
            not meta["parameters"]["eligible_for_selection"] and meta["inputs_sha256"]["source"] == source,
            "Wrong role",
        )
        verify(ROOT / "retrieval/FROZEN.yaml", meta["inputs_sha256"]["frozen"])
        artifacts.append(folder / "manifest.json")
    dev = stats.load_dev(ROOT / DEV, meta)
    links, linked = concept_search.checked_links(
        ROOT / "runs" / meta["parameters"]["queries"], index, queries, terms
    )
    verify(links / "manifest.json", meta["inputs_sha256"]["queries"])
    model, units = raw.load_items(index)
    worker = raw.load_source(index, "late-image", model, units)
    require(
        not worker["pending"] and worker["rankings_sha256"] == frozen["gpu"]["late-image"]["rankings"],
        "Different raw ranking",
    )
    files = [
        *artifacts,
        links / "manifest.json",
        figure_dir / "manifest.json",
        index / "index.json",
        ROOT / "retrieval/FROZEN.yaml",
        Path(__file__),
    ]
    files.extend(
        Path(mod.__file__)
        for mod in (concept_queries, concept_search, figure_search, lexical_check, raw, stats)
    )
    params = {
        "scope": "development",
        "selection": False,
        "exploratory": True,
        "inputs": [figure.name, concept.name],
    }
    with record.run("supplement-replay", files, params) as out:
        (out / "check.py").write_bytes(Path(__file__).read_bytes())
        keys, docs = figure_search.graphic_documents(
            pages, *(rows(figure_dir / k) for k in ("placements.jsonl", "readings.jsonl", "search.jsonl"))
        )
        extra = {
            method: {
                qid: [(-h["score"], h["image_sha256"], h["page_id"]) for h in hits]
                for qid, hits in lexical_check.rank(doc, queries, keys)
            }
            for method, doc in docs.items()
        }
        extra["umls"] = dict(independent_concepts(linked))
        records = defaultdict(dict)
        count = 0
        for folder in (figure, concept):
            for r in rows(folder / "responses.jsonl"):
                qid = r["question_id"]
                method = r["method"]
                stats.check_record(r, dev[qid])
                if qid in records[method]:
                    require(method == "frozen" and r == records[method][qid], "Different baseline row")
                records[method][qid] = r
                count += 1
        require(count == 8 * len(queries) and len(records) == 7, "Missing comparison")
        for qid in queries:
            row = raw.line_at(worker["path"], worker["offsets"][qid])
            ranking, _ = raw.collapse(raw.partition(row, worker, units)["late_image"])
            test = {"frozen": ranking}
            for method, batch in extra.items():
                test[method] = batch[qid]
                test["frozen+" + method] = raw.fuse([ranking, batch[qid]])
            for method, order in test.items():
                rebuilt = raw.rebuild(method, qid, order, dev[qid]["targets"])
                require(not raw.differences(rebuilt, records[method][qid]), "Rebuilt ranking differs")
                # Include all strata and disambiguate ties beyond the top ten.
                places = {img: i for i, (_, img, _) in enumerate(order, 1)}
                for label, result in records[method][qid]["metrics"].items():
                    expected = [places.get(h) for h in sorted(getattr(gold[qid], label))]
                    require(expected == result["ranks"], "Stratum ranks differ")
        n_cells = n_rows = 0
        for p in (figure / "scores.tsv", figure / "paired.tsv", concept / "scores.tsv"):
            checked, n = check_table(p, records, dev, frozen["selected"])
            n_cells += checked
            n_rows += n
        require(n_rows == 27, "Unexpected number of contrasts")
        changes = {}
        for m in extra:
            label = "frozen+" + m
            changes[m] = {}
            for stratum in ("all", "text", "figure"):
                outcome = Counter()
                for qid, ref in records["frozen"].items():
                    if stratum not in ref["metrics"]:
                        continue
                    delta = stats.recall(records[label][qid]["metrics"][stratum]) - stats.recall(
                        ref["metrics"][stratum]
                    )
                    outcome["better" if delta > 0 else "worse" if delta < 0 else "unchanged"] += 1
                changes[m][stratum] = dict(outcome)
        summary = {
            "records": count,
            "separate_baselines_identical": len(queries),
            "rows": n_rows,
            "numeric_cells": n_cells,
            "rank_and_metric_agreement": True,
            "descriptive_changes_vs_frozen": changes,
        }
        record.write(out / "verification.json", summary)
        print(summary)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--concept", type=Path, required=True)
    args = parser.parse_args()
    replay(args.figure, args.concept)
