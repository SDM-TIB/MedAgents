"""S2 · Slides 18–19 · BM25 over the text inside figures, measured against the frozen search.

Two channels, each one Okapi BM25 index over figure crops (one document per placement):
  editor     figure_text blocks of the page editor that lie at least 80% inside the crop
  lettering  all confirmed lettering transcribed from the crop (protocol figure-ocr.md)
Each channel is also added to the full frozen ranking as one equal RRF vote (k = 60).

Replays the stored study artifacts (index, GPU rankings, evaluation run); no model is called.
Reads development data only. The transcriptions never become inputs of the answer system.
Run: python -m step2.s3_figure_search.figure_text_search [--edition build/figure-ocr-v1/edition]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from step1.s5_corpus_structure.transcribe_figures import validate
from step2.s1_search_models.bm25 import BM25
from step2.s4_combined_search.frozen_search import _configuration
from step2.s4_combined_search.fusion import collapse, rrf
from step2.s4_combined_search.metrics import SLICES, _summary, measure, paired, tsv
from step2.s4_combined_search.run_comparison import _check_run, _load
from step2.s4_combined_search.search_jobs import lexical_indices, lexical_rankings, neural_rankings
from step2.shared.corpus import _coverage, pages_from_db
from step2.shared.records import (
    DB,
    DEV,
    LOCK,
    ROOT,
    checked_dir,
    digest,
    encode,
    inputs,
    read,
    require,
    rows,
    run,
    verify,
    write,
)
from step2.shared.study_map import FROZEN, same_source

CHANNELS = ("editor", "lettering")
ARMS = ("frozen", *CHANNELS, "frozen+editor", "frozen+lettering")
EDITION = Path("build/figure-ocr-v1/edition")
READER = "step1/s5_corpus_structure/transcribe_figures.py"
# The figure export recorded these inputs under the study's names.
EXPORT_NAMES = {LOCK: "benchmark/LOCK.sha256", "protocols/figure-ocr.sha256": "protocols/figure-ocr.sha256"}


def search_string(value):
    """Uncertain regions remain inspectable but never enter a search index."""
    return "\n".join(region[4].strip() for region in validate(value)["regions"] if not region[5])


def _unique(records, key):
    result = {}
    for record in records:
        identifier = record[key]
        require(identifier not in result, "Repeated figure record")
        result[identifier] = record
    return result


def graphic_documents(pages, placements, readings, strings):
    """Join on every placement and verify even the figures without searchable text."""
    links = _unique(placements, "id")
    crops = _unique(readings, "crop_sha256")
    exported = _unique(strings, "id")
    inspected = set()
    metadata, editor, lettering = {}, {}, {}
    for pid, page in pages.items():
        for number, fig in enumerate(page["figures"], 1):
            key = f"{pid}_f{number:03d}"
            crop, box, image = fig["sha256"], fig["box"], page["image_sha256"]
            expected = {
                "id": key,
                "page_id": pid,
                "figure_on_page": number,
                "image_sha256": image,
                "box_px": box,
                "crop_sha256": crop,
            }
            require(links.pop(key, None) == expected, "Missing or inconsistent figure placement")
            record = crops.get(crop)
            require(
                record
                and record["retrieval_only"] is True
                and record["box_px"] == box
                and record["image_sha256"] == image,
                "Figure reading does not match crop",
            )
            inspected.add(crop)
            text = search_string({k: record[k] for k in ("status", "regions")})
            require(
                exported.get(crop) == ({"id": crop, "text": text} if text else None),
                "Search string differs from confirmed regions",
            )
            metadata[key] = {"page_id": pid, "image_sha256": image}
            if text:
                lettering[key] = text
            blocks = [
                block["text"].strip()
                for block in page["layout_json"]
                if block["type"] == "figure_text" and _coverage(block["box"], box) >= 0.8
            ]
            if value := "\n".join(blocks).strip():
                editor[key] = value
    require(not links and inspected == set(crops) and set(exported) <= inspected, "Unused figure record")
    return metadata, {"editor": editor, "lettering": lettering}


def target_coverage(questions, pages, documents):
    """A target is a question–image pair, even if several gold boxes overlap it."""
    for q in questions:
        targets = {}
        for region in q["evidence"]:
            pid = region["page_id"]
            for number, fig in enumerate(pages[pid]["figures"], 1):
                if _coverage(region["box"], fig["box"]) >= 0.5:
                    targets.setdefault(region["image_sha256"], set()).add(f"{pid}_f{number:03d}")
        for image, keys in sorted(targets.items()):
            yield {
                "question_id": q["question_id"],
                "image_sha256": image,
                "placements": sorted(keys),
                **{name: bool(keys.intersection(docs)) for name, docs in documents.items()},
            }


def combined(baseline, extra):
    """Treat the full frozen order as one vote, regardless of its internal channels."""
    return {
        "frozen": baseline,
        **extra,
        **{"frozen+" + name: rrf([baseline, extra[name]]) for name in CHANNELS},
    }


def _table(scores, gold):
    # Contrasts are descriptive. No value is passed back to P2 selection.
    contrasts = [(name, "frozen") for name in ARMS] + [
        ("frozen+lettering", "frozen+editor"),
        ("lettering", "editor"),
    ]
    for method, ref in contrasts:
        for stratum in SLICES:
            summary = _summary(scores[method], stratum, gold)
            if summary:
                delta = paired(scores[method], scores[ref], stratum, gold)
                del delta["adjusted_low"]
                yield dict(method=method, reference=ref, stratum=stratum, **summary, **delta)


def _edition(root, directory):
    folder = (root / directory).resolve(strict=True)
    require(folder.parent == root / "runs", "Expected a private figure export")
    meta = read(folder / "manifest.json")
    require(
        meta["run_id"] == folder.name
        and meta["abort"] is None
        and meta["parameters"]["retrieval_only"] is True,
        "Unsealed figure edition",
    )
    for path, recorded in EXPORT_NAMES.items():
        verify(root / path, meta["inputs_sha256"][recorded])
    db = [sha for name, sha in meta["inputs_sha256"].items() if name.endswith("/corpus.sqlite")]
    require(db == [digest(root / DB)], "Wrong caption edition")
    for name in ("placements.jsonl", "readings.jsonl", "search.jsonl"):
        verify(folder / name, meta["outputs_sha256"][name])
    return folder


def compare(directory=EDITION, root=ROOT):
    source = inputs(root)
    index, _, frozen = _configuration(root, worker=False)
    require(same_source(frozen["inputs_sha256"], source, root), "Stale search")
    evaluation = checked_dir(root, root / "runs" / frozen["run_id"], "runs")
    verify(evaluation / "manifest.json", frozen["evaluation_manifest_sha256"])
    _check_run(evaluation, "evaluate")
    edition = _edition(root, directory)
    provenance = {
        "source": source,
        "figure_export": digest(edition / "manifest.json"),
        "frozen": digest(root / FROZEN),
        "analysis": digest(Path(__file__)),
        "reader": digest(root / READER),
    }
    parameters = {
        "arms": list(ARMS),
        "selected": frozen["selected"],
        "edition": edition.name,
        "rrf_k": 60,
        "editor_overlap": 0.8,
        "target_overlap": 0.5,
        "eligible_for_selection": False,
    }
    with run(root, "figure-diagnostic", parameters, provenance) as folder:
        _, items, queries, gold, translations = _load(root, index, source)
        pages = pages_from_db(root)
        keys, documents = graphic_documents(
            pages,
            *(rows(edition / name) for name in ("placements.jsonl", "readings.jsonl", "search.jsonl")),
        )
        coverage = list(target_coverage(rows(root / DEV), pages, documents))
        require(len(coverage) == sum(len(g.figure) for g in gold.values()), "Figure target count mismatch")
        with (folder / "targets.jsonl").open("x") as out:
            for target in coverage:
                print(encode(target), file=out)
        write(
            folder / "coverage.json",
            {
                "questions": len(queries),
                "graphical_questions": sum(bool(g.figure) for g in gold.values()),
                "targets": len(coverage),
                "placements": len(keys),
                "indexed": {name: len(docs) for name, docs in documents.items()},
                "covered_targets": {name: sum(t[name] for t in coverage) for name in CHANNELS},
            },
        )
        channels = frozen["channels"]
        neural, hashes = neural_rankings(index, items, queries)
        require(hashes == frozen["gpu"], "GPU results differ from frozen search")
        lexical = lexical_indices(index, items, channels)
        extra = {name: BM25(records) for name, records in documents.items()}
        reference = _unique(
            (r for r in rows(evaluation / "responses.jsonl") if r["method"] == frozen["selected"]),
            "question_id",
        )
        require(set(reference) == set(queries), "Incomplete primary results")
        scores = {name: {} for name in ARMS}
        with (folder / "responses.jsonl").open("x") as out:
            for qid, query in queries.items():
                ranks = lexical_rankings(lexical, items, query, translations.get(qid, query), channels)
                lists = [neural[c][qid] if c in neural else ranks[c] for c in channels]
                primary = lists[0] if len(lists) == 1 else rrf(lists)
                added = {name: collapse(engine.score(query), keys) for name, engine in extra.items()}
                for name, ranking in combined(primary, added).items():
                    metrics = measure(ranking, gold[qid])
                    scores[name][qid] = metrics
                    hits = [asdict(h) for h in ranking[:10]]
                    if name == "frozen":
                        original = reference[qid]
                        require(
                            original["hits"] == hits
                            and original["metrics"] == metrics
                            and original["n_ranked"] == len(ranking),
                            "Frozen replay mismatch",
                        )
                    print(
                        encode(
                            {
                                "method": name,
                                "question_id": qid,
                                "family_id": gold[qid].family,
                                "metrics": metrics,
                                "hits": hits,
                                "n_ranked": len(ranking),
                            }
                        ),
                        file=out,
                    )
        # Keep a unique (method, stratum) per table. The paper compares the
        # supplement to the selected method. The paired file compares the two readings.
        table = list(_table(scores, gold))
        with (folder / "scores.tsv").open("x") as out:
            out.write(
                tsv(
                    [
                        {**row, "reference": frozen["selected"]}
                        for row in table
                        if row["reference"] == "frozen" and row["method"] != "frozen"
                    ]
                )
            )
        with (folder / "paired.tsv").open("x") as out:
            out.write(tsv([row for row in table if row["reference"] != "frozen"]))
        require(inputs(root) == source and _edition(root, directory) == edition, "Study inputs changed")
        verify(edition / "manifest.json", provenance["figure_export"])
        verify(root / FROZEN, provenance["frozen"])
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edition", type=Path, default=EDITION)
    print(compare(parser.parse_args().edition).relative_to(ROOT))
