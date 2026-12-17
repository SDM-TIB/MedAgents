"""Generate full component rankings from the archived P2 index and new queries."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from step2.s1_search_models.bm25 import BM25
from step2.s3_figure_search import figure_text_search as figure_search
from step2.s4_combined_search.fusion import collapse
from step2.s4_combined_search.search_jobs import lexical_indices
from step2.s5_umls_concept_search import concept_search
from step2.s5_umls_concept_search import link_questions as concept_queries
from step2.shared.corpus import pages_from_db
from step2.shared.records import ROOT as PROJECT
from step2.shared.records import read, rows

ROOT = Path(os.environ.get("P2_DATA", PROJECT)).resolve()
concept_queries.EDITION = ROOT / "build/umls-v1"

INDEX = ROOT / "build/search-prepare-20261214T002228Z-136ccbf1"
ITEMS = read(INDEX / "items.json")
QUESTIONS = list(rows(Path("../../02_benchmark_construction/complexity_judging/inputs/testset.jsonl")))


def checked(path, expected):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected, path


def save(name, rankings, folder):
    # Store every distinct image in rank order, retaining the representative page.
    with gzip.GzipFile(
        filename=str(folder / (name + ".jsonl.gz")), mode="xb", mtime=0, compresslevel=5
    ) as out:
        for q, hits in zip(QUESTIONS, rankings, strict=True):
            record = [q["question_id"], [[h.page_id, float(h.score)] for h in hits]]
            out.write((json.dumps(record, separators=(",", ":")) + "\n").encode())
    print(name, flush=True)


def lexical(folder):
    pages = pages_from_db(ROOT)
    with (folder / "pages.tsv").open("x") as out:
        for pid, p in sorted(pages.items()):
            print(pid, p["image_sha256"], sep="\t", file=out)
    keys, docs = figure_search.graphic_documents(
        pages,
        *(
            rows(ROOT / figure_search.EDITION / name)
            for name in ("placements.jsonl", "readings.jsonl", "search.jsonl")
        ),
    )
    for name, documents in docs.items():
        engine = BM25(documents)
        save(
            name,
            (collapse(engine.score(q["question"]), keys) for q in QUESTIONS),
            folder,
        )
    engine = lexical_indices(INDEX, ITEMS, ["bm25_context"])["bm25_context"]
    save(
        "bm25_context",
        (collapse(engine.score(q["question"]), ITEMS) for q in QUESTIONS),
        folder,
    )


def concepts(folder, work):
    links = list(rows(work / "links.jsonl"))
    assert [x["id"] for x in links] == [str(i + 1) for i in range(len(QUESTIONS))]
    with concept_queries.database() as db:
        n, table = concept_search.postings(db)
    save("umls", (concept_search.rank(x["cuis"], n, table) for x in links), folder)


def maxsim(query, offsets, tokens, bounds, idx):
    # Float32 dot products, best document token per query token, sum over query.
    # Restrict the documents to the slide unit before scoring, never truncate ranks.
    result = np.empty((len(offsets) - 1, len(idx)), np.float32)
    for start in range(0, len(idx), 24):
        ids = idx[start : start + 24]
        docs = [tokens[bounds[i] : bounds[i + 1]] for i in ids]
        ends = np.cumsum([0] + list(map(len, docs)))
        assert min(np.diff(ends)) > 0
        block = np.concatenate(docs).astype(np.float32).T
        for i in range(0, len(offsets) - 1, 12):
            o = offsets[i : i + 13]
            sim = query[o[0] : o[-1]] @ block
            best = np.maximum.reduceat(sim, ends[:-1], axis=1)
            result[i : i + len(o) - 1, start : start + len(ids)] = np.add.reduceat(
                best, o[:-1] - o[0], axis=0
            )
    return result


def neural(folder, work):
    dense = np.load(work / "dense.npy")
    late = np.load(work / "late.npy").astype(np.float32)
    offsets = np.load(work / "offsets.npy")
    assert (
        dense.shape == (len(QUESTIONS), 4096)
        and late.shape == (offsets[-1], 128)
        and len(offsets) == len(QUESTIONS) + 1
    )
    for family, mode in [
        ("dense", "image"),
        ("dense", "text"),
        ("late", "text"),
        ("late", "image"),
    ]:
        root = INDEX / "gpu" / f"{family}-{mode}" / "corpus"
        meta = read(root / "index_meta.json")
        checked(root / "ids.jsonl", meta["ids_sha256"])
        keys = [x["id"] for x in rows(root / "ids.jsonl")]

        def array(key):
            p = root / (key + ".npy")
            checked(p, meta[key + "_sha256"])
            return np.load(p, mmap_mode="r")

        for unit in (
            ["page"]
            if mode == "text"
            else (["image", "crop"] if family == "dense" else ["image"])
        ):
            idx = [i for i, k in enumerate(keys) if ITEMS[k]["unit"] == unit]
            ids = [keys[i] for i in idx]
            scores = (
                dense @ array("embeddings")[idx].T
                if family == "dense"
                else maxsim(late, offsets, array("tokens"), array("offsets"), idx)
            )
            save(
                family + "_" + unit,
                (
                    collapse(dict(zip(ids, s.tolist(), strict=True)), ITEMS)
                    for s in scores
                ),
                folder,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["lexical", "neural", "concepts"])
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.stage == "lexical":
        lexical(args.output)
    else:
        assert [x["text"] for x in read(args.work / "requests.json")] == [
            q["question"] for q in QUESTIONS
        ]
        if args.stage == "neural":
            neural(args.output, args.work / "emb")
        else:
            concepts(args.output, args.work)
