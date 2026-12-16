"""Per-experiment view of the stored step 2 runs.

Reads the stored study runs under step2/*/records/ and the development
questions, and writes one folder per experiment (2A, 2B, 2C) with the
input files and the output files of that experiment. Nothing is computed
anew: every number is taken from the stored runs, and the per-question
values are checked against the stored score tables before writing.

    python step2/results/build_results.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP2 = HERE.parent
ROOT = STEP2.parent

RUNS = {
    "evaluate": "s4_combined_search/records/search-evaluate-20261214T030037Z-ec0caf13",
    "figure": "s3_figure_search/records/search-figure-diagnostic-20261214T030226Z-76c91b3b",
    "concept": "s5_umls_concept_search/records/search-concept-diagnostic-20261214T030230Z-0b4e729f",
}

# (run, method id in the run, search method, search unit) in slide order
EXPERIMENTS = {
    "experiment_2A_text_and_table_search": {
        "title": "Experiment 2A · Text and table search",
        "stratum": "text",
        "methods": [
            ("evaluate", "late_page", "Text embedding · late", "Page"),
            ("evaluate", "late_image", "Image embedding · late", "Page image"),
            ("evaluate", "late_context", "Text embedding · late", "Chunk + context"),
            ("evaluate", "late_chunk", "Text embedding · late", "Chunk"),
            ("evaluate", "dense_chunk", "Text embedding · dense", "Chunk"),
            ("evaluate", "dense_image", "Image embedding · dense", "Page image"),
            ("evaluate", "dense_page", "Text embedding · dense", "Page"),
            ("evaluate", "dense_context", "Text embedding · dense", "Chunk + context"),
            ("evaluate", "bm25_context", "BM25 + context", "Chunk + context"),
            ("evaluate", "bm25_en_chunk", "BM25 (DE → EN)", "Chunk"),
            ("evaluate", "bm25_chunk", "BM25 (raw)", "Chunk"),
            ("evaluate", "bm25_en_page", "BM25 (DE → EN)", "Page"),
            ("evaluate", "bm25_page", "BM25 (raw)", "Page"),
            ("concept", "umls", "UMLS concept search", "Page"),
        ],
    },
    "experiment_2B_figure_search": {
        "title": "Experiment 2B · Figure search",
        "stratum": "figure",
        "methods": [
            ("evaluate", "dense_crop", "Image embedding · dense", "Figure crop"),
            ("evaluate", "late_crop", "Image embedding · late", "Figure crop"),
            ("evaluate", "late_image", "Image embedding · late", "Page image"),
            ("evaluate", "late_caption", "Text embedding · late", "Caption"),
            ("figure", "lettering", "BM25 figure lettering", "Figure crop"),
            ("evaluate", "dense_image", "Image embedding · dense", "Page image"),
            ("evaluate", "dense_caption", "Text embedding · dense", "Caption"),
            ("evaluate", "bm25_caption", "BM25 (raw)", "Caption"),
            ("evaluate", "bm25_en_caption", "BM25 (DE → EN)", "Caption"),
            ("concept", "umls", "UMLS concept search", "Page"),
            ("figure", "editor", "BM25 figure text (editor)", "Figure crop"),
        ],
    },
    "experiment_2C_combined_search": {
        "title": "Experiment 2C · Combined search",
        "stratum": "all",
        "methods": [
            ("evaluate", "late_image", "Image embedding · late", "Page image · frozen"),
            ("evaluate", "late_page", "Text embedding · late", "Page"),
            ("evaluate", "rrf+bm25_context+late_page", "RRF fusion", "BM25 + context · text late"),
            ("evaluate", "rrf+bm25_context+dense_crop+late_page", "RRF fusion", "BM25 + context · crop dense · text late"),
            ("evaluate", "dense_image", "Image embedding · dense", "Page image"),
            ("evaluate", "dense_page", "Text embedding · dense", "Page"),
            ("evaluate", "bm25_context", "BM25 + context", "Chunk + context"),
            ("concept", "frozen+umls", "RRF fusion", "Frozen search · UMLS concepts"),
            ("figure", "frozen+editor", "RRF fusion", "Frozen search · BM25 figure text"),
            ("figure", "frozen+lettering", "RRF fusion", "Frozen search · BM25 figure lettering"),
            ("evaluate", "rrf+dense_crop+late_page", "RRF fusion", "Crop dense · text late"),
            ("evaluate", "dense_crop", "Image embedding · dense", "Figure crop"),
        ],
    },
}


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def in_stratum(kind: str, stratum: str) -> bool:
    return stratum == "all" or (kind == "figure") == (stratum == "figure")


def main() -> None:
    questions = {}
    with (ROOT / "step1/s6_question_set/dev.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            questions[row["question_id"]] = row

    responses, scores, paired = {}, {}, []
    for run, folder in RUNS.items():
        with (STEP2 / folder / "responses.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                responses[run, row["method"], row["question_id"]] = row
        for row in read_tsv(STEP2 / folder / "scores.tsv"):
            scores[run, row["method"], row["stratum"]] = row
        if (STEP2 / folder / "paired.tsv").exists():
            paired += [dict(row, run=run) for row in read_tsv(STEP2 / folder / "paired.tsv")]

    for folder, spec in EXPERIMENTS.items():
        stratum, methods = spec["stratum"], spec["methods"]
        out = HERE / folder
        (out / "input").mkdir(parents=True, exist_ok=True)
        (out / "output").mkdir(parents=True, exist_ok=True)
        probe_run, probe_method = methods[0][0], methods[0][1]
        ids = sorted(q for q in questions if stratum in responses[probe_run, probe_method, q]["metrics"])

        # input
        question_rows, gold_rows, gold_hashes = [], [], {}
        for qid in ids:
            q = questions[qid]
            regions = [e for e in q["evidence"] if in_stratum(e["kind"], stratum)]
            gold_hashes[qid] = {e["image_sha256"] for e in regions}
            question_rows.append([qid, q["family_id"], q["audience"], q["origin"], len(gold_hashes[qid]), q["question"]])
            for e in regions:
                gold_rows.append([qid, e["page_id"], e["kind"], json.dumps(e["box"]), e["image_sha256"]])
        write_tsv(out / "input/questions.tsv",
                  ["question_id", "family_id", "audience", "origin", "gold_pages", "query"], question_rows)
        write_tsv(out / "input/gold.tsv", ["question_id", "page_id", "kind", "box", "image_sha256"], gold_rows)
        write_tsv(out / "input/methods.tsv", ["method", "search_method", "search_unit", "run"],
                  [[m, label, unit, RUNS[run]] for run, m, label, unit in methods])

        # output
        score_rows, per_question, rankings = [], [], []
        for run, method, label, unit in methods:
            total = {"r1": 0.0, "r3": 0.0, "r10": 0.0, "rr": 0.0}
            for qid in ids:
                row = responses[run, method, qid]
                m = row["metrics"][stratum]
                assert m["gold"] == len(gold_hashes[qid]), (folder, method, qid)
                rr = 1 / m["first"] if m["first"] else 0.0
                recall = {k: m[k] / m["gold"] for k in ("r1", "r3", "r10")}
                for k in recall:
                    total[k] += recall[k]
                total["rr"] += rr
                per_question.append([qid, method, row["n_ranked"], m["gold"],
                                     " ".join("" if r is None else str(r) for r in m["ranks"]),
                                     m["first"] or "", *(f"{recall[k]:.6g}" for k in ("r1", "r3", "r10")), f"{rr:.6g}"])
                rankings.append({"question_id": qid, "method": method, "n_ranked": row["n_ranked"],
                                 "hits": [{"rank": i + 1, "page_id": h["page_id"], "score": h["score"],
                                           "gold": h["image_sha256"] in gold_hashes[qid]}
                                          for i, h in enumerate(row["hits"])]})
            s = scores[run, method, stratum]
            assert int(s["n"]) == len(ids), (folder, method)
            for mine, stored in (("r1", "recall_1"), ("r3", "recall_3"), ("r10", "recall_10"), ("rr", "mrr")):
                assert abs(total[mine] / len(ids) - float(s[stored])) < 1e-9, (folder, method, stored)
            score_rows.append([method, label, unit, s["n"], s["families"], s["recall_1"], s["recall_3"],
                               s["recall_10"], s["mrr"]])
        write_tsv(out / "output/scores.tsv",
                  ["method", "search_method", "search_unit", "n", "families", "recall_1", "recall_3", "recall_10", "mrr"],
                  score_rows)
        write_tsv(out / "output/per_question.tsv",
                  ["question_id", "method", "pages_ranked", "gold_pages", "gold_ranks", "first_gold_rank",
                   "recall_1", "recall_3", "recall_10", "reciprocal_rank"], per_question)
        with (out / "output/rankings.jsonl").open("w", encoding="utf-8") as handle:
            for row in rankings:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        used = {(run, m) for run, m, _, _ in methods}
        write_tsv(out / "output/paired.tsv",
                  ["method", "reference", "n", "families", "delta_recall_10", "ci_low", "ci_high"],
                  [[p["method"], p["reference"], p["n"], p["families"], p["delta_10"], p["ci_low"], p["ci_high"]]
                   for p in paired
                   if p["stratum"] == stratum and (p["run"], p["method"]) in used and (p["run"], p["reference"]) in used])
        print(f"{folder}: {len(ids)} questions, {len(methods)} methods")


if __name__ == "__main__":
    main()
