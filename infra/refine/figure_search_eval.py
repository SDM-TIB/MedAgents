"""Evaluate unified normal-text + figure-text BM25 and hybrid search on Dev (offline, 0 GPU)."""

from __future__ import annotations

import os
from pathlib import Path

from eval.core import ROOT, SEED, require, write
from infra import p2_ranking_check as check
from infra.record import run
from infra.refine import cohort, figure_index
from retrieval.channels.bm25 import BM25
from retrieval.channels.fusion import Hit, collapse, rrf
from retrieval.corpus import pages_from_db
from retrieval.live import _configuration
from retrieval.metrics import SLICES, _summary, measure, paired, tsv
from retrieval.pipeline import _load
from retrieval.records import inputs as p2_inputs

INDEX = ROOT / "runs/20261214T093022Z-refine-figure-index-e43620f4d4"
INDEX_SHA = "c77351264c7fc008c51a9d5165750aea2d98e808492012f020989d0dde34050c"

ARMS = (
    "late_image",
    "bm25_plain",
    "bm25_text_and_figures",
    "hybrid_rrf_plain",
    "hybrid_rrf_text_and_figures",
)


def _slice_stats(scores_for_arm: dict[str, dict], qset: set[str]) -> dict[str, float]:
    n = len(qset)
    r1 = r3 = r10 = mrr = c10 = c30 = c100 = 0.0
    for qid in qset:
        entry = scores_for_arm[qid]["all"]
        g = entry["gold"]
        ranks = [r for r in entry["ranks"] if r is not None]
        r1 += entry["r1"] / g
        r3 += entry["r3"] / g
        r10 += entry["r10"] / g
        mrr += (1.0 / entry["first"]) if entry["first"] else 0.0
        c10 += float(entry["r10"] == g)
        c30 += float(sum(r <= 30 for r in ranks) == g)
        c100 += float(sum(r <= 100 for r in ranks) == g)
    return {
        "n": n,
        "recall_1": r1 / n,
        "recall_3": r3 / n,
        "recall_10": r10 / n,
        "mrr": mrr / n,
        "complete_10": c10 / n,
        "complete_30": c30 / n,
        "complete_100": c100 / n,
    }


def evaluate(folder: Path = INDEX, digest: str = INDEX_SHA) -> Path:
    fig_files, fig_rows = figure_index.load_verified(folder, digest)
    by_page = figure_index.group_by_page(fig_rows)

    source = p2_inputs(ROOT)
    index, _, frozen = _configuration(ROOT, worker=False)
    require(frozen["inputs_sha256"] == source, "Stale P2 search")
    _, _, queries, gold, _ = _load(ROOT, index, source)
    ans_qids = [qid for qid, g in gold.items() if g.all]
    pages = pages_from_db(ROOT)

    meta_idx, items_idx = check.load_items(index)
    li_src = check.load_source(index, "late-image", meta_idx, items_idx)
    late_image = {}
    for qid in ans_qids:
        rec = check.line_at(li_src["path"], li_src["offsets"][qid])
        units = check.partition(rec, li_src, items_idx)["late_image"]
        ranked, _ = check.collapse(units)
        late_image[qid] = [Hit(page, sha_img, -neg) for neg, sha_img, page in ranked]

    page_meta = {pid: {"page_id": pid, "image_sha256": p["image_sha256"]} for pid, p in pages.items()}
    bm25_plain = BM25({pid: p["content_md"] for pid, p in pages.items()})
    bm25_unified = BM25(
        {pid: figure_index.enriched_text(pid, p["content_md"], by_page) for pid, p in pages.items()}
    )

    scores: dict[str, dict[str, dict]] = {arm: {} for arm in ARMS}
    for qid in ans_qids:
        q = queries[qid]
        li = late_image[qid]
        bp = collapse(bm25_plain.score(q), page_meta)
        bu = collapse(bm25_unified.score(q), page_meta)
        rankings = {
            "late_image": li,
            "bm25_plain": bp,
            "bm25_text_and_figures": bu,
            "hybrid_rrf_plain": rrf([li, bp]),
            "hybrid_rrf_text_and_figures": rrf([li, bu]),
        }
        for arm, ranking in rankings.items():
            scores[arm][qid] = measure(ranking, gold[qid])

    work_ids = {q["question_id"] for q in cohort.working().values() if q["answerable"]}
    custom_slices = {
        "all": set(ans_qids),
        "graphical": {qid for qid in ans_qids if gold[qid].figure},
        "multihop": {qid for qid in ans_qids if gold[qid].multihop},
        "work": work_ids,
    }

    summary = {
        sname: {arm: _slice_stats(scores[arm], qset) for arm in ARMS}
        for sname, qset in custom_slices.items()
    }

    contrasts = [
        ("bm25_text_and_figures", "bm25_plain"),
        ("hybrid_rrf_text_and_figures", "hybrid_rrf_plain"),
        ("hybrid_rrf_text_and_figures", "late_image"),
    ]
    gold_ans = {qid: gold[qid] for qid in ans_qids}
    paired_rows = []
    for method, ref in contrasts:
        for stratum in SLICES:
            stat = _summary(scores[method], stratum, gold_ans)
            if stat:
                delta = paired(scores[method], scores[ref], stratum, gold_ans)
                delta.pop("adjusted_low", None)
                paired_rows.append(dict(method=method, reference=ref, stratum=stratum, **stat, **delta))

    params = {
        "scope": "dev",
        "arms": list(ARMS),
        "figure_index": folder.name,
        "rrf_k": 60,
        "n_answerable": len(ans_qids),
        "n_graphical": len(custom_slices["graphical"]),
        "n_work": len(work_ids),
    }
    eval_inputs = [
        Path(__file__),
        *fig_files,
        ROOT / "retrieval/FROZEN.yaml",
        ROOT / "retrieval/channels/bm25.py",
        ROOT / "retrieval/channels/fusion.py",
    ]
    with run("refine-figure-search-eval", eval_inputs, params, seed=SEED) as out:
        write(out / "summary.json", summary)
        (out / "paired.tsv").write_text(tsv(paired_rows), encoding="utf-8")
        print(out.name)
        for sname in ("all", "graphical", "multihop", "work"):
            print(f"\n[{sname}] (n={summary[sname]['late_image']['n']})")
            for arm in ARMS:
                s = summary[sname][arm]
                print(
                    f"  {arm:28s} R@1={s['recall_1']*100:5.2f} R@3={s['recall_3']*100:5.2f} "
                    f"R@10={s['recall_10']*100:5.2f} All@10={s['complete_10']*100:5.2f} "
                    f"All@30={s['complete_30']*100:5.2f} MRR={s['mrr']*100:5.2f}"
                )
        return out


if __name__ == "__main__":
    os.umask(0o077)
    evaluate()
