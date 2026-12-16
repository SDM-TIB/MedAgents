"""S6 · Runs stage 1 (sources 1–3) and stages 2–4 for the text questions (227 items → 122 candidates).

Input:  build/brink/resolved_candidates.jsonl, the knowledge graph and the page OCR
Output: build/questions/candidates.jsonl (122 candidates), rejected.jsonl, REPORT.md
Run:    python -m step1.s6_question_set.run_text_questions --tag main

End-to-end question construction (protocol P1-questions).

  audit -> tasks -> multi-hop seeds -> gap seeds -> verbalize -> source filter
  (+ one repair round) -> closed-book on three LLMs -> grading -> assemble
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import shutil
import time
from typing import Any

from step1.s6_question_set.shared import common as C
from step1.s6_question_set.stage4_closed_book import closed_book_filter as F
from step1.s6_question_set.stage1_sources.source3_unanswerable import build_probes as gaps
from step1.s6_question_set.stage1_sources.source1_brink import step2_audit as A
from step1.s6_question_set.stage1_sources.source2_two_statement import build_pairs as multihop
from step1.s6_question_set.stage3_source_filter import source_filter as S
from step1.s6_question_set.stage1_sources.source1_brink import step3_tasks as tasks
from step1.s6_question_set.stage2_wording import wording as V

PROTOCOL_VERSION = "P1-questions v1.0"
CONFIG: dict[str, Any] = {
    "seed": 20261213,
    "verbalizer": {"id": "deepseek/deepseek-v4.1-flash-1017", "reasoning_effort": "low", "max_tokens": 4000},
    "closed_book": [{"id": "z-ai/glm-5.3-flash", "reasoning_effort": "low"},
                    {"id": "nvidia/nemotron-3.5-lightning", "reasoning_effort": "low"},
                    {"id": "minimax/minimax-m3.1-flash", "reasoning_effort": "low"}],
    "closed_book_max_tokens": 4000,
    "judge": {"id": "tencent/hy4-flash", "reasoning_effort": "low", "max_tokens": 3000},
    "multihop": {"n_compare": 30, "n_bridge": 30, "per_doc": 3},
    "gaps": {"n_ooc": 20, "n_pair": 8},
    "workers": 8, "max_attempts": 4, "timeout_s": 180, "data_collection": "deny",
    "max_requests": {"verbalize": 700, "closed_book": 2600, "judge": 2000},
}

CHECKLIST = {
    "cor": ["statement text is on the page image", "class cell belongs to this row/statement (check header and footnotes)", "class value equals reference"],
    "loe": ["statement text is on the page image", "level cell belongs to this row/statement (check header and footnotes)", "level value equals reference"],
    "entity_target": ["statement text is on the page image", "reference answer is the intervention of this statement", "no second intervention on the page answers the question equally", "class in the question matches the page"],
    "entity_condition": ["statement text is on the page image", "reference answer is the stated condition", "no other condition answers the question equally"],
    "mh_compare": ["both statements are on their page images", "both concern the same intervention", "both classes equal the reference", "the two settings are distinct"],
    "mh_bridge": ["both statements are on their page images", "statement A singles out the bridge intervention as described", "statement B applies to patients receiving it", "reference answer is B's action"],
    "gap_out_of_corpus": ["search the page images/corpus for the agent incl. brand names and abbreviations", "confirm that no statement answers the question"],
    "gap_unpaired": ["confirm clinical plausibility of the question", "search for synonyms/abbreviations of both terms", "confirm that no statement answers the question"],
}
ANSWER_TYPE = {"cor": "grade", "loe": "grade", "entity_target": "entity", "entity_condition": "entity",
               "mh_compare": "comparison", "mh_bridge": "entity", "gap_out_of_corpus": "abstain", "gap_unpaired": "abstain"}


def limit_items(items: list[dict[str, Any]], n: int | None) -> list[dict[str, Any]]:
    if not n:
        return items
    cnt: dict[str, int] = collections.Counter()
    out = []
    for it in items:
        if cnt[it["task_type"]] < n:
            cnt[it["task_type"]] += 1
            out.append(it)
    return out


def assemble(run_dir: pathlib.Path, items, verbalized, filt, cb, excluded, cfg) -> tuple[list[dict], list[dict]]:
    cands, rejected = [], [dict(e, origin="brink") for e in excluded]
    per_statement = collections.Counter(s for it in items for s in it["statement_ids"])
    for it in items:
        v, f = verbalized.get(it["qid"]), filt.get(it["qid"])
        base = {"qid": it["qid"], "origin": it["origin"], "brink_id": it["brink_id"]}
        if not v or not v.get("viable"):
            rejected.append({**base, "stage": "verbalize", "reasons": (v or {}).get("issues") or ["not_verbalized"]})
            continue
        if not f or not f["pass"]:
            rejected.append({**base, "stage": "source_filter", "reasons": sorted(set(f["expert"]["hard"] + f["patient"]["hard"])) if f else ["not_filtered"],
                             "question_expert": v["question_expert"], "question_patient": v["question_patient"]})
            continue
        gap = it["origin"] == "gap"
        c = cb.get(it["qid"])
        if c and c["trivial_3of3"]:
            rejected.append({**base, "stage": "closed_book", "reasons": ["solved_by_3_of_3_closed_book_models"],
                             "question_expert": v["question_expert"], "closed_book": c})
            continue
        flags = list(it["audit_flags"])
        if not gap and (not c or not c["complete_expert"]):
            flags.append("closed_book_incomplete")
        if any(per_statement[s] > 1 for s in it["statement_ids"]):
            flags.append("statement_shared_with_other_candidate")
        pages = []
        for e in it["evidence"]:
            for p in [e.get("ocr_page_id_heuristic")] + list(e.get("kg_page_ids") or []) + [(e.get("ocr_best_other_page_in_doc") or {}).get("page_id")]:
                if p and p not in pages:
                    pages.append(p)
        rec = {**base, "family_id": it.get("family_id"), "task_type": it["task_type"], "derived": it.get("derived"),
               "answer_type": ANSWER_TYPE[it["task_type"]], "expected_behavior": "abstain" if gap else "answer",
               "question_expert": v["question_expert"], "question_patient": v["question_patient"],
               "reference_answer": v["reference_answer"], "reference_answer_patient": v["reference_answer_patient"],
               "accepted_variants": v["accepted_variants"], "kg_reference": it["kg_reference"], "grading_system": it.get("grading_system"),
               "evidence": it["evidence"], "statement_ids": it["statement_ids"],
               "doc_ids": sorted({e["doc_id"] for e in it["evidence"]}),
               "hops_declared": it["hops_declared"], "evidence_statements_required": it["evidence_statements_required"],
               "rule_kind": it.get("rule_kind"), "absence_probe": it.get("absence_probe"), "flags": sorted(set(flags)),
               "source_filter": {"expert_soft": f["expert"]["soft"], "patient_soft": f["patient"]["soft"]},
               "closed_book": c, "verbalization": {k: v["verbalization"][k] for k in ("request_id", "round", "model_requested", "model_returned", "provider", "request_sha256")},
               "image_verification": {"status": "pending", "page_ids_to_check": pages,
                                      "image_files": [f"data/images/{p}.webp" for p in pages], "checklist": CHECKLIST[it["task_type"]],
                                      "verified_by": None, "verdict": None},
               "truth_status": "KG-derived candidate, not verified against the original page image",
               "run_id": run_dir.name, "protocol": PROTOCOL_VERSION}
        rec["record_sha256"] = C.sha256_text(json.dumps(rec, sort_keys=True, ensure_ascii=False))
        cands.append(rec)
    return cands, rejected


def publish(out_dir: pathlib.Path, run_dir: pathlib.Path, files: dict[str, pathlib.Path]) -> dict[str, str]:
    """Copy outputs to the build directory; earlier outputs are moved aside, never overwritten."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "candidates.meta.json"
    existing = [out_dir / n for n in list(files) + ["candidates.meta.json"] if (out_dir / n).exists()]
    if existing:
        old = json.loads(meta_path.read_text())["run_id"] if meta_path.exists() else "unknown-" + C.utcnow().replace(":", "")
        dest = out_dir / "_superseded" / old
        dest.mkdir(parents=True, exist_ok=False)
        for p in existing:
            shutil.move(str(p), str(dest / p.name))
    hashes = {}
    for name, src in files.items():
        shutil.copyfile(src, out_dir / name)
        hashes[name] = C.sha256_file(out_dir / name)
    C.write_json(meta_path, {"run_id": run_dir.name, "protocol": PROTOCOL_VERSION, "created": C.utcnow(), "sha256": hashes,
                             "run_dir": str(run_dir.relative_to(C.REPO)) if run_dir.is_relative_to(C.REPO) else str(run_dir)})
    return hashes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--input", default=str(C.BRINK_RESOLVED), help="resolved BRINK candidates JSONL")
    ap.add_argument("--tsv", default=str(C.BRINK_TSV), help="raw BRINK TSV with groundings")
    ap.add_argument("--out", default=str(C.BUILD_Q), help="directory that receives candidates.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="pilot: at most N items per task type; outputs stay in the run dir")
    ap.add_argument("--seed", type=int, default=CONFIG["seed"])
    ap.add_argument("--workers", type=int, default=CONFIG["workers"])
    ap.add_argument("--offline", action="store_true", help="stop after the deterministic stages (no network)")
    a = ap.parse_args()

    cfg = json.loads(json.dumps(CONFIG))
    cfg.update(seed=a.seed, workers=a.workers)
    inp = pathlib.Path(a.input).resolve()
    tsv = pathlib.Path(a.tsv).resolve() if a.tsv else None
    run_dir = C.new_run_dir(a.tag)
    out_dir = (run_dir / "out") if a.limit else pathlib.Path(a.out).resolve()
    t_start = time.time()
    all_models = [cfg["verbalizer"]["id"], cfg["judge"]["id"]] + [m["id"] for m in cfg["closed_book"]]
    manifest: dict[str, Any] = {
        "run_id": run_dir.name, "protocol": PROTOCOL_VERSION, "started": C.utcnow(), "args": vars(a), "config": cfg,
        "git": C.git_state(), "code_sha256": C.code_hashes(), "hardware": C.hardware(),
        "inputs": {"input": str(inp), "input_sha256": C.sha256_file(inp),
                   "tsv": str(tsv) if tsv else None, "tsv_sha256": C.sha256_file(tsv) if tsv and tsv.exists() else None,
                   "kg_zip_sha256": C.sha256_file(C.KG_ZIP), "ocr_manifest_sha256": C.sha256_file(C.OCR_MANIFEST),
                   "style_docx_sha256": C.sha256_file(C.STYLE_DOCX) if C.STYLE_DOCX.exists() else None,
                   "protocol_sha256": C.sha256_file(C.PROTOCOL) if C.PROTOCOL.exists() else None},
        "prompt_sha256": {"verbalize_system": C.sha256_text(V.SYSTEM), "closed_book_system": C.sha256_text(F.CB_SYSTEM),
                          "judge_system": C.sha256_text(F.JUDGE_SYSTEM)},
        "cost_tracking": "none; cost, price and billing fields are stripped from provider responses before storage",
        "aborts": [], "stages": {}}
    C.write_json(run_dir / "manifest.json", manifest)

    def save():
        manifest["ended"] = C.utcnow()
        manifest["seconds_total"] = round(time.time() - t_start, 1)
        C.write_json(run_dir / "manifest.json", manifest, overwrite=True)

    try:
        with C.StageTimer(run_dir, "01_audit"):
            manifest["stages"]["audit"] = A.audit(run_dir, inp, tsv)
        with C.StageTimer(run_dir, "02_tasks"):
            manifest["stages"]["tasks"] = tasks.build(run_dir)
        items = C.read_jsonl(run_dir / "02_tasks" / "items.jsonl")
        excluded = C.read_jsonl(run_dir / "02_tasks" / "excluded.jsonl")
        with C.StageTimer(run_dir, "03_multihop"):
            manifest["stages"]["multihop"] = multihop.build(run_dir, seed=cfg["seed"], **cfg["multihop"])
        with C.StageTimer(run_dir, "04_gaps"):
            manifest["stages"]["gaps"] = gaps.build(run_dir, seed=cfg["seed"], **cfg["gaps"])
        items += C.read_jsonl(run_dir / "03_multihop" / "items.jsonl") + C.read_jsonl(run_dir / "04_gaps" / "items.jsonl")
        items = limit_items(items, a.limit)
        if len({i["qid"] for i in items}) != len(items):
            raise ValueError("duplicate qid")
        save()
        if a.offline:
            return

        manifest["models"] = C.fetch_model_metadata(all_models)
        if manifest["models"]["_missing"]:
            raise RuntimeError(f"models not in catalogue: {manifest['models']['_missing']}")
        mk = lambda stage: C.LLMClient(run_dir / stage / "raw.jsonl", seed=cfg["seed"], max_workers=cfg["workers"],
                                       max_attempts=cfg["max_attempts"], timeout=cfg["timeout_s"],
                                       max_requests=cfg["max_requests"][stage.split("_", 1)[1]], data_collection=cfg["data_collection"])
        style = V.load_style_examples()
        manifest["style_examples_loaded"] = len(style)

        # verbalize + filter + one repair round
        vcl = mk("05_verbalize")
        with C.StageTimer(run_dir, "05_verbalize", {"n": len(items)}):
            vres = {v["qid"]: v for v in V.run(items, vcl, cfg["verbalizer"]["id"], style=style,
                                               reasoning_effort=cfg["verbalizer"]["reasoning_effort"], max_tokens=cfg["verbalizer"]["max_tokens"])}
        by_qid = {i["qid"]: i for i in items}
        filt = {q: S.apply(by_qid[q], v) for q, v in vres.items() if v["viable"]}
        C.write_jsonl(run_dir / "05_verbalize" / "round1.jsonl", list(vres.values()))
        C.write_jsonl(run_dir / "06_source_filter" / "round1.jsonl", list(filt.values()))
        need = [q for q, f in filt.items() if not f["pass"]]
        if need:
            repairs = {q: {"previous": {k: vres[q][k] for k in ("question_expert", "question_patient", "reference_answer")},
                           "violations": {"question_expert": filt[q]["expert"]["hard"], "question_patient": filt[q]["patient"]["hard"]}} for q in need}
            with C.StageTimer(run_dir, "05_verbalize_repair", {"n": len(need)}):
                r2 = V.run([by_qid[q] for q in need], vcl, cfg["verbalizer"]["id"], style=style,
                           reasoning_effort=cfg["verbalizer"]["reasoning_effort"], max_tokens=cfg["verbalizer"]["max_tokens"],
                           round_id=2, repairs=repairs)
            C.write_jsonl(run_dir / "05_verbalize" / "round2.jsonl", r2)
            f2 = []
            for v in r2:
                if v["viable"]:
                    vres[v["qid"]] = v
                    filt[v["qid"]] = S.apply(by_qid[v["qid"]], v)
                    f2.append(filt[v["qid"]])
            C.write_jsonl(run_dir / "06_source_filter" / "round2.jsonl", f2)
        manifest["stages"]["verbalize"] = {"items": len(items), "viable": sum(v["viable"] for v in vres.values()),
                                          "source_filter_pass": sum(f["pass"] for f in filt.values()), "repair_attempts": len(need),
                                          "requests_sent": vcl.requests_sent,
                                          "hard_violations": collections.Counter(x for f in filt.values() for x in f["expert"]["hard"] + f["patient"]["hard"])}
        save()

        # closed book: only non-gap questions that passed the source filter
        passed = [dict(vres[q], task_type=by_qid[q]["task_type"], kg_reference=by_qid[q]["kg_reference"])
                  for q, f in filt.items() if f["pass"] and by_qid[q]["origin"] != "gap"]
        cb_in = F.closed_book_inputs(passed)
        C.write_jsonl(run_dir / "07_closed_book" / "inputs.jsonl", cb_in)
        ccl = mk("07_closed_book")
        with C.StageTimer(run_dir, "07_closed_book", {"questions": len(cb_in), "models": len(cfg["closed_book"])}):
            answers = F.run_closed_book(cb_in, ccl, cfg["closed_book"], max_tokens=cfg["closed_book_max_tokens"])
        jcl = mk("08_judge")
        with C.StageTimer(run_dir, "08_judge"):
            F.run_judge(answers, {p["qid"]: p for p in passed}, jcl, cfg["judge"], max_tokens=cfg["judge"]["max_tokens"])
        C.write_jsonl(run_dir / "07_closed_book" / "answers_graded.jsonl", answers)
        cb = F.summarize(answers, cfg["closed_book"])
        acc = collections.defaultdict(lambda: [0, 0])
        for x in answers:
            if x.get("correct") is not None:
                k = f"{x['model']}|{x['variant']}|{by_qid[x['qid']]['task_type']}"
                acc[k][0] += x["correct"]
                acc[k][1] += 1
        manifest["stages"]["closed_book"] = {"questions": len(cb_in), "requests_sent": ccl.requests_sent, "judge_requests_sent": jcl.requests_sent,
                                            "answers_ok": sum(x["ok"] for x in answers), "answers_failed": sum(not x["ok"] for x in answers),
                                            "ungraded": sum(x.get("correct") is None for x in answers),
                                            "correct_over_graded": {k: f"{v[0]}/{v[1]}" for k, v in sorted(acc.items())},
                                            "n_correct_expert_hist": collections.Counter(str(c["n_correct_expert"]) for c in cb.values()),
                                            "trivial_3of3": sum(c["trivial_3of3"] for c in cb.values())}
        save()

        with C.StageTimer(run_dir, "09_assemble"):
            cands, rejected = assemble(run_dir, items, vres, filt, cb, excluded, cfg)
            od = run_dir / "09_assemble"
            C.write_jsonl(od / "candidates.jsonl", cands)
            C.write_jsonl(od / "rejected.jsonl", rejected)
            summ = {"candidates": len(cands), "rejected": len(rejected),
                    "by_task_type": collections.Counter(c["task_type"] for c in cands),
                    "by_origin": collections.Counter(c["origin"] for c in cands),
                    "rejected_by_stage": collections.Counter(r["stage"] for r in rejected),
                    "documents": len({d for c in cands for d in c["doc_ids"]}),
                    "closed_book_n_correct_expert": collections.Counter(str((c["closed_book"] or {}).get("n_correct_expert")) for c in cands),
                    "pilot": bool(a.limit)}
            C.write_json(od / "summary.json", summ)
            manifest["stages"]["assemble"] = summ
            manifest["outputs_sha256"] = publish(out_dir, run_dir, {"candidates.jsonl": od / "candidates.jsonl", "rejected.jsonl": od / "rejected.jsonl",
                                                                    "audit.jsonl": run_dir / "01_audit" / "audit.jsonl", "summary.json": od / "summary.json"})
            manifest["out_dir"] = str(out_dir)
    except BaseException as e:
        manifest["aborts"].append({"ts": C.utcnow(), "error": repr(e)})
        save()
        raise
    save()
    print(json.dumps({"run_dir": str(run_dir), "out_dir": str(out_dir), "stages": manifest["stages"].get("assemble")}, indent=1))


if __name__ == "__main__":
    main()
