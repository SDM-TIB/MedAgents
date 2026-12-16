"""S6 · Stage 1 · Source 4 · Figure questions, then stages 2–4 for them in a separate run (149 items → 35).

Input:  the knowledge graph, the page OCR and the list of page images
Output: build/question_figures/candidates.jsonl (35 candidates)
Run:    python -m step1.s6_question_set.stage1_sources.source4_figures.build_figure_questions --tag main

Figure-anchored question candidates from the graph (protocol P1-figures).

  screen -> select (ranked statements per image page) -> verbalize -> source filter
  (+ one repair round) -> closed-book on three LLMs -> grading -> one task per page

The statement screen and the per-page ranking are deterministic and use only the
Level-4 JSON, the step-3 N-Triples graph, the OCR transcriptions and the existence
of page images. Verbalizer, source filter, closed-book models, judge, prompts,
client and budgets are the ones of P1-questions and are imported, not copied.
No page image is opened or interpreted here; every reference is a candidate
that still has to be verified on the original page.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import pathlib
import re
import shutil
import time
from typing import Any

from step1.s6_question_set.shared import common as C
from step1.s6_question_set.stage4_closed_book import closed_book_filter as F
from step1.s6_question_set.shared import graph as K
from step1.s6_question_set import run_text_questions as P
from step1.s6_question_set.stage3_source_filter import source_filter as S
from step1.s6_question_set.stage1_sources.source1_brink import step3_tasks as T
from step1.s6_question_set.stage2_wording import wording as V

PROTOCOL_VERSION = "P1-figures v1.0"
PROTOCOL = C.REPO / "protocols" / "P1-figures.md"
FREEZE = C.REPO / "protocols" / "P1-figures-repo.sha256"
BUILD_FIG = C.REPO / "build" / "question_figures"
MAIN_META = C.BUILD_Q / "candidates.meta.json"
MAIN_CANDIDATES = C.BUILD_Q / "candidates.jsonl"
# Files frozen for a figure run. The study run froze the same logic under its archive paths
# (protocols/P1-figures.sha256); this repository uses its own freeze file, see DEVIATIONS.md.
FROZEN_FILES = ["protocols/P1-figures.md",
                "step1/s6_question_set/stage1_sources/source4_figures/build_figure_questions.py",
                "step1/s6_question_set/shared/common.py", "step1/s6_question_set/shared/graph.py",
                "step1/s6_question_set/stage1_sources/source1_brink/step2_audit.py", "step1/s6_question_set/stage1_sources/source1_brink/step3_tasks.py",
                "step1/s6_question_set/stage2_wording/wording.py", "step1/s6_question_set/stage3_source_filter/source_filter.py",
                "step1/s6_question_set/stage4_closed_book/closed_book_filter.py", "step1/s6_question_set/run_text_questions.py"]

# Models, seed, budgets and routing are taken from P1-questions unchanged.
CONFIG: dict[str, Any] = {k: json.loads(json.dumps(P.CONFIG[k])) for k in (
    "seed", "verbalizer", "closed_book", "closed_book_max_tokens", "judge", "workers", "max_attempts", "timeout_s",
    "data_collection", "max_requests")}
CONFIG["screen"] = {"min_tokens": 6, "min_ocr_shingle_recall": 0.5, "shingle_n": 5, "statements_per_page": 3}

# ---------------------------------------------------------------- screening rule
FIGURE_HEAD = re.compile(r"(?i)^\s*(?:figure|fig\.|abbildung|abb\.|central illustration|graphical abstract|visual abstract)(?![a-z])")
TABLE_HEAD = re.compile(r"(?i)^\s*(?:(?:first|second|third|fourth|fifth|supplementary|suppl\.)\s+)?(?:table|tab\.|tabelle|tbody|thead)(?![a-z])")
FOOTNOTE_HEAD = re.compile(r"(?i)foot\s*-?\s*notes?|fu(?:ß|ss)noten?")
FOOTNOTE_MARK = re.compile(r"^[\s(\[]*(?:[*†‡§¶#]+|[ᵃᵇᶜᵈᵉᶠᵍʰ]|[a-i])[\s)\].:]*$")
CONTINUATION_HEAD = re.compile(r"(?i)continu|fortsetz|\bcont\.|\bforts\.")
REFERENCE_HEAD = re.compile(r"(?i)^\s*(?:see|siehe|vgl\.?|cf\.?)\b|list of figures|abbildungsverzeichnis")
COR_RAW = re.compile(r"(?i)^\s*(?:class\s+)?(iii|iib|iia|i|1|2a|2b|3)\s*(?::\s*(?:no benefit|harm))?\s*$")
LOE_RAW = re.compile(r"(?i)^\s*(?:level\s+)?(a|b|c|b-r|b-nr|c-ld|c-eo)\s*$")
GRADE_PRED = {"cor": ("CLASS_OF_RECOMMENDATION", "hasClassOfRecommendation", "ClassOfRecommendation_", COR_RAW),
              "loe": ("LEVEL_OF_EVIDENCE", "hasLevelOfEvidence", "LevelOfEvidence_", LOE_RAW)}
ROLE_OF = {"entity_target": "hasTargetEntity", "entity_condition": "hasConditionEntity"}
# Supplement to the imported source filter: a question must not point at a graphic.
GRAPHIC_HINT = re.compile(r"(?i)\b(?:figures?|fig\.|illustrations?|flow\s?charts?|diagrams?|graphical abstract|infographic|"
                          r"depicted|pictured|as shown|shown in|panel [a-z0-9])\b")

CHECKLIST = {
    "cor": ["statement is part of a figure on this page (not of running text or a table)", "statement text is in the figure",
            "class marking (label, colour or legend) belongs to this element; check legend and footnotes",
            "class value equals reference"],
    "loe": ["statement is part of a figure on this page (not of running text or a table)", "statement text is in the figure",
            "level marking belongs to this element; check legend and footnotes", "level value equals reference"],
    "entity_target": ["statement is part of a figure on this page (not of running text or a table)", "statement text is in the figure",
                      "reference answer is the intervention of this element; follow arrow directions and branch labels",
                      "no second element of the figure answers the question equally", "class in the question matches the figure"],
    "entity_condition": ["statement is part of a figure on this page (not of running text or a table)", "statement text is in the figure",
                         "reference answer is the stated condition of this element; follow arrow directions and branch labels",
                         "no other condition answers the question equally"],
}


def head_reasons(header_path: list[str]) -> list[str]:
    """Reasons a header path disqualifies a statement; empty list means figure-marked and clean."""
    hp = [str(h) for h in header_path or []]
    out = []
    if not any(FIGURE_HEAD.search(h) for h in hp):
        out.append("no_figure_head")
    if hp and TABLE_HEAD.search(hp[0]):
        out.append("table_prefix_in_first_head")
    if any(FOOTNOTE_HEAD.search(h) or FOOTNOTE_MARK.match(h) for h in hp):
        out.append("footnote_head")
    if any(CONTINUATION_HEAD.search(h) for h in hp):
        out.append("continuation_head")
    if any(REFERENCE_HEAD.search(h) for h in hp):
        out.append("reference_only_head")
    return out


def nt_literal(obj: str) -> str | None:
    m = re.match(r'"(.*)"(?:\^\^<[^>]+>|@[\w-]+)?$', obj, flags=re.S)
    if not m:
        return None
    raw = re.sub(r"\\U([0-9A-Fa-f]{8})", lambda x: chr(int(x.group(1), 16)), m.group(1))
    try:
        return json.loads('"' + raw + '"')
    except Exception:
        return raw


def local(obj: str) -> str:
    return obj.strip("<>").rsplit("/", 1)[-1]


def grade_value(kind: str, na: dict[str, Any], tu: dict[str, Any], na_triples: set[tuple[str, str]]) -> tuple[str | None, str | None, str | None]:
    """(raw grade, grading system, reason). A grade is usable only if the assertion links records of
    one canonical value in the JSON and the step-3 graph carries exactly that one value."""
    dim, pred, prefix, rx = GRADE_PRED[kind]
    ids = set(na.get("source_grade_record_ids") or [])
    recs = [g for g in tu.get("source_grade_records", []) if g.get("grade_record_id") in ids and g.get("grade_dimension") == dim]
    if not recs:
        return None, None, "no_linked_grade"
    if any(not rx.match(g.get("raw_grade") or "") for g in recs):
        return None, None, "grade_not_a_single_plain_value"
    canon = {K.canon_grade(g["raw_grade"]) for g in recs}
    graph = {K.canon_grade(local(o)[len(prefix):]) for p, o in na_triples if p == pred and local(o).startswith(prefix)}
    if len(canon) != 1:
        return None, None, "grade_ambiguous_on_assertion"
    if graph != canon:
        return None, None, "grade_triple_absent_or_different"
    return recs[0]["raw_grade"], recs[0].get("grading_system_name"), None


def role_labels(task: str, uid: str, na: dict[str, Any], tu: dict[str, Any], na_triples: set[tuple[str, str]], kg: K.KG) -> tuple[list[str], str | None]:
    """Entity labels of a role, only when JSON ids, text-unit entities and step-3 triples agree exactly."""
    pred = ROLE_OF[task]
    ids = list(na.get(K.ROLE_FIELDS[pred]) or [])
    if not ids:
        return [], "no_entity_in_role"
    if any(i not in {e["entity_id"] for e in tu.get("entities", [])} for i in ids):
        return [], "role_entity_outside_text_unit"
    graph = {o for p, o in na_triples if p == pred}
    if graph != {f"<{kg.iri(uid, i)}>" for i in ids}:
        return [], "role_triples_absent_or_different"
    return K.KG.labels(tu, ids), None


def pick_task(seed: int, statement_id: str, derivable: list[str]) -> str:
    return min(derivable, key=lambda t: C.sha256_text(f"{seed}|task|{statement_id}|{t}"))


def rank_key(seed: int, r: dict[str, Any]) -> tuple:
    """Clearly derivable first, then OCR support, then SHA-256."""
    return (r["tier"], -r["ocr_support"], C.sha256_text(f"{seed}|rank|{r['node']}"))


def main_statement_ids() -> tuple[set[str], dict[str, Any]]:
    """Statements of the main task set (P1-questions stage 2) and of its published candidates."""
    meta = json.loads(MAIN_META.read_text(encoding="utf-8"))
    items_path = C.REPO / meta["run_dir"] / "02_tasks" / "items.jsonl"
    items = C.read_jsonl(items_path)
    if not items:
        raise RuntimeError(f"main task items not found: {items_path}")
    task_ids = {s for it in items for s in it["statement_ids"]}
    cand_ids = {s for c in C.read_jsonl(MAIN_CANDIDATES) for s in c.get("statement_ids") or []}
    info = {"main_run_id": meta["run_id"], "main_task_items": len(items), "main_task_items_sha256": C.sha256_file(items_path),
            "main_candidates_sha256": C.sha256_file(MAIN_CANDIDATES), "statement_ids_main_tasks": len(task_ids),
            "statement_ids_main_candidates_additional": len(cand_ids - task_ids)}
    return task_ids | cand_ids, info


def screen(kg: K.KG, ocr: Any, image_exists, blocked: set[str], cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """One record per normative assertion under a figure head, with verdict and reasons."""
    sc = cfg["screen"]
    fig, nonfig_text, text_grades = [], collections.defaultdict(set), collections.defaultdict(set)
    text_docs: dict[str, set[str]] = collections.defaultdict(set)
    for uid in sorted(kg.units):
        obj = kg.units[uid]
        doc = obj["source"].get("document_sha256") or ""
        for tu in obj.get("text_units", []):
            hp = (tu.get("locator") or {}).get("header_path") or []
            nt = C.norm_text(tu.get("verbatim_text") or "")
            text_docs[nt].add(doc)
            for g in tu.get("source_grade_records", []):
                text_grades[(nt, g.get("grade_dimension"))].add(K.canon_grade(g.get("raw_grade") or ""))
            if any(FIGURE_HEAD.search(str(h)) for h in hp):
                fig.append((uid, obj, tu, hp))
            else:
                nonfig_text[doc].add(nt)
    subjects = set()
    for uid, obj, tu, hp in fig:
        subjects.add(kg.iri(uid, tu["text_unit_id"]))
        subjects.update(kg.iri(uid, na["assertion_id"]) for na in tu.get("normative_assertions", []))
    triples = kg.triples_for(subjects)

    recs = []
    for uid, obj, tu, hp in fig:
        src = obj["source"]
        doc = src.get("document_sha256") or ""
        verb = (tu.get("verbatim_text") or "").strip()
        ntext = C.norm_text(verb)
        nas = tu.get("normative_assertions", [])
        present = [n for n in nas if n.get("recommendation_status") == "PRESENT"]
        pages = list(src.get("page_ids") or [])
        tu_tr = triples.get(kg.iri(uid, tu["text_unit_id"]), set())
        ocr_support, page_ok = 0.0, False
        if len(pages) == 1:
            txt = ocr.text(pages[0])
            page_ok = bool(txt) and image_exists(pages[0])
            ocr_support = C.shingle_recall(verb, C.norm_text(txt), sc["shingle_n"]) if txt else 0.0
        sid = T.statement_id(doc, verb)
        for na in nas:
            node = f"{uid}/{na['assertion_id']}"
            na_tr = triples.get(kg.iri(uid, na["assertion_id"]), set())
            reasons = [r for r in head_reasons(hp) if r != "no_figure_head"]
            if na.get("recommendation_status") != "PRESENT":
                reasons.append("recommendation_status_not_present")
            graph_ok = (("recommendationStatus", '"PRESENT"') in na_tr
                        and ("hasNormativeAssertion", f"<{kg.iri(uid, na['assertion_id'])}>") in tu_tr
                        and any(p == "verbatimText" and C.norm_text(nt_literal(o) or "") == ntext for p, o in tu_tr))
            if not graph_ok and na.get("recommendation_status") == "PRESENT":
                reasons.append("step3_triples_absent_or_different")
            if len(pages) != 1:
                reasons.append("not_exactly_one_page")
            elif not page_ok:
                reasons.append("page_image_or_ocr_missing")
            if len(verb.split()) < sc["min_tokens"]:
                reasons.append("fewer_than_six_tokens")
            if page_ok and ocr_support < sc["min_ocr_shingle_recall"]:
                reasons.append("ocr_support_below_threshold")
            if ntext in nonfig_text[doc]:
                reasons.append("same_text_as_non_figure_statement_in_document")
            if sid in blocked:
                reasons.append("statement_used_in_main_tasks")
            # task directions that the graph carries without guessing
            derivable, why = {}, {}
            for t in ("entity_target", "entity_condition"):
                labs, w = role_labels(t, uid, na, tu, na_tr, kg)
                if labs:
                    derivable[t] = {"reference": labs, "grading_system": None}
                else:
                    why[t] = w
            for t in ("cor", "loe"):
                raw, system, w = grade_value(t, na, tu, na_tr)
                if raw and len(text_grades[(ntext, GRADE_PRED[t][0])]) > 1:
                    raw, w = None, "same_text_carries_conflicting_grades"
                if raw:
                    derivable[t] = {"reference": raw, "grading_system": system}
                else:
                    why[t] = w
            if not derivable:
                reasons.append("no_task_direction_in_graph")
            pop, _ = [], None
            pop_ids = list(na.get("population_entity_ids") or [])
            pop_graph = {o for p, o in na_tr if p == "hasPopulationEntity"}
            if pop_ids and pop_graph == {f"<{kg.iri(uid, i)}>" for i in pop_ids}:
                pop = K.KG.labels(tu, pop_ids)
            structured = {k.replace("_entity_ids", ""): K.KG.labels(tu, na.get(k) or []) for k in K.ROLE_FIELDS.values()}
            structured.update(direction=na.get("direction"), deontic_force=na.get("deontic_force"), operation=na.get("operation"),
                              recommendation_status=na.get("recommendation_status"), relation_confidence=na.get("relation_confidence"))
            grades = [{k: g.get(k) for k in ("grade_record_id", "grade_dimension", "raw_grade", "grading_system_name")}
                      for g in tu.get("source_grade_records", []) if g.get("grade_record_id") in set(na.get("source_grade_record_ids") or [])]
            recs.append({"node": node, "unit_id": uid, "text_unit_id": tu["text_unit_id"], "assertion_id": na["assertion_id"],
                         "doc_id": doc, "document_key": src.get("document_key"), "page_ids": pages, "header_path": hp,
                         "verbatim_text": verb, "verbatim_sha256": C.sha256_text(verb), "statement_id": sid,
                         "ocr_support": round(ocr_support, 3), "present_assertions_in_text_unit": len(present),
                         "derivable": derivable, "not_derivable": why, "population": pop, "structured": structured,
                         "linked_grades": grades, "reasons": reasons, "flags": [],
                         "other_docs_same_text": sorted(text_docs[ntext] - {doc})})

    # de-duplication by document and normalised text; a text on several figure pages is not clearly derivable
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in recs:
        if not r["reasons"]:
            groups[r["statement_id"]].append(r)
    for sid, g in groups.items():
        several_pages = len({r["page_ids"][0] for r in g}) > 1
        for r in g:
            clear = (r["present_assertions_in_text_unit"] == 1 and "entity_target" in r["derivable"]
                     and bool(r["population"] or "entity_condition" in r["derivable"]) and not several_pages)
            r["tier"] = 0 if clear else 1
            if several_pages:
                r["flags"].append("same_text_on_several_figure_pages")
            if r["present_assertions_in_text_unit"] > 1:
                r["flags"].append("text_unit_has_multiple_assertions")
            if r["other_docs_same_text"]:
                r["flags"].append("same_statement_in_other_document")
        g.sort(key=lambda r: rank_key(seed, r))
        for r in g[1:]:
            r["reasons"].append("duplicate_text_in_document")
            r["duplicate_of"] = g[0]["node"]
    for r in recs:
        r["verdict"] = "excluded" if r["reasons"] else "eligible"
    return recs


def select(recs: list[dict[str, Any]], cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Up to `statements_per_page` ranked work items per image page; ids FIG-NNNN in page and rank order."""
    by_page: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in recs:
        if r["verdict"] == "eligible":
            by_page[r["page_ids"][0]].append(r)
    items, n = [], 0
    for page in sorted(by_page):
        ranked = sorted(by_page[page], key=lambda r: rank_key(seed, r))
        for rank, r in enumerate(ranked, 1):
            r["page_rank"] = rank
            if rank > cfg["screen"]["statements_per_page"]:
                continue
            n += 1
            task = pick_task(seed, r["statement_id"], sorted(r["derivable"]))
            r["qid"], r["task_type"] = f"FIG-{n:04d}", task
            ev = {"unit_id": r["unit_id"], "text_unit_id": r["text_unit_id"], "node": r["node"],
                  "verbatim_text": r["verbatim_text"], "verbatim_sha256": r["verbatim_sha256"], "header_path": r["header_path"],
                  "doc_id": r["doc_id"], "document_key": r["document_key"], "kg_page_ids": r["page_ids"],
                  "ocr_page_id_heuristic": page, "ocr_support": r["ocr_support"], "ocr_row_grade": None,
                  "ocr_best_other_page_in_doc": None, "structured": r["structured"], "linked_grades": r["linked_grades"]}
            items.append({"qid": r["qid"], "origin": "kg_figure", "brink_id": None, "family_id": None, "task_type": task,
                          "derived": f"figure_statement_rank_{rank}_of_{len(ranked)}", "kg_reference": r["derivable"][task]["reference"],
                          "grading_system": r["derivable"][task]["grading_system"], "evidence": [ev],
                          "statement_ids": [r["statement_id"]], "hops_declared": 1, "evidence_statements_required": 1,
                          "rule_kind": None, "audit_flags": sorted(set(r["flags"] + (["clearly_derivable"] if r["tier"] == 0 else []))),
                          "page_id": page, "page_rank": rank})
    return items


# ---------------------------------------------------------------- LLM stages and assembly
def source_filter(item: dict[str, Any], v: dict[str, Any]) -> dict[str, Any]:
    f = S.apply(item, v)
    for variant in ("expert", "patient"):
        if GRAPHIC_HINT.search(v[f"question_{variant}"]):
            f[variant]["hard"] = sorted(set(f[variant]["hard"] + ["refers_to_graphic"]))
    f["pass"] = not f["expert"]["hard"] and not f["patient"]["hard"]
    return f


def complete(c: dict[str, Any] | None, n_models: int) -> bool:
    return bool(c) and c["n_graded_expert"] == n_models and c["n_graded_patient"] == n_models


def assemble(run_id: str, items, vres, filt, cb, n_models: int) -> tuple[list[dict], list[dict]]:
    """First-ranked surviving item of every page becomes the candidate; everything else is rejected with reasons."""
    cands, rejected, taken = [], [], {}
    for it in sorted(items, key=lambda i: (i["page_id"], i["page_rank"])):
        v, f, c = vres.get(it["qid"]), filt.get(it["qid"]), cb.get(it["qid"])
        base = {"qid": it["qid"], "origin": it["origin"], "brink_id": None, "page_id": it["page_id"], "page_rank": it["page_rank"]}
        if not v or not v.get("viable"):
            rejected.append({**base, "stage": "verbalize", "reasons": (v or {}).get("issues") or ["not_verbalized"]})
            continue
        if not f or not f["pass"]:
            rejected.append({**base, "stage": "source_filter", "reasons": sorted(set(f["expert"]["hard"] + f["patient"]["hard"])) if f else ["not_filtered"]})
            continue
        if not complete(c, n_models):
            rejected.append({**base, "stage": "closed_book", "reasons": ["closed_book_incomplete"]})
            continue
        if c["trivial_3of3"]:
            rejected.append({**base, "stage": "closed_book", "reasons": ["solved_by_3_of_3_closed_book_models"]})
            continue
        if it["page_id"] in taken:
            rejected.append({**base, "stage": "page_selection", "reasons": ["page_already_represented"], "kept": taken[it["page_id"]]})
            continue
        taken[it["page_id"]] = it["qid"]
        page = it["page_id"]
        rec = {"qid": it["qid"], "origin": it["origin"], "brink_id": None, "family_id": None, "task_type": it["task_type"],
               "derived": it["derived"], "answer_type": P.ANSWER_TYPE[it["task_type"]], "expected_behavior": "answer",
               "question_expert": v["question_expert"], "question_patient": v["question_patient"],
               "reference_answer": v["reference_answer"], "reference_answer_patient": v["reference_answer_patient"],
               "accepted_variants": v["accepted_variants"], "kg_reference": it["kg_reference"], "grading_system": it["grading_system"],
               "evidence": it["evidence"], "statement_ids": it["statement_ids"], "doc_ids": [it["evidence"][0]["doc_id"]],
               "hops_declared": it["hops_declared"], "evidence_statements_required": 1, "rule_kind": None, "absence_probe": None,
               "flags": sorted(set(it["audit_flags"])),
               "source_filter": {"expert_soft": f["expert"]["soft"], "patient_soft": f["patient"]["soft"]},
               "closed_book": c,
               "verbalization": {k: v["verbalization"][k] for k in ("request_id", "round", "model_requested", "model_returned", "provider", "request_sha256")},
               "image_verification": {"status": "pending", "page_ids_to_check": [page], "image_files": [f"data/images/{page}.webp"],
                                      "checklist": CHECKLIST[it["task_type"]], "verified_by": None, "verdict": None},
               "truth_status": "KG-derived candidate, not verified against the original page image",
               "run_id": run_id, "protocol": PROTOCOL_VERSION}
        rec["record_sha256"] = C.sha256_text(json.dumps(rec, sort_keys=True, ensure_ascii=False))
        cands.append(rec)
    return cands, rejected


def check_freeze() -> dict[str, str]:
    """Fail closed unless every frozen file has the SHA-256 recorded in protocols/P1-figures-repo.sha256."""
    want = {}
    for line in FREEZE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            want[name.strip()] = h
    missing = [f for f in FROZEN_FILES if f not in want]
    changed = [f for f in want if C.sha256_file(C.REPO / f) != want[f]]
    if missing or changed:
        raise RuntimeError(f"freeze check failed; not listed: {missing}; changed since freeze: {changed}")
    return want


def publish(out_dir: pathlib.Path, run_dir: pathlib.Path, files: dict[str, pathlib.Path]) -> dict[str, str]:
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
                             "run_dir": str(run_dir.relative_to(C.REPO))})
    return hashes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=None, help="pilot: first N image pages only; outputs stay in the run dir")
    ap.add_argument("--offline", action="store_true", help="stop after the deterministic stages (no network)")
    a = ap.parse_args()
    cfg = json.loads(json.dumps(CONFIG))
    seed, n_models = cfg["seed"], len(cfg["closed_book"])
    frozen = check_freeze()
    run_dir = C.RUNS / ("questions-figures-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + a.tag)
    run_dir.mkdir(parents=True, exist_ok=False)
    out_dir = (run_dir / "out") if a.limit else BUILD_FIG
    t_start = time.time()
    blocked, main_info = main_statement_ids()
    manifest: dict[str, Any] = {
        "run_id": run_dir.name, "protocol": PROTOCOL_VERSION, "started": C.utcnow(), "args": vars(a), "config": cfg,
        "git": C.git_state(), "code_sha256": C.code_hashes(), "frozen_sha256": frozen, "freeze_file_sha256": C.sha256_file(FREEZE),
        "hardware": C.hardware(),
        "inputs": {"kg_zip_sha256": C.sha256_file(C.KG_ZIP), "ocr_manifest_sha256": C.sha256_file(C.OCR_MANIFEST),
                   "style_docx_sha256": C.sha256_file(C.STYLE_DOCX) if C.STYLE_DOCX.exists() else None,
                   "protocol_sha256": C.sha256_file(PROTOCOL), **main_info},
        "prompt_sha256": {"verbalize_system": C.sha256_text(V.SYSTEM), "closed_book_system": C.sha256_text(F.CB_SYSTEM),
                          "judge_system": C.sha256_text(F.JUDGE_SYSTEM)},
        "cost_tracking": "none; cost, price and billing fields are stripped from provider responses before storage",
        "aborts": [], "stages": {}}
    C.write_json(run_dir / "manifest.json", manifest)

    def save():
        manifest["ended"] = C.utcnow()
        manifest["seconds_total"] = round(time.time() - t_start, 1)
        C.write_json(run_dir / "manifest.json", manifest, overwrite=True)

    cnt = collections.Counter
    try:
        with C.StageTimer(run_dir, "01_screen"):
            recs = screen(K.KG(), K.OCR(), lambda pid: (C.IMAGES / f"{pid}.webp").exists(), blocked, cfg, seed)
            C.write_jsonl(run_dir / "01_screen" / "screened.jsonl", recs)
            ok = [r for r in recs if r["verdict"] == "eligible"]
            manifest["stages"]["screen"] = {
                "assertions_under_figure_heads": len(recs), "eligible_statements": len(ok),
                "exclusion_reasons": cnt(x for r in recs for x in r["reasons"]),
                "eligible_pages": len({r["page_ids"][0] for r in ok}), "eligible_documents": len({r["doc_id"] for r in ok}),
                "eligible_clearly_derivable": sum(r["tier"] == 0 for r in ok),
                "derivable_directions": cnt(t for r in ok for t in r["derivable"])}
        with C.StageTimer(run_dir, "02_select"):
            items = select(recs, cfg, seed)
            if a.limit:
                keep = sorted({i["page_id"] for i in items})[: a.limit]
                items = [i for i in items if i["page_id"] in keep]
            C.write_jsonl(run_dir / "02_select" / "items.jsonl", items)
            manifest["stages"]["select"] = {"items": len(items), "pages": len({i["page_id"] for i in items}),
                                           "task_types": cnt(i["task_type"] for i in items),
                                           "rank1_task_types": cnt(i["task_type"] for i in items if i["page_rank"] == 1),
                                           "rank1_clearly_derivable": sum("clearly_derivable" in i["audit_flags"] for i in items if i["page_rank"] == 1)}
        if len({i["qid"] for i in items}) != len(items):
            raise ValueError("duplicate qid")
        save()
        if a.offline:
            print(json.dumps(manifest["stages"], indent=1))
            return

        all_models = [cfg["verbalizer"]["id"], cfg["judge"]["id"]] + [m["id"] for m in cfg["closed_book"]]
        manifest["models"] = C.fetch_model_metadata(all_models)
        if manifest["models"]["_missing"]:
            raise RuntimeError(f"models not in catalogue: {manifest['models']['_missing']}")
        mk = lambda stage: C.LLMClient(run_dir / stage / "raw.jsonl", seed=seed, max_workers=cfg["workers"],
                                       max_attempts=cfg["max_attempts"], timeout=cfg["timeout_s"],
                                       max_requests=cfg["max_requests"][stage.split("_", 1)[1]], data_collection=cfg["data_collection"])
        style = V.load_style_examples()
        manifest["style_examples_loaded"] = len(style)
        vkw = dict(style=style, reasoning_effort=cfg["verbalizer"]["reasoning_effort"], max_tokens=cfg["verbalizer"]["max_tokens"])
        by_qid = {i["qid"]: i for i in items}

        vcl = mk("05_verbalize")
        with C.StageTimer(run_dir, "05_verbalize", {"n": len(items)}):
            vres = {v["qid"]: v for v in V.run(items, vcl, cfg["verbalizer"]["id"], **vkw)}
        filt = {q: source_filter(by_qid[q], v) for q, v in vres.items() if v["viable"]}
        C.write_jsonl(run_dir / "05_verbalize" / "round1.jsonl", list(vres.values()))
        C.write_jsonl(run_dir / "06_source_filter" / "round1.jsonl", list(filt.values()))
        need = [q for q, f in filt.items() if not f["pass"]]
        if need:
            repairs = {q: {"previous": {k: vres[q][k] for k in ("question_expert", "question_patient", "reference_answer")},
                           "violations": {"question_expert": filt[q]["expert"]["hard"], "question_patient": filt[q]["patient"]["hard"]}} for q in need}
            with C.StageTimer(run_dir, "05_verbalize_repair", {"n": len(need)}):
                r2 = V.run([by_qid[q] for q in need], vcl, cfg["verbalizer"]["id"], round_id=2, repairs=repairs, **vkw)
            C.write_jsonl(run_dir / "05_verbalize" / "round2.jsonl", r2)
            f2 = []
            for v in r2:
                if v["viable"]:
                    vres[v["qid"]] = v
                    filt[v["qid"]] = source_filter(by_qid[v["qid"]], v)
                    f2.append(filt[v["qid"]])
            C.write_jsonl(run_dir / "06_source_filter" / "round2.jsonl", f2)
        manifest["stages"]["verbalize"] = {"items": len(items), "viable": sum(v["viable"] for v in vres.values()),
                                          "source_filter_pass": sum(f["pass"] for f in filt.values()), "repair_attempts": len(need),
                                          "requests_sent": vcl.requests_sent,
                                          "hard_violations": cnt(x for f in filt.values() for x in f["expert"]["hard"] + f["patient"]["hard"])}
        save()

        passed = [dict(vres[q], task_type=by_qid[q]["task_type"], kg_reference=by_qid[q]["kg_reference"])
                  for q, f in filt.items() if f["pass"] and vres[q]["viable"]]
        cb_in = F.closed_book_inputs(passed)
        C.write_jsonl(run_dir / "07_closed_book" / "inputs.jsonl", cb_in)
        ccl = mk("07_closed_book")
        with C.StageTimer(run_dir, "07_closed_book", {"questions": len(cb_in), "models": n_models}):
            answers = F.run_closed_book(cb_in, ccl, cfg["closed_book"], max_tokens=cfg["closed_book_max_tokens"])
        jcl = mk("08_judge")
        with C.StageTimer(run_dir, "08_judge"):
            F.run_judge(answers, {p["qid"]: p for p in passed}, jcl, cfg["judge"], max_tokens=cfg["judge"]["max_tokens"])
        C.write_jsonl(run_dir / "07_closed_book" / "answers_graded.jsonl", answers)
        cb = F.summarize(answers, cfg["closed_book"])
        manifest["stages"]["closed_book"] = {
            "questions": len(cb_in), "requests_sent": ccl.requests_sent, "judge_requests_sent": jcl.requests_sent,
            "answers_ok": sum(x["ok"] for x in answers), "answers_failed": sum(not x["ok"] for x in answers),
            "ungraded": sum(x.get("correct") is None for x in answers),
            "complete_both_variants": sum(complete(c, n_models) for c in cb.values()),
            "n_correct_expert_hist": cnt(str(c["n_correct_expert"]) for c in cb.values() if complete(c, n_models)),
            "trivial_3of3": sum(c["trivial_3of3"] for c in cb.values())}
        save()

        with C.StageTimer(run_dir, "09_assemble"):
            cands, rejected = assemble(run_dir.name, items, vres, filt, cb, n_models)
            od = run_dir / "09_assemble"
            C.write_jsonl(od / "candidates.jsonl", cands)
            C.write_jsonl(od / "rejected.jsonl", rejected)
            pages_all = {i["page_id"] for i in items}
            summ = {"candidates": len(cands), "pages_with_items": len(pages_all),
                    "pages_without_candidate": len(pages_all - {c["image_verification"]["page_ids_to_check"][0] for c in cands}),
                    "unique_pages": len({c["image_verification"]["page_ids_to_check"][0] for c in cands}),
                    "documents": len({d for c in cands for d in c["doc_ids"]}),
                    "by_task_type": cnt(c["task_type"] for c in cands), "by_page_rank": cnt(c["derived"].split("_of_")[0] for c in cands),
                    "clearly_derivable": sum("clearly_derivable" in c["flags"] for c in cands),
                    "rejected": len(rejected), "rejected_by_stage": cnt(r["stage"] for r in rejected),
                    "closed_book_n_correct_expert": cnt(str(c["closed_book"]["n_correct_expert"]) for c in cands),
                    "closed_book_n_correct_patient": cnt(str(c["closed_book"]["n_correct_patient"]) for c in cands),
                    "pilot": bool(a.limit)}
            C.write_json(od / "summary.json", summ)
            manifest["stages"]["assemble"] = summ
            manifest["outputs_sha256"] = publish(out_dir, run_dir, {
                "candidates.jsonl": od / "candidates.jsonl", "rejected.jsonl": od / "rejected.jsonl",
                "audit.jsonl": run_dir / "01_screen" / "screened.jsonl", "summary.json": od / "summary.json"})
            manifest["out_dir"] = str(out_dir)
    except BaseException as e:
        manifest["aborts"].append({"ts": C.utcnow(), "error": repr(e)})
        save()
        raise
    save()
    print(json.dumps({"run_dir": str(run_dir), "out_dir": str(out_dir), "stages": manifest["stages"]}, indent=1))


if __name__ == "__main__":
    main()
