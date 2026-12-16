"""S6 · Stage 1 · Source 2 · Two-statement seeds: two graph statements on different pages of one document (43).

Own construction, not BRINK. Called by run_text_questions.py. Output: <run>/03_multihop/items.jsonl.

Two patterns (both restricted to one document so a family split stays clean):

  mh_compare  the same intervention receives different classes of recommendation
              in two settings; answering needs both statements.
  mh_bridge   statement A singles out an intervention; statement B, elsewhere,
              gives a recommendation for patients receiving that intervention.

The pairing is a string heuristic on KG entity labels. A seed is a hypothesis
that the two statements relate as claimed; the verbalizer may reject it and the
original page images must confirm both statements.
"""
from __future__ import annotations

import collections
import pathlib
import random
import re
from typing import Any

from step1.s6_question_set.shared import common as C
from step1.s6_question_set.shared import graph as K
from step1.s6_question_set.stage1_sources.source1_brink.step3_tasks import statement_id

ORDER = {"I": 3, "IIa": 2, "IIb": 1, "III": 0}
GENERIC = {"treatment", "therapy", "management", "surgery", "intervention", "medication", "drugs", "testing",
           "evaluation", "assessment", "follow up", "screening", "exercise", "monitoring", "treatment options"}


def collect(kg: K.KG) -> list[dict[str, Any]]:
    out, seen = [], set()
    for uid in sorted(kg.units):
        obj = kg.units[uid]
        src = obj.get("source", {})
        for tu in obj.get("text_units", []):
            text = (tu.get("verbatim_text") or "").strip()
            if not 8 <= len(text.split()) <= 90:
                continue
            ents = {e["entity_id"]: e for e in tu.get("entities", [])}
            for na in tu.get("normative_assertions", []):
                if na.get("recommendation_status") != "PRESENT" or len(tu.get("normative_assertions", [])) != 1:
                    continue
                gids = set(na.get("source_grade_record_ids") or [])
                cors = {K.canon_grade(g.get("raw_grade") or "") for g in tu.get("source_grade_records", [])
                        if g.get("grade_record_id") in gids and g.get("grade_dimension") == "CLASS_OF_RECOMMENDATION"}
                if len(cors) != 1 or next(iter(cors)) not in ORDER:
                    continue
                tg = [ents[i] for i in (na.get("target_entity_ids") or []) if i in ents]
                tlabels = sorted({C.norm_text(e.get("surface_form") or "") for e in tg
                                  if e.get("entity_type") in ("MEDICATION", "PROCEDURE_OR_INTERVENTION")})
                key = (src.get("document_sha256"), C.norm_text(text))
                if key in seen or len(src.get("page_ids") or []) != 1:
                    continue
                seen.add(key)
                ctx = [C.norm_text(ents[i].get("surface_form") or "") for f in ("population_entity_ids", "condition_entity_ids")
                       for i in (na.get(f) or []) if i in ents]
                out.append({"unit_id": uid, "text_unit_id": tu["text_unit_id"], "node": f"{uid}/{na['assertion_id']}",
                            "verbatim_text": text, "verbatim_sha256": C.sha256_text(text),
                            "header_path": (tu.get("locator") or {}).get("header_path") or [],
                            "doc_id": src.get("document_sha256"), "document_key": src.get("document_key"),
                            "kg_page_ids": src.get("page_ids") or [], "cor": next(iter(cors)),
                            "targets": tlabels, "context": ctx,
                            "structured": {"target": K.KG.labels(tu, na.get("target_entity_ids") or []),
                                           "population": K.KG.labels(tu, na.get("population_entity_ids") or []),
                                           "condition": K.KG.labels(tu, na.get("condition_entity_ids") or []),
                                           "direction": na.get("direction")},
                            "linked_grades": [{k: g.get(k) for k in ("grade_record_id", "grade_dimension", "raw_grade", "grading_system_name")}
                                              for g in tu.get("source_grade_records", []) if g.get("grade_record_id") in gids]})
    return out


def _ok_label(lab: str) -> bool:
    return len(lab) >= 4 and lab not in GENERIC and not re.fullmatch(r"[a-z]{1,3}", lab)


def build(run_dir: pathlib.Path, *, seed: int, n_compare: int, n_bridge: int, per_doc: int, id_prefix: str = "MH") -> dict[str, Any]:
    kg = K.KG()
    ocr = K.OCR()
    stmts = collect(kg)
    rng = random.Random(seed)
    by_doc_target: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
    for s in stmts:
        if len(s["targets"]) == 1 and _ok_label(s["targets"][0]):
            by_doc_target[(s["doc_id"], s["targets"][0])].append(s)
    compare = []
    for (doc, t), group in sorted(by_doc_target.items()):
        pairs = [(a, b) for i, a in enumerate(group) for b in group[i + 1:]
                 if a["cor"] != b["cor"] and a["kg_page_ids"] != b["kg_page_ids"]]
        if pairs:
            compare.append(rng.choice(pairs))
    bridge = []
    by_doc: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for s in stmts:
        by_doc[s["doc_id"]].append(s)
    for doc in sorted(by_doc):
        cands = []
        for a in by_doc[doc]:
            if len(a["targets"]) != 1 or not _ok_label(a["targets"][0]) or len(a["targets"][0].split()) < 2:
                continue
            t = a["targets"][0]
            for b in by_doc[doc]:
                if b is a or b["kg_page_ids"] == a["kg_page_ids"] or not b["targets"] or t in b["targets"]:
                    continue
                if any(re.search(rf"\b{re.escape(t)}\b", c) for c in b["context"]):
                    cands.append((a, b))
        if cands:
            rng.shuffle(cands)
            bridge.extend(cands[:per_doc])

    def take(pairs, n):
        rng.shuffle(pairs)
        cnt: dict[str, int] = collections.Counter()
        out = []
        for a, b in pairs:
            if cnt[a["doc_id"]] >= per_doc or len(out) >= n:
                continue
            cnt[a["doc_id"]] += 1
            out.append((a, b))
        return out

    items = []

    def ev(s):
        pid = s["kg_page_ids"][0]
        txt = ocr.text(pid)
        e = {k: s[k] for k in ("unit_id", "text_unit_id", "node", "verbatim_text", "verbatim_sha256", "header_path", "doc_id",
                               "document_key", "kg_page_ids", "structured", "linked_grades")}
        e.update(ocr_page_id_heuristic=pid, ocr_support=round(C.shingle_recall(s["verbatim_text"], C.norm_text(txt or "")), 3),
                 image_exists=(C.IMAGES / f"{pid}.webp").exists())
        return e

    for kind, pairs in (("mh_compare", take(compare, n_compare)), ("mh_bridge", take(bridge, n_bridge))):
        for a, b in pairs:
            ea, eb = ev(a), ev(b)
            if min(ea["ocr_support"], eb["ocr_support"]) < 0.8 or not (ea["image_exists"] and eb["image_exists"]):
                continue
            ref: Any
            if kind == "mh_compare":
                ref = {"intervention": a["targets"][0], "cor_a": a["cor"], "cor_b": b["cor"],
                       "stronger": "A" if ORDER[a["cor"]] > ORDER[b["cor"]] else "B"}
            else:
                ref = {"bridge_intervention": a["targets"][0], "answer_candidates": b["structured"]["target"], "cor_a": a["cor"], "cor_b": b["cor"]}
            items.append({"qid": f"{id_prefix}-{len(items) + 1:04d}", "origin": "kg_multihop", "brink_id": None, "family_id": None,
                          "task_type": kind, "derived": "kg_pairing_heuristic", "kg_reference": ref, "grading_system": None,
                          "evidence": [ea, eb],
                          "statement_ids": [statement_id(a["doc_id"], a["verbatim_text"]), statement_id(b["doc_id"], b["verbatim_text"])],
                          "hops_declared": 2, "evidence_statements_required": 2, "rule_kind": None,
                          "audit_flags": ["pairing_is_string_heuristic", "not_from_brink"]
                          + (["second_statement_may_be_found_without_first"] if kind == "mh_bridge" else [])})
    out = pathlib.Path(run_dir) / "03_multihop"
    C.write_jsonl(out / "items.jsonl", items)
    summ = {"statements_indexed": len(stmts), "compare_pairs_available": len(compare), "bridge_pairs_available": len(bridge),
            "items": collections.Counter(i["task_type"] for i in items), "documents": len({i["evidence"][0]["doc_id"] for i in items}),
            "params": {"seed": seed, "n_compare": n_compare, "n_bridge": n_bridge, "per_doc": per_doc}}
    C.write_json(out / "summary.json", summ)
    return summ
