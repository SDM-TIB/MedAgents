"""S6 · Stage 1 · Source 1 BRINK · Step 3 of 3 · Turn audited rows into usable question tasks (188 → 156).

Called by run_text_questions.py. Output: <run>/02_tasks/items.jsonl, excluded.jsonl.

Deterministic. No LLM. Items that cannot yield a meaningful question are
excluded here with explicit reasons instead of being passed on.
"""
from __future__ import annotations

import pathlib
from typing import Any

from step1.s6_question_set.shared import common as C

EXCLUDE_FLAGS = {"not_a_recommendation": "statement is not a recommendation",
                 "fragment_statement": "statement shorter than six tokens",
                 "duplicate_task": "same statement and task as another candidate",
                 "same_statement_carries_conflicting_grades": "identical statement carries different grades elsewhere in the KG"}


def qid_for(brink_id: str) -> str:
    return f"BRINK-{int(brink_id):04d}" if str(brink_id).isdigit() else str(brink_id)


def statement_id(doc_id: str, text: str) -> str:
    return C.sha256_text((doc_id or "") + "\n" + C.norm_text(text))[:16]


def evidence_from_audit(r: dict[str, Any]) -> dict[str, Any]:
    return {"unit_id": r["unit_id"], "text_unit_id": r["text_unit_id"], "node": r["question_node"],
            "verbatim_text": r["verbatim_text"], "verbatim_sha256": r["verbatim_sha256"],
            "header_path": r.get("header_path") or [], "doc_id": r["doc_id"], "document_key": r["document_key"],
            "kg_page_ids": r["page_ids"], "ocr_page_id_heuristic": r.get("evidence_page_id_heuristic"),
            "ocr_support": r.get("ocr_support"), "ocr_row_grade": r.get("ocr_row_grade"),
            "ocr_best_other_page_in_doc": r.get("ocr_best_other_page_in_doc"),
            "structured": r["task"].get("structured"), "linked_grades": r.get("linked_grades") or []}


def build(run_dir: pathlib.Path) -> dict[str, Any]:
    run_dir = pathlib.Path(run_dir)
    audit = C.read_jsonl(run_dir / "01_audit" / "audit.jsonl")
    items, excluded = [], []
    for r in audit:
        qid = qid_for(r["brink_id"])
        reasons = list(r["fails"]) if r["verdict"] == "fail" else []
        reasons += [f for f in r.get("flags", []) if f in EXCLUDE_FLAGS]
        task = r.get("task", {})
        ttype = task.get("type")
        derived = None
        reference: Any = task.get("reference")
        if not reasons and ttype == "direction":
            # 'FOR' is the answer of all direction questions: no information. Re-task to the
            # recommended intervention, which the same assertion carries.
            targets = (task.get("structured") or {}).get("target") or []
            if targets:
                ttype, reference, derived = "entity_target", targets, "retasked_from_direction"
            else:
                reasons.append("direction_only_and_no_target_entity")
        if not reasons and ttype and ttype.startswith("entity") and not reference:
            reasons.append("no_entity_reference_in_text_unit")
        if reasons:
            excluded.append({"qid": qid, "brink_id": r["brink_id"], "stage": "tasks", "reasons": sorted(set(reasons)),
                             "duplicate_of": r.get("duplicate_of")})
            continue
        ev = evidence_from_audit(r)
        grading = None
        if ttype in ("cor", "loe"):
            grading = (task.get("grading_systems") or [None])[0]
        items.append({"qid": qid, "origin": "brink", "brink_id": r["brink_id"], "family_id": r.get("family_id"),
                      "task_type": ttype, "derived": derived, "kg_reference": reference, "grading_system": grading,
                      "evidence": [ev], "statement_ids": [statement_id(r["doc_id"], r["verbatim_text"])],
                      "hops_declared": r["hops"]["declared"], "evidence_statements_required": 1,
                      "rule_kind": r["hops"]["rule_kind"], "audit_flags": r["flags"]})
    # second de-duplication after re-tasking (direction -> entity_target may now collide)
    seen: dict[tuple, str] = {}
    kept = []
    for it in items:
        k = (it["statement_ids"][0], it["task_type"])
        if k in seen:
            excluded.append({"qid": it["qid"], "brink_id": it["brink_id"], "stage": "tasks",
                             "reasons": ["duplicate_task_after_retasking"], "duplicate_of": seen[k]})
        else:
            seen[k] = it["qid"]
            kept.append(it)
    out = run_dir / "02_tasks"
    C.write_jsonl(out / "items.jsonl", kept)
    C.write_jsonl(out / "excluded.jsonl", excluded)
    import collections
    summ = {"items": len(kept), "excluded": len(excluded),
            "task_types": collections.Counter(i["task_type"] for i in kept),
            "derived": collections.Counter(str(i["derived"]) for i in kept),
            "exclusion_reasons": collections.Counter(x for e in excluded for x in e["reasons"])}
    C.write_json(out / "summary.json", summ)
    return summ
