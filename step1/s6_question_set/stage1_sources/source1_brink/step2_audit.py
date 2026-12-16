"""S6 · Stage 1 · Source 1 BRINK · Step 2 of 3 · Audit the anchored rows against the graph and the page OCR.

Called by run_text_questions.py. Output: <run>/01_audit/audit.jsonl and summary.json.

The audit re-resolves every resolved BRINK candidate from the raw TSV row and the
Level-4 JSON, independently of the resolver that wrote the input, and checks

  R1  unit/node mapping (including ambiguous short unit names),
  R2  agreement with the resolved input record (text, pages),
  R3  the BRINK answer against the node's own linked records,
  R4  every grounding triple against the step-3 N-Triples graph,
  R5  how many distinct text units / pages the grounding really touches,
  R6  page existence, image existence and lexical support in the page OCR,
  R7  deterministic semantic-viability heuristics.

Everything here is a measurement on the KG and OCR artefacts. None of it is a
check against the original page image, and the KG is not treated as truth.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import re
from typing import Any

from step1.s6_question_set.shared import common as C
from step1.s6_question_set.shared.graph import (IRI_KIND, KG, OCR, ROLE_FIELDS, COR_TOKENS, LOE_TOKENS, DIM,
    UNIT_NODE_RE, canon_grade, find_node, obj_matches, parse_list, rule_kind)


def load_rows(prior: list[dict[str, Any]], tsv_path: pathlib.Path | None) -> dict[str, dict[str, Any]]:
    """Per candidate: question, answer, rule, grounding, hops. The raw BRINK TSV is used when it
    has the id; otherwise the candidate record itself supplies the fields."""
    tsv: dict[str, dict[str, Any]] = {}
    if tsv_path and pathlib.Path(tsv_path).exists():
        with open(tsv_path, newline="", encoding="utf-8") as f:
            tsv = {r["id"]: r for r in csv.DictReader(f, delimiter="\t")}
    rows = {}
    for c in prior:
        bid = str(c["brink_id"])
        if bid in tsv:
            rows[bid] = dict(tsv[bid], _row_source="brink_tsv")
            continue
        as_list = lambda v: v if isinstance(v, str) else repr(list(v or []))
        rows[bid] = {"id": bid, "question": c["raw_question"], "answer": as_list(c.get("raw_answer")),
                     "rule": as_list(c.get("rule")), "grounding": as_list(c.get("grounding")),
                     "hops": str(c.get("hops", 1)), "rule_index": c.get("rule_index"), "_row_source": "candidate_record"}
    return rows


def audit(run_dir: pathlib.Path, input_path: pathlib.Path = C.BRINK_RESOLVED,
          tsv_path: pathlib.Path | None = C.BRINK_TSV) -> dict[str, Any]:
    out_dir = pathlib.Path(run_dir) / "01_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    kg, ocr = KG(), OCR()
    prior = C.read_jsonl(input_path)
    ids = [str(c["brink_id"]) for c in prior]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate brink_id in input")
    raw = load_rows(prior, tsv_path)

    def mapper(name: str) -> str | None:
        m = kg.map_unit(name)
        return m[0] if len(m) == 1 else None

    # text index for duplicate / conflicting statements
    by_text: dict[str, list[tuple[str, str, str]]] = collections.defaultdict(list)
    for uid, obj in kg.units.items():
        for tu in obj.get("text_units", []):
            k = C.norm_text(tu.get("verbatim_text") or "")
            if len(k) > 30:
                by_text[k].append((uid, tu["text_unit_id"], obj["source"].get("document_sha256") or ""))

    subjects: set[str] = set()
    for c in prior:
        for u, n in UNIT_NODE_RE.findall(raw[str(c["brink_id"])]["grounding"]):
            uid = mapper(u)
            if uid and n.split("_")[0] in IRI_KIND:
                subjects.add(kg.iri(uid, n))
    triples = kg.triples_for(subjects)

    records = []
    for c in prior:
        row = raw[str(c["brink_id"])]
        flags: list[str] = []
        fails: list[str] = []
        q_nodes = UNIT_NODE_RE.findall(row["question"])
        u_q, n_q = q_nodes[0]
        maps = kg.map_unit(u_q)
        rec: dict[str, Any] = {"brink_id": str(c["brink_id"]), "family_id": c.get("family_id"), "row_source": row["_row_source"],
                               "rule_index": row.get("rule_index"), "hops_declared": int(row["hops"]),
                               "category_input": c["category"], "question_node": f"{u_q}/{n_q}",
                               "raw_question_sha256": C.sha256_text(row["question"]), "unit_candidates": maps}
        if len(maps) != 1:
            fails.append("unit_mapping_ambiguous" if maps else "unit_unresolved")
            rec.update(verdict="fail", fails=fails, flags=flags)
            records.append(rec)
            continue
        uid = maps[0]
        n = kg.node(uid, n_q)
        if not n:
            fails.append("node_unresolved")
            rec.update(verdict="fail", fails=fails, flags=flags)
            records.append(rec)
            continue
        tu, src = n["tu"], n["source"]
        verb = (tu.get("verbatim_text") or "").strip()
        rec.update(unit_id=uid, node_kind=n["kind"], text_unit_id=tu["text_unit_id"], verbatim_text=verb,
                   verbatim_sha256=C.sha256_text(verb), doc_id=src.get("document_sha256"),
                   document_key=src.get("document_key"), page_ids=src.get("page_ids") or [],
                   header_path=(tu.get("locator") or {}).get("header_path") or [],
                   title_or_context=src.get("title_or_context"),
                   kg_quality=n["unit"].get("quality", {}),
                   table_assessment={k: n["unit"].get("table_assessment", {}).get(k)
                                     for k in ("eligibility", "languages", "mixed_content", "suspected_duplicate")})
        # R2
        pn = c["resolved_node"]
        if (pn.get("verbatim_text") or "").strip() != verb or pn.get("mapped_unit_id") != uid:
            fails.append("input_resolution_disagrees")
        if sorted(c.get("page_ids") or []) != sorted(rec["page_ids"]):
            flags.append("input_page_ids_differ")

        # R3 answer check and task derivation
        rule = parse_list(row["rule"])[0]
        head = rule.partition("=>")[2].split()
        hp = head[1]
        answers = parse_list(row["answer"])
        na = n.get("na")
        grades = kg.linked_grades(n)
        task: dict[str, Any] = {"head_predicate": hp}
        if na is not None:
            task["structured"] = {k.replace("_entity_ids", ""): kg.labels(tu, na.get(k) or []) for k in ROLE_FIELDS.values()}
            task["structured"].update(direction=na.get("direction"), deontic_force=na.get("deontic_force"),
                                      operation=na.get("operation"), recommendation_status=na.get("recommendation_status"),
                                      relation_confidence=na.get("relation_confidence"))
            if na.get("recommendation_status") != "PRESENT":
                flags.append("not_a_recommendation")
        if hp in ("hasClassOfRecommendation", "hasLevelOfEvidence", "hasGradeValue"):
            dim = DIM.get(hp) or ("CLASS_OF_RECOMMENDATION" if "ClassOfRecommendation" in answers[0] else "LEVEL_OF_EVIDENCE")
            vals = sorted({g.get("raw_grade") for g in grades if g.get("grade_dimension") == dim})
            ans = answers[0].split("_", 1)[-1]
            task.update(type="cor" if dim == "CLASS_OF_RECOMMENDATION" else "loe", dimension=dim, kg_values=vals,
                        brink_answer=ans,
                        grading_systems=sorted({g.get("grading_system_name") or "" for g in grades if g.get("grade_dimension") == dim}))
            if not vals:
                fails.append("no_linked_grade_record")
            elif len(vals) > 1:
                fails.append("grade_ambiguous_on_node")
            elif canon_grade(vals[0]) != canon_grade(ans):
                fails.append("answer_contradicts_linked_grade")
            elif vals[0] != ans:
                flags.append("grade_surface_differs")
            if n["kind"] == "text_unit" and len(tu.get("normative_assertions", [])) > 1:
                flags.append("text_unit_has_multiple_assertions")
            if n["kind"] == "source_grade_record":
                flags.append("subject_is_grade_record_reanchored_to_statement")
                tu_vals = {g.get("raw_grade") for g in tu.get("source_grade_records", []) if g.get("grade_dimension") == dim}
                if len(tu_vals) > 1:
                    fails.append("grade_ambiguous_on_statement")
            task["reference"] = vals[0] if len(vals) == 1 else None
        elif hp in ROLE_FIELDS and na is not None:
            role = ROLE_FIELDS[hp]
            labs = kg.labels(tu, na.get(role) or [])
            a_nodes = UNIT_NODE_RE.findall(row["answer"])
            a_ids = [nid for _, nid in a_nodes]
            task.update(type="entity_" + role.replace("_entity_ids", ""), kg_values=labs, brink_answer_ids=a_ids)
            if not a_ids or any(i not in (na.get(role) or []) for i in a_ids):
                fails.append("answer_entity_not_in_role")
            if len(labs) > 1:
                flags.append("multiple_entities_in_role")
            if any(i not in {e["entity_id"] for e in tu.get("entities", [])} for i in (na.get(role) or [])):
                flags.append("role_entity_outside_text_unit")
            if any(mapper(u) != uid for u, _ in a_nodes):
                flags.append("answer_entity_in_other_unit")
            task["reference"] = labs
        elif hp == "direction" and na is not None:
            task.update(type="direction", kg_values=[na.get("direction")], brink_answer=answers[0], reference=na.get("direction"))
            if na.get("direction") != answers[0]:
                fails.append("answer_contradicts_direction")
        else:
            task.update(type="unsupported")
            fails.append("unsupported_question_form")
        rec["task"] = task
        rec["linked_grades"] = [{k: g.get(k) for k in ("grade_record_id", "grade_dimension", "raw_grade", "grading_system_name")} for g in grades]

        # R4 grounding triples against the step-3 graph
        chk = []
        for g in parse_list(row["grounding"]):
            body, _, hd = g.partition("=>")
            for atom, part in [(a.strip(), "body") for a in body.split("|")] + [(hd.strip(), "head")]:
                bits = atom.split()
                if len(bits) != 3:
                    chk.append({"atom": atom, "part": part, "present": None, "why": "unparsed"})
                    continue
                s, p, o = bits
                m = find_node(s)
                su = mapper(m.group(1)) if m else None
                if not su or m.group(2).split("_")[0] not in IRI_KIND:
                    chk.append({"atom": atom, "part": part, "present": None, "why": "subject_unmapped"})
                    continue
                got = triples.get(kg.iri(su, m.group(2)), set())
                chk.append({"atom": atom, "part": part,
                            "present": any(pp == p and obj_matches(o, oo, kg, mapper) for pp, oo in got)})
        rec["grounding_check"] = chk
        if not chk or not UNIT_NODE_RE.search(row["grounding"]):
            flags.append("no_grounding_supplied")
        if any(x["present"] is False for x in chk):
            fails.append("grounding_triple_absent_from_graph")
        if any(x["present"] is None for x in chk):
            flags.append("grounding_triple_unverifiable")

        # R5 hop analysis
        tus, pages = set(), set()
        for u, nid in UNIT_NODE_RE.findall(row["grounding"]):
            gu = mapper(u)
            gn = kg.node(gu, nid) if gu else None
            if gn:
                tus.add((gu, gn["tu"]["text_unit_id"]))
                pages.update(gn["source"].get("page_ids") or [])
        rec["hops"] = {"declared": int(row["hops"]), "rule": rule, "rule_kind": rule_kind(rule),
                       "distinct_text_units": len(tus), "distinct_pages_of_units": len(pages),
                       "needs_multiple_statements": len(tus) > 1}
        if int(row["hops"]) > 1 and len(tus) <= 1:
            flags.append("declared_multihop_is_single_statement")

        # R6 page / image / OCR support
        best = (0.0, None)
        pchecks = []
        for pid in rec["page_ids"]:
            txt = ocr.text(pid)
            r = C.shingle_recall(verb, C.norm_text(txt)) if txt else 0.0
            pchecks.append({"page_id": pid, "in_ocr_manifest": txt is not None,
                            "image_exists": (C.IMAGES / f"{pid}.webp").exists(), "ocr_shingle_recall": round(r, 3)})
            if r > best[0]:
                best = (r, pid)
        rec["pages"] = pchecks
        rec["evidence_page_id_heuristic"] = best[1]
        rec["ocr_support"] = round(best[0], 3)
        if not rec["page_ids"] or any(not p["image_exists"] or not p["in_ocr_manifest"] for p in pchecks):
            fails.append("page_or_image_missing")
        if best[0] < 0.5:
            flags.append("statement_weakly_supported_in_ocr")
            alt = (0.0, None)
            for pid in ocr.pages:
                if pid.startswith(rec["doc_id"] or "\0") and pid not in rec["page_ids"]:
                    r = C.shingle_recall(verb, C.norm_text(ocr.text(pid) or ""))
                    if r > alt[0]:
                        alt = (r, pid)
            rec["ocr_best_other_page_in_doc"] = {"page_id": alt[1], "ocr_shingle_recall": round(alt[0], 3)}
            if alt[0] >= 0.5:
                flags.append("statement_found_on_other_page_than_kg_page")
        if len(rec["page_ids"]) > 1:
            flags.append("unit_spans_multiple_pages")
        if task.get("type") in ("cor", "loe") and task.get("reference") and best[1]:
            cells = ocr.row_grades(best[1], verb)
            want = canon_grade(task["reference"])
            toks = [canon_grade(t) for c in (cells or []) for t in re.split(r"[^A-Za-z0-9-]+", c) if t]
            pool = COR_TOKENS if task["type"] == "cor" else LOE_TOKENS
            same_dim = [t for t in toks if t in pool]
            rec["ocr_row_cells"] = cells
            # True: reference grade is in the row; False: the row shows only other grades of this
            # dimension; None: no row found or no grade cell of this dimension (inconclusive).
            rec["ocr_row_grade"] = True if want in toks else (False if same_dim else None)
            if rec["ocr_row_grade"] is False:
                flags.append("ocr_row_shows_other_grade")

        # R7 viability heuristics
        if len(verb.split()) < 6:
            flags.append("fragment_statement")
        if verb[:1].islower():
            flags.append("starts_mid_sentence")
        st = task.get("structured") or {}
        if na is not None and not st.get("population") and not st.get("condition") and not rec["header_path"]:
            flags.append("no_population_or_condition_context")
        same = by_text.get(C.norm_text(verb), [])
        rec["same_text_units"] = [f"{a}/{b}" for a, b, _ in same if (a, b) != (uid, tu["text_unit_id"])]
        other_docs = sorted({d for _, _, d in same} - {rec["doc_id"]})
        if other_docs:
            flags.append("same_statement_in_other_document")
            rec["same_text_other_docs"] = other_docs
        if task.get("type") in ("cor", "loe"):
            vals = set()
            for a, b, _ in same:
                otu = next(t for t in kg.units[a]["text_units"] if t["text_unit_id"] == b)
                vals |= {canon_grade(g.get("raw_grade") or "") for g in otu.get("source_grade_records", []) if g.get("grade_dimension") == task["dimension"]}
            if len(vals) > 1:
                flags.append("same_statement_carries_conflicting_grades")
                rec["conflicting_grades"] = sorted(vals)
        if task.get("type") == "direction":
            flags.append("direction_only_question_constant_answer")
        rec["is_duplicate_text_input"] = c.get("is_duplicate_text")
        rec.update(flags=flags, fails=fails, verdict="fail" if fails else ("pass_with_flags" if flags else "pass"))
        records.append(rec)

    # duplicates among candidates after audit: same doc + same statement + same task
    seen: dict[tuple, str] = {}
    for r in records:
        if r["verdict"] == "fail":
            continue
        k = (r["doc_id"], C.norm_text(r["verbatim_text"]), r["task"]["type"], json.dumps(r["task"].get("reference"), sort_keys=True))
        if k in seen:
            r["duplicate_of"] = seen[k]
            r["flags"].append("duplicate_task")
        else:
            seen[k] = r["brink_id"]

    C.write_jsonl(out_dir / "audit.jsonl", records)
    cnt = collections.Counter
    summ = {"n": len(records), "verdicts": cnt(r["verdict"] for r in records),
            "fails": cnt(f for r in records for f in r["fails"]), "flags": cnt(f for r in records for f in r["flags"]),
            "task_types": cnt(r.get("task", {}).get("type") for r in records),
            "rule_kinds": cnt(r["hops"]["rule_kind"] for r in records if "hops" in r),
            "declared_hops_vs_statements": cnt(f"declared{r['hops']['declared']}_statements{r['hops']['distinct_text_units']}" for r in records if "hops" in r),
            "grounding_atoms": cnt(str(x["present"]) for r in records for x in r.get("grounding_check", [])),
            "ocr_row_grade": cnt(str(r.get("ocr_row_grade")) for r in records if r.get("task", {}).get("type") in ("cor", "loe")),
            "ocr_support_ge_0.9": sum(r.get("ocr_support", 0) >= 0.9 for r in records),
            "documents": len({r.get("doc_id") for r in records}),
            "unique_non_duplicate_pass": sum(r["verdict"] != "fail" and "duplicate_of" not in r for r in records),
            "inputs": {"input": str(input_path), "input_sha256": C.sha256_file(input_path),
                       "tsv": str(tsv_path) if tsv_path else None,
                       "tsv_sha256": C.sha256_file(tsv_path) if tsv_path and pathlib.Path(tsv_path).exists() else None,
                       "kg_zip_sha256": C.sha256_file(C.KG_ZIP), "ocr_manifest_sha256": C.sha256_file(C.OCR_MANIFEST)}}
    C.write_json(out_dir / "summary.json", summ)
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--input", default=str(C.BRINK_RESOLVED))
    ap.add_argument("--tsv", default=str(C.BRINK_TSV))
    a = ap.parse_args()
    with C.StageTimer(pathlib.Path(a.run_dir), "01_audit"):
        print(json.dumps(audit(pathlib.Path(a.run_dir), pathlib.Path(a.input), pathlib.Path(a.tsv) if a.tsv else None), indent=1))
