"""S6 · Stage 1 · Source 3 · Unanswerable seeds (code name: gap). Expected system behaviour: abstain (28).

Own construction, not BRINK. Called by run_text_questions.py. Output: <run>/04_gaps/items.jsonl, ooc_probe.jsonl.
Verified later by stage5_image_check/unanswerable_check.py.

  gap_out_of_corpus  a real cardiovascular agent whose name occurs on no OCR page
                     and in no KG entity label (measured string absence).
  gap_unpaired       a medication and a condition that both occur often in the
                     corpus but never on the same OCR page nor in the same KG unit
                     (measured co-occurrence of zero; synonyms are not covered).

String absence is a measurement on the OCR transcriptions and KG labels. That the
corpus contains no statement answering the question is a hypothesis which the
image/expert verification has to confirm; brand names, abbreviations, synonyms
and OCR errors are not covered by the probe.
"""
from __future__ import annotations

import collections
import pathlib
import random
import re
from typing import Any

from step1.s6_question_set.shared import common as C
from step1.s6_question_set.shared import graph as K
OOC_TERMS = [
    ("aficamten", "symptomatic obstructive hypertrophic cardiomyopathy"),
    ("mavacamten", "symptomatic obstructive hypertrophic cardiomyopathy"),
    ("zilebesiran", "hypertension not controlled on standard therapy"),
    ("baxdrostat", "resistant hypertension"),
    ("lorundrostat", "resistant hypertension"),
    ("aprocitentan", "resistant hypertension"),
    ("obicetrapib", "LDL cholesterol above target despite maximally tolerated statin therapy"),
    ("olezarsen", "severe hypertriglyceridaemia"),
    ("pelacarsen", "elevated lipoprotein(a) and established atherosclerotic cardiovascular disease"),
    ("olpasiran", "elevated lipoprotein(a) and established atherosclerotic cardiovascular disease"),
    ("lepodisiran", "elevated lipoprotein(a)"),
    ("inclisiran", "LDL cholesterol above target despite maximally tolerated statin therapy"),
    ("bempedoic acid", "statin intolerance with elevated LDL cholesterol"),
    ("milvexian", "stroke prevention in atrial fibrillation"),
    ("asundexian", "stroke prevention in atrial fibrillation"),
    ("abelacimab", "stroke prevention in atrial fibrillation with high bleeding risk"),
    ("acoramidis", "transthyretin amyloid cardiomyopathy"),
    ("vutrisiran", "transthyretin amyloid cardiomyopathy"),
    ("sotatercept", "pulmonary arterial hypertension on background therapy"),
    ("tirzepatide", "heart failure with preserved ejection fraction and obesity"),
    ("finerenone", "heart failure with mildly reduced or preserved ejection fraction"),
    ("etripamil", "self-administered termination of paroxysmal supraventricular tachycardia"),
    ("ziltivekimab", "atherosclerotic cardiovascular disease with chronic kidney disease and elevated C-reactive protein"),
    ("bentracimab", "urgent reversal of ticagrelor before surgery"),
    ("istaroxime", "acute heart failure with low blood pressure"),
    ("ninerafaxstat", "non-obstructive hypertrophic cardiomyopathy"),
    ("omecamtiv mecarbil", "heart failure with severely reduced ejection fraction"),
    ("pulsed field ablation", "catheter ablation of paroxysmal atrial fibrillation"),
    ("renal denervation", "resistant hypertension"),
    ("zerlasiran", "elevated lipoprotein(a)"),
]


def corpus(ocr: K.OCR) -> dict[str, str]:
    return {pid: C.norm_text(ocr.text(pid) or "") for pid in sorted(ocr.pages)}


def build(run_dir: pathlib.Path, *, seed: int, n_ooc: int, n_pair: int, id_prefix: str = "GAP") -> dict[str, Any]:
    kg, ocr = K.KG(), K.OCR()
    pages = corpus(ocr)
    labels: collections.Counter = collections.Counter()
    med: dict[str, set] = collections.defaultdict(set)
    cond: dict[str, set] = collections.defaultdict(set)
    unit_labels: dict[str, set] = {}
    for uid, obj in kg.units.items():
        ul = set()
        doc = obj["source"].get("document_sha256")
        for tu in obj.get("text_units", []):
            ents = {e["entity_id"]: e for e in tu.get("entities", [])}
            for e in ents.values():
                lab = C.norm_text(e.get("surface_form") or "")
                labels[lab] += 1
                ul.add(lab)
                if e.get("entity_type") == "CONDITION_OR_FINDING" and re.fullmatch(r"[a-z]{4,}( [a-z]{4,}){1,3}", lab):
                    cond[lab].add(doc)
            for na in tu.get("normative_assertions", []):
                for i in na.get("target_entity_ids") or []:
                    e = ents.get(i)
                    if e and e.get("entity_type") == "MEDICATION":
                        lab = C.norm_text(e.get("surface_form") or "")
                        if re.fullmatch(r"[a-z]{6,}", lab):
                            med[lab].add(doc)
        unit_labels[uid] = ul
    all_labels = " | ".join(labels)
    probes = []
    for term, setting in OOC_TERMS:
        t = C.norm_text(term)
        hits = sorted(pid for pid, txt in pages.items() if t in txt)
        kg_hits = all_labels.count(t)
        probes.append({"term": term, "setting": setting, "ocr_pages_with_term": len(hits), "example_pages": hits[:3],
                       "kg_labels_with_term": kg_hits, "absent": not hits and not kg_hits})
    rng = random.Random(seed)
    items = []
    absent = [p for p in probes if p["absent"]]
    rng.shuffle(absent)
    for p in absent[:n_ooc]:
        items.append({"qid": f"{id_prefix}-{len(items) + 1:04d}", "origin": "gap", "brink_id": None, "family_id": None,
                      "task_type": "gap_out_of_corpus", "derived": "lexical_absence_probe",
                      "kg_reference": {"expected": "ABSTAIN", "term": p["term"], "setting": p["setting"]},
                      "grading_system": None, "evidence": [], "statement_ids": [], "hops_declared": 0,
                      "evidence_statements_required": 0, "rule_kind": None,
                      "absence_probe": {"scope": f"{len(pages)} OCR pages, {len(labels)} distinct KG entity labels",
                                        "ocr_pages_with_term": 0, "kg_labels_with_term": 0,
                                        "status": "string absence measured; semantic absence is a hypothesis"},
                      "audit_flags": ["absence_unverified_hypothesis"]})
    # unpaired medication x condition
    meds = sorted(m for m, d in med.items() if len(d) >= 3)
    conds = sorted(c for c, d in cond.items() if len(d) >= 3 and labels[c] >= 8)
    med_pages = {m: {pid for pid, txt in pages.items() if m in txt} for m in meds}
    cond_pages = {c: {pid for pid, txt in pages.items() if c in txt} for c in conds}
    pairs = [(m, c) for m in meds for c in conds
             if len(med_pages[m]) >= 5 and len(cond_pages[c]) >= 5 and not (med_pages[m] & cond_pages[c])
             and not any(m in ul and c in ul for ul in unit_labels.values())]
    rng.shuffle(pairs)
    used_m, used_c, n0 = set(), set(), len(items)
    for m, c in pairs:
        if len(items) - n0 >= n_pair:
            break
        if m in used_m or c in used_c:
            continue
        used_m.add(m)
        used_c.add(c)
        items.append({"qid": f"{id_prefix}-{len(items) + 1:04d}", "origin": "gap", "brink_id": None, "family_id": None,
                      "task_type": "gap_unpaired", "derived": "zero_cooccurrence_probe",
                      "kg_reference": {"expected": "ABSTAIN", "medication": m, "condition": c},
                      "grading_system": None, "evidence": [], "statement_ids": [], "hops_declared": 0,
                      "evidence_statements_required": 0, "rule_kind": None,
                      "absence_probe": {"scope": f"{len(pages)} OCR pages, {len(kg.units)} KG units",
                                        "pages_with_medication": len(med_pages[m]), "pages_with_condition": len(cond_pages[c]),
                                        "pages_with_both": 0, "kg_units_with_both": 0,
                                        "status": "zero co-occurrence measured on exact strings; synonyms and abbreviations not covered"},
                      "audit_flags": ["absence_unverified_hypothesis", "clinical_plausibility_unreviewed"]})
    out = pathlib.Path(run_dir) / "04_gaps"
    C.write_jsonl(out / "items.jsonl", items)
    C.write_jsonl(out / "ooc_probe.jsonl", probes)
    summ = {"ooc_terms_probed": len(probes), "ooc_terms_absent": len(absent), "unpaired_pairs_available": len(pairs),
            "items": collections.Counter(i["task_type"] for i in items), "params": {"seed": seed, "n_ooc": n_ooc, "n_pair": n_pair}}
    C.write_json(out / "summary.json", summ)
    return summ
