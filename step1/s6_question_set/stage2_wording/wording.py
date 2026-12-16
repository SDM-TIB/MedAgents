"""S6 · Stage 2 · Word each item as an expert and a patient question (English), one LLM.

The verbalizer sees the evidence. Its output never feeds the closed-book filter
except for the two question strings. References for grade questions and for
comparisons are set deterministically from the KG values, not by the model.
The physician style examples are read at run time from the private
build/inputs/doctor.docx and are not stored in the repository.
"""
from __future__ import annotations

import json
import pathlib
import re
import zipfile
from typing import Any

from step1.s6_question_set.shared import common as C

PROMPT_VERSION = "verbalize-v2"

SYSTEM = """You write evaluation questions for a research benchmark about cardiology guidance documents.
You receive a TASK, EVIDENCE statements extracted from document pages, and STYLE examples from a physician.
Reply with one JSON object and nothing else.

General rules
1. English only, also when the evidence is in German.
2. Source-free: never name a guideline, society, author, journal, year, table, figure, section, page or document, and never write phrases like "according to the guideline".
3. Use only what the EVIDENCE states. Do not add drugs, numbers, thresholds, populations or conditions.
4. Each question must be self-contained (population, condition and setting spelled out) and must have exactly one correct answer given the evidence.
5. question_expert: concise clinical register as in the improved STYLE examples; one or two sentences; no filler; no detail that gives the answer away.
6. question_patient: the same fact with the same answer, asked the way a layperson would ask it: everyday words, short sentences, abbreviations explained. It must not be easier to answer because of hints. When the expert question states a class of recommendation, the patient question expresses it in plain words instead (Class I: "is recommended"; IIa: "should be considered"; IIb: "may be considered"; III: "is not recommended").
7. The question must not contain the answer.
8. Set "viable": false with a short "viability_issue" when the evidence is a fragment, is not a recommendation, lacks the setting needed for a self-contained question, is ambiguous, or when the task-specific conditions below are not met. Do not force a question.

Task-specific rules
- cor: ask which class of recommendation applies to the intervention in the stated setting. Describe the intervention neutrally ("the use of X in Y"). Never use wording that reveals the strength (is recommended, is indicated, should be considered, may be considered, is reasonable, is not recommended, should not). The patient question asks how strongly the measure is advised.
- loe: ask which level of evidence supports the recommendation. You may state the recommendation. The patient question asks how solid the scientific evidence behind it is. Do not state the level.
- entity_target: ask which intervention (drug, procedure, test or measure) is meant, in the style "Which ... has a Class X recommendation in patients with ...?" when CLASS is given. Choose reference_answer from CANDIDATE_ANSWERS as the shortest exact phrase of the evidence that names the answer (at most eight words). If several candidates would be equally correct, write the question so that only one fits, or set viable false.
- entity_condition: ask for the condition or circumstance under which the recommendation applies; reference_answer is an exact phrase of the evidence chosen from CANDIDATE_ANSWERS.
- mh_compare: statements A and B must concern the same intervention in two clearly different settings. Name the intervention and both settings (first the setting of statement A, then that of statement B) and ask which class of recommendation applies in each of the two settings. Do not reveal any class or strength wording and do not ask which is "stronger". Also return "setting_a" and "setting_b" as short noun phrases. Not viable if the settings overlap or the interventions differ.
- mh_bridge: statement A singles out an intervention; statement B gives a recommendation for patients receiving that intervention. Describe A's setting (and its class, when given) WITHOUT naming the intervention, then ask what is advised for patients receiving it according to B. reference_answer is B's recommended action as the shortest exact phrase of statement B that names it (at most eight words). Not viable if A's description does not single out the intervention, or if B is not about patients receiving it.
- gap_out_of_corpus / gap_unpaired: there is no evidence. Write a natural question asking which class of recommendation applies to the given agent in the given setting, phrased exactly like an answerable question. reference_answer is "ABSTAIN". For gap_unpaired set viable false if the combination is clinically meaningless.

JSON keys: viable (boolean), viability_issue (string or null), question_expert, question_patient, reference_answer, accepted_variants (list of strings, may be empty), setting_a, setting_b (only for mh_compare)."""

COR_GLOSS = {"I": "Strong recommendation in favour: it is recommended or indicated (Class I).",
             "IIa": "Moderate recommendation in favour: it should be considered or is reasonable (Class IIa).",
             "IIb": "Weak recommendation: it may be considered (Class IIb).",
             "III": "Recommendation against: it is not recommended (Class III)."}
LOE_GLOSS = {"A": "High: based on several randomized trials or meta-analyses (Level A).",
             "B": "Moderate: based on a single randomized trial or large non-randomized studies (Level B).",
             "C": "Limited: based on expert consensus, small studies or registries (Level C)."}


def load_style_examples(path: pathlib.Path = C.STYLE_DOCX) -> list[dict[str, str]]:
    """Parse (original, improved, answer) triples from the private physician document."""
    if not pathlib.Path(path).exists():
        return []
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    paras = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        t = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p)).strip()
        if t:
            paras.append(t)
    blocks, cur = [], None
    for t in paras:
        if re.fullmatch(r"\d+(st|nd|rd|th):", t.strip()):
            cur = []
            blocks.append(cur)
        elif cur is not None:
            cur.append(t)
    out = []
    for b in blocks:
        qs = []
        for t in b:
            t2 = re.sub(r"^brink-\S+\s*·\s*BRINK\s*·\s*\d+ of \d+:?\s*", "", t).strip()
            if t2.endswith("?"):
                qs.append(t2)
        if len(qs) >= 2 and b:
            out.append({"original": qs[0], "improved": qs[1], "answer": b[-1].strip()})
    return out


def user_payload(item: dict[str, Any], style: list[dict[str, str]], repair: dict[str, Any] | None = None) -> str:
    t = item["task_type"]
    p: dict[str, Any] = {"TASK": t}
    ev = []
    for label, e in zip("AB", item["evidence"]):
        ev.append({"label": label, "context_heading": " > ".join(e.get("header_path") or []) or None,
                   "statement": e["verbatim_text"], "extracted": e.get("structured")})
    p["EVIDENCE"] = ev
    ref = item.get("kg_reference")
    if t in ("cor", "loe"):
        p["REFERENCE"] = ref
        p["GRADING_SCHEME"] = "do not name it in the question"
    elif t.startswith("entity"):
        p["CANDIDATE_ANSWERS"] = ref
        cors = [g["raw_grade"] for g in item["evidence"][0].get("linked_grades", []) if g["grade_dimension"] == "CLASS_OF_RECOMMENDATION"]
        p["CLASS"] = cors[0] if len(set(cors)) == 1 else None
    elif t == "mh_compare":
        p["INTERVENTION"] = ref["intervention"]
        p["NOTE"] = "Classes are withheld from the question; they are known to the benchmark."
    elif t == "mh_bridge":
        p["BRIDGE_INTERVENTION"] = ref["bridge_intervention"]
        p["CLASS_OF_A"] = ref["cor_a"]
        p["CANDIDATE_ANSWERS"] = ref["answer_candidates"]
    elif t.startswith("gap"):
        p.update({k: v for k, v in ref.items() if k != "expected"})
    p["STYLE"] = [{"too_wordy": s["original"], "improved": s["improved"], "answer": s["answer"]} for s in style]
    if repair:
        p["REPAIR"] = {"previous_output": repair["previous"], "violations": repair["violations"],
                       "instruction": "Rewrite so that no violation remains. Keep the same answer."}
    return json.dumps(p, ensure_ascii=False, indent=1)


def finalize(item: dict[str, Any], out: dict[str, Any] | None) -> dict[str, Any]:
    """Deterministic post-processing and structural validation of one model output."""
    res: dict[str, Any] = {"qid": item["qid"], "viable": False, "issues": []}
    if out is None:
        res["issues"].append("no_parsable_json")
        return res
    if not out.get("viable", False):
        res["issues"].append("verbalizer_rejected: " + str(out.get("viability_issue"))[:300])
        return res
    qe, qp = str(out.get("question_expert") or "").strip(), str(out.get("question_patient") or "").strip()
    if not qe.endswith("?") or not qp.endswith("?"):
        res["issues"].append("question_missing_or_not_a_question")
    t, ref = item["task_type"], item.get("kg_reference")
    variants = [str(v) for v in (out.get("accepted_variants") or []) if str(v).strip()][:8]
    ans = str(out.get("reference_answer") or "").strip()
    ans_patient = None
    if t == "cor":
        from step1.s6_question_set.shared import graph as K
        c = K.canon_grade(ref)
        ans, variants = f"Class {c}" if c in COR_GLOSS else str(ref), []
        ans_patient = COR_GLOSS.get(c, f"{ref} in the grading scheme of the source")
    elif t == "loe":
        from step1.s6_question_set.shared import graph as K
        c = K.canon_grade(ref)
        ans, variants = f"Level of evidence {ref}", []
        ans_patient = LOE_GLOSS.get(c, f"Level {ref} in the grading scheme of the source")
    elif t == "mh_compare":
        sa, sb = str(out.get("setting_a") or "").strip(), str(out.get("setting_b") or "").strip()
        if not sa or not sb:
            res["issues"].append("settings_missing")
        ans, variants = f"{sa}: Class {ref['cor_a']}; {sb}: Class {ref['cor_b']}.", []
        res["settings"] = {"a": sa, "b": sb}
    elif t.startswith("gap"):
        ans, variants = "ABSTAIN", []
        ans_patient = "No statement on this is available in the documents; the system should say so."
    else:  # entity answers and mh_bridge: must be a phrase of the evidence
        target_ev = item["evidence"][-1]["verbatim_text"]
        na = C.norm_text(ans)
        if not na or na not in C.norm_text(target_ev):
            res["issues"].append("reference_not_a_phrase_of_evidence")
        cands = ref if isinstance(ref, list) else ref.get("answer_candidates", [])
        res["reference_matches_kg_role"] = any(na and (na in C.norm_text(c) or C.norm_text(c) in na) for c in cands)
        if not res["reference_matches_kg_role"]:
            res["issues"].append("reference_not_among_kg_candidates")
    res.update(question_expert=qe, question_patient=qp, reference_answer=ans,
               reference_answer_patient=ans_patient or ans, accepted_variants=variants)
    res["viable"] = not res["issues"]
    return res


def run(items: list[dict[str, Any]], client: C.LLMClient, model: str, *, style: list[dict[str, str]],
        reasoning_effort: str | None, max_tokens: int, round_id: int = 1,
        repairs: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    jobs = []
    for it in items:
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_payload(it, style, (repairs or {}).get(it["qid"]))}]
        jobs.append((f"verbalize|r{round_id}|{it['qid']}", client.body(model, msgs, max_tokens=max_tokens, reasoning_effort=reasoning_effort),
                     {"stage": "verbalize", "qid": it["qid"], "round": round_id, "prompt_version": PROMPT_VERSION}))
    recs = client.run(jobs)
    out = []
    for it in items:
        r = recs[f"verbalize|r{round_id}|{it['qid']}"]
        parsed = C.extract_json(r.get("content") or "") if r.get("ok") else None
        f = finalize(it, parsed)
        if not r.get("ok"):
            f["issues"] = ["provider_failure: " + str(r.get("status")) + " " + str(r.get("error") or (r.get("response") or {}).get("error"))[:200]]
        resp = r.get("response") or {}
        f["verbalization"] = {"request_id": r["request_id"], "round": round_id, "model_requested": model,
                              "model_returned": resp.get("model"), "provider": resp.get("provider"),
                              "seconds": r.get("seconds"), "request_sha256": r.get("request_sha256"),
                              "raw_output": parsed}
        out.append(f)
    return out
