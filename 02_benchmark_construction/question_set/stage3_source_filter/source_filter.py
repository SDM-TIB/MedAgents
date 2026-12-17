"""S6 · Stage 3 · Remove source hints and answer leaks from the worded questions. Deterministic.

Hard violations remove a question (after one repair attempt). Soft flags are
recorded for the reviewers. No LLM and no network.
"""
from __future__ import annotations

import re
from typing import Any

from step1.s6_question_set.shared import common as C

SOCIETIES = r"\b(ESC|EACTS|EHRA|EAPCI|ERS|EAS|ESH|AHA|ACC|ACCF|HFSA|HRS|SCAI|NICE|DGK|AWMF|NVL|CCS guideline|European Society|American Heart|American College|Heart Failure Society|Heart Rhythm Society|Deutsche Gesellschaft)\b"
HARD = {
    "names_society_or_guideline_body": re.compile(SOCIETIES),
    "names_year": re.compile(r"\b(19[89]\d|20[0-3]\d)\b"),
    "refers_to_document_part": re.compile(r"\b(?i:table|figure|fig\.|section|appendix|page|footnote|chapter|tabelle|abbildung)\s+(?:\d|[IVX]+\b|[A-Z]\d*\b)|(?i:\bsupplementary (?:material|table|data|figure)\b)"),
    "contains_graph_id": re.compile(r"\b(su|lu|tu|na|gr|sg|e)_[0-9a-f]{3,}|\b[0-9a-f]{12,}\b"),
    "source_phrase": re.compile(r"(?i)\b(according to|as stated in|in|per|based on) (the |this |current |these |recent )?(guidelines?|document|consensus statement|position paper|focused update|leitlinie)\b|\bfocused update\b"),
}
SOFT = {"mentions_guideline_generic": re.compile(r"(?i)\bguidelines?\b|\bleitlinie")}
DEONTIC = re.compile(r"(?i)\b(is|are)\s+(strongly\s+|generally\s+)?(not\s+)?(recommended|indicated|contraindicated|reasonable|advised)\b|\bshould\s+(not\s+)?be\s+(considered|performed|used|given|avoided|offered)\b|\bmay\s+be\s+(considered|reasonable)\b|\bmust\s+(not\s+)?be\b")
CLASS_LEAK = re.compile(r"(?i)\bclass\s+(iii|iib|iia|ii|i|[123][ab]?)\b")
LOE_LEAK = re.compile(r"(?i)\blevel(\s+of\s+evidence)?\s+[abc]\b|\bLOE\s+[abc]\b")
GERMAN = re.compile(r"(?i)\b(und|oder|bei|nicht|werden|sollte|empfohlen|patienten|mit einer|für)\b")


def longest_shared_run(a: str, b: str) -> int:
    """Longest run of consecutive words of `a` that also occurs in `b` (both normalised)."""
    ta, nb = C.norm_text(a).split(), " " + C.norm_text(b) + " "
    best, i = 0, 0
    while i < len(ta):
        j = i + best + 1
        while j <= len(ta) and " " + " ".join(ta[i:j]) + " " in nb:
            best, j = j - i, j + 1
        i += 1
    return best


def check_question(q: str, item: dict[str, Any], v: dict[str, Any]) -> tuple[list[str], list[str]]:
    hard, soft = [], []
    for name, rx in HARD.items():
        if rx.search(q):
            hard.append(name)
    for name, rx in SOFT.items():
        if rx.search(q):
            soft.append(name)
    t = item["task_type"]
    for e in item["evidence"]:
        first = (e.get("document_key") or "").split("-")[0]
        if len(first) >= 5 and re.search(rf"(?i)\b{re.escape(first)}\b", q):
            hard.append("names_document_author_or_key")
        run = longest_shared_run(q, e["verbatim_text"])
        if run >= 12:
            soft.append(f"verbatim_run_{run}_words")
    if t in ("cor", "mh_compare", "gap_out_of_corpus", "gap_unpaired"):
        if DEONTIC.search(q):
            hard.append("strength_wording_reveals_class")
        if CLASS_LEAK.search(q):
            hard.append("class_stated_in_question")
    if t == "loe" and LOE_LEAK.search(q):
        hard.append("level_stated_in_question")
    if t.startswith("entity") or t == "mh_bridge":
        nq = " " + C.norm_text(q) + " "
        for a in [v.get("reference_answer", "")] + list(v.get("accepted_variants") or []):
            na = C.norm_text(a)
            if len(na) >= 4 and f" {na} " in nq:
                hard.append("answer_in_question")
                break
    if t == "mh_bridge":
        nb = C.norm_text(item["kg_reference"]["bridge_intervention"])
        if f" {nb} " in " " + C.norm_text(q) + " ":
            hard.append("bridge_entity_named_in_question")
    if len(GERMAN.findall(q)) >= 3:
        hard.append("not_english")
    if len(q.split()) > 75:
        soft.append("long_question")
    return sorted(set(hard)), sorted(set(soft))


def apply(item: dict[str, Any], v: dict[str, Any]) -> dict[str, Any]:
    he, se = check_question(v["question_expert"], item, v)
    hp, sp = check_question(v["question_patient"], item, v)
    return {"qid": item["qid"], "expert": {"hard": he, "soft": se}, "patient": {"hard": hp, "soft": sp},
            "pass": not he and not hp}
