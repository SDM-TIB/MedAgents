"""S5 · Levels · Layer 1, decision. Preserve every benchmark question, including malformed and absent responses."""

from __future__ import annotations

import math
import re
from collections import defaultdict

from study_support.s3_scoring.core import CONFIG, IDENTIFIER, loads, require, rows, string

AUDIENCE = {
    "patient": "patient",
    "patients": "patient",
    "expert": "expert",
    "experts": "expert",
    "clinician": "expert",
    "physician": "expert",
}
FAMILY = {
    "qwen": r"qwen",
    "inkling": r"inkling",
    "lfm": r"(?:lfm|liquid)",
    "gpt": r"(?:gpt|astra|openai)",
    "gemini": r"(?:gemini|google|gemma)",
}
DISCLOSURE = re.compile(
    r"\b(?:qwen\d*|inkling\d*|lfm\d*|gemini|gemma|gpt[- ]?\d*|astra|openai|"
    r"writing-for-(?:experts|patients)|codex|pi harness)\b",
    re.IGNORECASE,
)


def family(model):
    require(string(model), "No generator model")
    matches = [name for name, pattern in FAMILY.items() if re.search(pattern, model, re.IGNORECASE)]
    require(len(matches) == 1 and matches[0] != CONFIG["family"], "Unknown or non-independent model family")
    return matches[0]


def questions(path):
    result = {}
    for q in rows(path):
        qid = q["question_id"]
        require(
            string(qid) and IDENTIFIER.fullmatch(qid) and qid not in result, "Invalid or duplicate question"
        )
        require(string(q["family_id"]) and IDENTIFIER.fullmatch(q["family_id"]), "Invalid family ID")
        require(
            string(q["question"]) and q["audience"] in AUDIENCE and type(q["answerable"]) is bool,
            "Invalid question, audience or answerability",
        )
        q["audience"] = AUDIENCE[q["audience"]]
        require(
            isinstance(q["criteria"], list)
            and all(map(string, q["criteria"]))
            and len(set(q["criteria"])) == len(q["criteria"])
            and isinstance(q["evidence"], list),
            "Invalid criteria or evidence",
        )
        require(
            not q["answerable"] or (q["criteria"] and q["evidence"] and string(q["reference"])),
            "Incomplete answerable reference",
        )
        result[qid] = q
    require(result, "Empty question set")
    return result


def responses(path, qs):
    """Only parseable IDs can be attributed. Unattributable rows enter a separate audit."""
    grouped, audit = defaultdict(list), []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = loads(line)
            except ValueError:
                row = None
            if not isinstance(row, dict) or not string(row.get("question_id")):
                audit.append({"line": i, "reason": "unattributable_row"})
                continue
            qid = row["question_id"]
            require(qid in qs, "Response outside question set")
            if row.get("audience") is not None:
                require(AUDIENCE.get(row["audience"]) == qs[qid]["audience"], "Response audience mismatch")
            if row.get("family_id") is not None:
                require(row["family_id"] == qs[qid]["family_id"], "Response family mismatch")
            grouped[qid].append(row)
    models = {r["model"] for group in grouped.values() for r in group if string(r.get("model"))}
    require(len(models) <= 1, "Multiple generator models in one arm")
    model = next(iter(models), None)
    if model:
        for field in ("model_id", "model_revision", "model_reported"):
            versions = {r[field] for group in grouped.values() for r in group if string(r.get(field))}
            require(len(versions) <= 1, "Mixed generator revisions in one arm")
        inferred = family(model)
        for group in grouped.values():
            for r in group:
                for field in ("model_family", "model_id", "model_reported"):
                    if r.get(field):
                        require(family(r[field]) == inferred, "Model family mismatch")
    result = {}
    for qid in qs:
        group = grouped[qid]
        if len(group) == 1:
            result[qid] = group[0]
        elif not group:
            result[qid] = {"_failure": "missing"}
        else:
            result[qid] = {"_failure": "duplicate"}
            audit.append({"question_id": qid, "reason": "duplicate", "count": len(group)})
    return result, model, audit


def valid_claim(c):
    return (
        isinstance(c, dict)
        and string(c.get("text"))
        and isinstance(c.get("pages"), list)
        and all(string(p) and IDENTIFIER.fullmatch(p) for p in c["pages"])
        and len(c["pages"]) == len(set(c["pages"]))
    )


def displayed(response):
    """Use exactly the reader-visible answer wherever the harness emits one."""
    if "answer" in response:
        return response["answer"]
    return "\n".join(c["text"] for c in response["claims"])


# Reads the outcome of one answer from its record alone. No model is involved.
# Returns "answered", "insufficient" (abstention) or a failure class
# (missing, duplicate, format, abort, error, protocol_breach, identity_disclosure).
def classify(response):
    if response.get("_failure") in ("missing", "duplicate"):
        return response["_failure"]
    if not string(response.get("model")):
        return "format"
    status, claims = response.get("status"), response.get("claims")
    if status == "error":
        kind = str(response.get("error_type", "")).lower()
        if kind in {"abort", "timeout", "signal", "wall_clock", "harness_exit", "budget"}:
            return "abort"
        return (
            "format"
            if kind in {"format", "parse", "schema", "empty_output", "render_rejected"}
            else "error"
        )
    if response.get("parse_status", "ok") not in ("ok", "ok_fence_stripped"):
        return "format"
    if response.get("foreign_tool_calls"):
        return "protocol_breach"
    if "answer" in response and not string(response["answer"]):
        return "format"
    if not isinstance(claims, list) or not all(map(valid_claim, claims)):
        return "format"
    if DISCLOSURE.search(displayed(response)):
        return "identity_disclosure"
    if status == "answered" and claims:
        if any(DISCLOSURE.search(c["text"]) for c in claims):
            return "identity_disclosure"
        return "answered"
    if status == "insufficient" and not claims:
        return "insufficient"
    return "format"


# Layer 1 of the score. The four regular cases:
#   answerable + answered      -> decision true  (content is judged next, see content.py)
#   answerable + insufficient  -> false, "unnecessary_abstention"
#   gap        + insufficient  -> true,  correct abstention
#   gap        + answered      -> false, "gap_answer"
# Every failure class counts as false and stays in the denominator.
def decision(q, response):
    status = classify(response)
    answerable = q["answerable"]
    if status in {"answered", "insufficient"}:
        correct = (status == "answered") == answerable
        reason = "correct" if correct else "unnecessary_abstention" if answerable else "gap_answer"
    else:
        correct, reason = False, status
    latency = response.get("elapsed_seconds", response.get("duration_s"))
    if type(latency) not in {int, float} or not math.isfinite(latency) or latency < 0:
        latency = None
    return {
        "question_id": q["question_id"],
        "family_id": q["family_id"],
        "audience": q["audience"],
        "answerable": answerable,
        "status": status,
        "decision": correct,
        "decision_reason": reason,
        "elapsed_seconds": latency,
    }
