"""S6 · Stage 4 · Closed-book difficulty filter on three LLMs, plus answer grading.

Isolation: the closed-book models receive a fixed system prompt and the question
string, nothing else. `closed_book_inputs()` reduces every record to
(qid, variant, question) before any prompt is built, and `assert_isolated()`
re-checks each request body. Evidence, references, KG fields and document
identifiers never enter this module's prompts to the answering models.

Grading: grade answers are parsed deterministically. Free-text answers are graded
by a fourth model that sees question, reference and the candidate answer, but no
evidence.
"""
from __future__ import annotations

import json
import re
from typing import Any

from step1.s6_question_set.shared import common as C
from step1.s6_question_set.shared import graph as K

PROMPT_VERSION = "closedbook-v1"  # judge prompt v2
CB_SYSTEM = ("You answer a cardiology question from memory. You have no documents and no tools. "
             "Give your single best answer; if unsure, give the most likely answer instead of refusing. "
             'Reply with one JSON object: {"answer": "<short answer>"}')
JUDGE_SYSTEM = ("You grade a short answer against a reference answer. Reply with one JSON object: "
                '{"correct": true or false}. Correct means the candidate gives clinically the same answer as the '
                "reference; synonyms and abbreviations are fine. A more general answer, a different item, a list of "
                "alternatives, or a refusal is not correct. When the reference lists a class for each of two settings, the "
                "candidate must give the correct class for both settings.")
ALLOWED_INPUT_KEYS = {"qid", "variant", "question"}


def closed_book_inputs(verbalized: list[dict[str, Any]]) -> list[dict[str, str]]:
    rows = []
    for v in verbalized:
        for variant in ("expert", "patient"):
            rows.append({"qid": v["qid"], "variant": variant, "question": v[f"question_{variant}"]})
    return rows


def assert_isolated(body: dict[str, Any], question: str) -> None:
    msgs = body["messages"]
    if len(msgs) != 2 or msgs[0] != {"role": "system", "content": CB_SYSTEM} or msgs[1] != {"role": "user", "content": question}:
        raise AssertionError("closed-book request contains more than the fixed prompt and the question")


def extract_grade(answer: str, kind: str) -> str | None:
    a = answer or ""
    if kind == "cor":
        m = re.search(r"(?i)\b(?:class|cor)\s*(?:of recommendation)?\s*[:=]?\s*(III|IIb|IIa|II|I|[123]\s*[ab]?)\b", a) or \
            re.search(r"\b(III|IIb|IIa|IIB|IIA|II|I|[123][abAB]?)\b", a)
        return K.canon_grade(m.group(1).replace(" ", "")) if m else None
    m = re.search(r"(?i)\b(?:level(?:\s+of\s+evidence)?|loe)\s*[:=]?\s*([ABC](?:-(?:NR|R|LD|EO))?)\b", a) or \
        re.search(r"\b([ABC](?:-(?:NR|R|LD|EO))?)\b", a)
    return m.group(1).upper() if m else None


def grade_deterministic(task_type: str, kg_reference: Any, answer: str) -> bool | None:
    """True/False for grade tasks, None when a judge is needed."""
    if task_type in ("cor", "loe"):
        got = extract_grade(answer, task_type)
        return got is not None and got == K.canon_grade(str(kg_reference))
    return None


def run_closed_book(inputs: list[dict[str, str]], client: C.LLMClient, models: list[dict[str, Any]], *, max_tokens: int) -> list[dict[str, Any]]:
    jobs = []
    for row in inputs:
        if set(row) != ALLOWED_INPUT_KEYS:
            raise AssertionError("closed-book input row carries extra fields")
        for m in models:
            body = client.body(m["id"], [{"role": "system", "content": CB_SYSTEM}, {"role": "user", "content": row["question"]}],
                               max_tokens=max_tokens, reasoning_effort=m.get("reasoning_effort"))
            assert_isolated(body, row["question"])
            jobs.append((f"closedbook|{m['id']}|{row['qid']}|{row['variant']}", body,
                         {"stage": "closed_book", "qid": row["qid"], "variant": row["variant"], "model": m["id"], "prompt_version": PROMPT_VERSION}))
    recs = client.run(jobs)
    out = []
    for rid, r in recs.items():
        parsed = C.extract_json(r.get("content") or "") if r.get("ok") else None
        ans = str(parsed.get("answer")) if parsed and parsed.get("answer") is not None else (r.get("content") or None if r.get("ok") else None)
        resp = r.get("response") or {}
        out.append({"request_id": rid, "qid": r["meta"]["qid"], "variant": r["meta"]["variant"], "model": r["meta"]["model"],
                    "ok": bool(r.get("ok")), "answer": ans, "model_returned": resp.get("model"), "provider": resp.get("provider"),
                    "seconds": r.get("seconds"), "status": r.get("status")})
    return sorted(out, key=lambda x: x["request_id"])


def run_judge(answers: list[dict[str, Any]], by_qid: dict[str, dict[str, Any]], client: C.LLMClient, model: dict[str, Any], *, max_tokens: int) -> None:
    """Adds 'correct' and 'graded_by' to each answer row in place."""
    jobs = []
    for a in answers:
        v = by_qid[a["qid"]]
        if not a["ok"] or a["answer"] is None:
            a.update(correct=None, graded_by="none_no_answer")
            continue
        det = grade_deterministic(v["task_type"], v["kg_reference"], a["answer"])
        if det is not None:
            a.update(correct=det, graded_by="deterministic_grade_parser")
            continue
        payload = {"question": v[f"question_{a['variant']}"], "reference_answer": v["reference_answer"],
                   "accepted_variants": v.get("accepted_variants") or [], "candidate_answer": a["answer"]}
        body = client.body(model["id"], [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                           max_tokens=max_tokens, reasoning_effort=model.get("reasoning_effort"))
        jobs.append((f"judge|{a['request_id']}", body, {"stage": "judge", "qid": a["qid"], "answer_request_id": a["request_id"]}))
    recs = client.run(jobs)
    idx = {a["request_id"]: a for a in answers}
    for rid, r in recs.items():
        a = idx[rid.split("|", 1)[1]]
        parsed = C.extract_json(r.get("content") or "") if r.get("ok") else None
        ok = isinstance(parsed, dict) and isinstance(parsed.get("correct"), bool)
        a.update(correct=parsed["correct"] if ok else None, graded_by=f"llm_judge:{model['id']}" if ok else "judge_failed")


def summarize(answers: list[dict[str, Any]], models: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for a in answers:
        q = out.setdefault(a["qid"], {"expert": {}, "patient": {}})
        q[a["variant"]][a["model"]] = {"answer": a["answer"], "correct": a.get("correct"), "graded_by": a.get("graded_by"),
                                       "provider": a.get("provider"), "model_returned": a.get("model_returned")}
    n = len(models)
    for q in out.values():
        for variant in ("expert", "patient"):
            vals = [x.get("correct") for x in q[variant].values()]
            q[f"n_correct_{variant}"] = sum(v is True for v in vals)
            q[f"n_graded_{variant}"] = sum(v is not None for v in vals)
        q["complete_expert"] = q["n_graded_expert"] == n
        q["trivial_3of3"] = q["complete_expert"] and q["n_correct_expert"] == n
    return out
