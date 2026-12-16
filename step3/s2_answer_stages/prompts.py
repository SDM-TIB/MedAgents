"""Task prompts and the answer format shared by every model and harness.

The same text reaches every model as the user message; native harnesses keep
their own system prompt. Nothing here is specific to a model.
"""
from __future__ import annotations

import json
import re

READER = {
    "expert": "a physician (medical professional)",
    "patient": "a patient or relative without medical training",
}

OUTPUT_FORMAT = """# Output format
Your final message is one JSON object and nothing else (no prose before or after, no code fence):

{{"status": "answered", "claims": [{{"text": "...", "pages": ["page_id"]}}]}}
or
{{"status": "insufficient", "claims": []}}

- `answered`: {answered_rule}
- `insufficient`: {insufficient_rule}
- `claims` is the complete answer for the reader, in the language of the question, as an ordered list of
  statements. Each claim makes one point and carries every qualification it needs (population, condition,
  dose, unit, recommendation class, level of evidence). {claims_rule}
"""

SOURCED_RULES = dict(
    answered_rule="the cited pages support the answer.",
    insufficient_rule="the corpus evidence you found does not support an answer. Do not fill gaps from memory.",
    claims_rule="`pages` lists the page_ids of the pages that support the claim, at least one. "
                "Use only page_ids of pages whose content you have seen.",
)
CLOSED_RULES = dict(
    answered_rule="you know the answer.",
    insufficient_rule="you do not know the answer reliably.",
    claims_rule="No sources are available, so every claim has \"pages\": [].",
)


def reader_line(audience: str) -> str:
    return f"Reader: {READER[audience]}."


def skills_block(skills, oracle_skill: str | None) -> str:
    if not skills:
        return ""
    lines = ["# Skills",
             "Agent Skills are installed in this workspace under .agents/skills/. A skill file is read with the "
             "bash tool, for example `cat .agents/skills/<name>/SKILL.md`."]
    if oracle_skill:
        lines.append(f"Use the skill `{oracle_skill}`: read its SKILL.md before you write the final message "
                     "and follow it.")
    return "\n".join(lines) + "\n\n"


def s0(question: str, audience: str) -> str:
    return (
        "# Task\nAnswer the question below from your own knowledge. No sources and no tools are available.\n\n"
        f"{reader_line(audience)}\n\n# Question\n{question}\n\n" + OUTPUT_FORMAT.format(**CLOSED_RULES))


def _sources(pages: list[dict]) -> str:
    blocks = []
    for index, page in enumerate(pages, 1):
        blocks.append(f"<source rank=\"{index}\">\n{page['header']}\n--- text ---\n{page['text']}\n</source>")
    return "\n\n".join(blocks)


def s1(question: str, audience: str, pages: list[dict]) -> str:
    return (
        "# Task\nAnswer the question below using only the sources given here. They are the OCR text of the "
        f"{len(pages)} corpus pages that a search for the question ranked highest. No tools are available.\n\n"
        f"{reader_line(audience)}\n\n# Question\n{question}\n\n# Sources\n{_sources(pages)}\n\n"
        + OUTPUT_FORMAT.format(**SOURCED_RULES))


def s2(question: str, audience: str, pages: list[dict], image_page_ids: list[str]) -> str:
    listing = "\n".join(f"- image {i}: page_id {pid}" for i, pid in enumerate(image_page_ids, 1))
    return (
        "# Task\nAnswer the question below using only the sources given here. They are the OCR text of the "
        f"{len(pages)} corpus pages that a search for the question ranked highest, and the original page images "
        f"of the top {len(image_page_ids)} of them, attached in this order:\n{listing}\n"
        "Check tables, figures, footnotes, colours and arrows against the images. No tools are available.\n\n"
        f"{reader_line(audience)}\n\n# Question\n{question}\n\n# Sources\n{_sources(pages)}\n\n"
        + OUTPUT_FORMAT.format(**SOURCED_RULES))


def s3(question: str, audience: str, budget: dict, images: bool, skills=(), oracle_skill: str | None = None) -> str:
    calls = budget["search"]["calls"]
    verify = (
        "Verify every detail you rely on (numbers, units, thresholds, recommendation class and level of "
        "evidence, table headers, footnotes, colour classes, arrow directions) on the original page image. "
        "Zoom with a crop when print is small."
        if images else
        "Verify every detail you rely on (numbers, units, thresholds, recommendation class and level of "
        "evidence, table headers, footnotes) in the page text. Page images are not available in this run."
    )
    tools = [
        f"- search_corpus: ranked pages for a query. At most {calls} searches for this question.",
        "- read_page: full text of a page, its neighbours" + (", its image or a zoom crop." if images else "."),
        "- bash: shell and Python in an isolated workspace"
        + (" (crop or enhance page images and attach the result to look at it)." if images else "."),
    ]
    return (
        "# Task\nAnswer the question below using only evidence from the corpus of cardiology guideline "
        "documents that you reach with your tools.\n\n"
        f"{reader_line(audience)}\n\n# Question\n{question}\n\n"
        "# Tools\n" + "\n".join(tools) + "\nIn your environment the tool names may carry a prefix.\n\n"
        "# Method\n"
        "1. Search, then read the promising pages in full. Search again with different wording when needed "
        "and follow neighbouring pages when a passage continues.\n"
        f"2. {verify}\n"
        "3. Decide. Continue while further evidence can still change the decision; stop when it is settled.\n\n"
        + skills_block(skills, oracle_skill)
        + OUTPUT_FORMAT.format(**SOURCED_RULES))


# -- parsing ------------------------------------------------------------------
def _json_objects(text: str):
    """Yield every top-level JSON object found in ``text`` (left to right)."""
    decoder = json.JSONDecoder()
    index = 0
    while True:
        start = text.find("{", index)
        if start < 0:
            return
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            index = start + 1
            continue
        if isinstance(value, dict):
            yield value, start, end
        index = end


def _normalise_claims(raw) -> list[dict] | None:
    if not isinstance(raw, list):
        return None
    claims = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
            return None
        pages = item.get("pages", [])
        if isinstance(pages, str):
            pages = [pages]
        if not isinstance(pages, list) or not all(isinstance(p, str) for p in pages):
            return None
        claims.append({"text": item["text"].strip(), "pages": [p.strip() for p in pages if p.strip()]})
    return claims


def parse_final(text: str) -> dict:
    """Parse the final message of a stage 0-3 run.

    Returns ``status`` (answered | insufficient | None), ``claims`` and
    ``parse_status``:

    ``ok``             the message is exactly one valid result object
    ``ok_extracted``   a valid result object was found inside other text
                       (code fence, prose); the last such object is used
    ``inconsistent``   a result object was found but status and claims disagree
                       (answered without claims, or insufficient with claims)
    ``unparsed``       no result object was found

    Nothing is repaired: for ``inconsistent`` and ``unparsed`` the caller
    reports an error and keeps the raw text.
    """
    text = (text or "").strip()
    found = None
    for value, start, end in _json_objects(text):
        if "status" in value and "claims" in value:
            found = (value, start == 0 and end == len(text))
    if found is None:
        return {"status": None, "claims": [], "parse_status": "unparsed"}
    value, exact = found
    status = value["status"] if value["status"] in ("answered", "insufficient") else None
    claims = _normalise_claims(value["claims"])
    if status is None or claims is None:
        return {"status": None, "claims": [], "parse_status": "unparsed"}
    if bool(claims) != (status == "answered"):
        return {"status": status, "claims": claims, "parse_status": "inconsistent"}
    return {"status": status, "claims": claims, "parse_status": "ok" if exact else "ok_extracted"}


def strip_fence(text: str) -> tuple[str, bool]:
    """Remove one surrounding Markdown code fence. Returns the text and whether a fence was removed."""
    stripped = (text or "").strip()
    match = re.fullmatch(r"```(?:json|JSON)?\s*\n(.*?)\n?```", stripped, re.DOTALL)
    return (match.group(1).strip(), True) if match else (stripped, False)


def strict_final(raw: str) -> dict:
    """Apply the registered P5 format including a single optional Markdown fence.

    The permissive parser remains available for diagnostics. Never recover a
    candidate from surrounding prose or silently drop a second answer.
    """
    text, fenced = strip_fence(raw)

    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    failure = {"status": None, "claims": [], "parse_status": "unparsed"}
    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return failure
    if not isinstance(obj, dict) or set(obj) != {"status", "claims"} or not isinstance(obj["claims"], list):
        return failure
    for claim in obj["claims"]:
        if not isinstance(claim, dict) or set(claim) != {"text", "pages"}:
            return failure
        ids = claim["pages"]
        if not isinstance(ids, list) or not all(isinstance(s, str) and s.strip() for s in ids):
            return failure
        if len(set(s.strip() for s in ids)) != len(ids):
            return failure
    parsed = parse_final(text)
    if fenced and parsed["parse_status"] == "ok":
        parsed["parse_status"] = "ok_fence_stripped"
    return parsed
