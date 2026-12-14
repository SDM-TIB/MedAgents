"""Literal answer phrases, ordered printed labels and repeated OCR near a source box.

These are mechanical diagnostics. A matching string may be negated or attributed to
the wrong condition. A different citation or paraphrase may supply valid evidence.
"""

from __future__ import annotations

import html
import re
import unicodedata
from difflib import SequenceMatcher

LABEL = re.compile(
    r"\b(class(?: of recommendation)?|cor|level(?: of evidence)?|evidence level|loe)"
    r"\s*[:\-]?\s*([iv]{1,3}[ab]?|[123][ab]?|[abc](?:[-‐‑](?:nr|r|ld|eo))?)\b"
)
DIMENSION = {"cor": "class", "loe": "level", "mh_compare": "class"}


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def labels(text):
    """Retain the printed values, order and multiplicity. Drop only label variants."""
    return [
        ("class" if name.startswith("class") or name == "cor" else "level", code)
        for name, code in LABEL.findall(normalize(text).replace("*", ""))
    ]


def words(text):
    return re.findall(r"\w+|[≠=+%<>≤≥±/]", normalize(text))


def contains(phrase, text):
    return bool(phrase) and any(text[i : i + len(phrase)] == phrase for i in range(len(text)))


def wording(question, claims):
    """Assess one requested dimension at a time, keeping other printed labels separate."""
    dimension = DIMENSION.get(question["task_type"])
    result = [p for claim in claims for p in labels(claim["text"])]
    reference = question["reference"]
    if dimension:
        expected = [v for k, v in labels(reference) if k == dimension]
        printed = [v for k, v in result if k == dimension]
        target = bool(expected) and printed == expected
        kind = "ordered_labels"
        available = bool(expected)
    else:
        expected = words(reference)
        target = any(contains(expected, words(c["text"])) for c in claims)
        kind = "phrase"
        available = bool(expected)
    return {
        "mode": kind,
        "reference_readable": available,
        "literal": target,
        "other_label": any(k != dimension for k, _ in result),
        "words": sum(len(c["text"].split()) for c in claims),
    }


def ocr_tokens(text):
    return re.findall(r"\b\w+\b", html.unescape(re.sub(r"<[^>]*>", " ", text)).lower())


def touches(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def repeated(question, missing, cited, page):
    """Longest identical word run between a touched layout block and a different citation."""
    terms = {w for w in ocr_tokens(question["question"]) if len(w) >= 4}
    boxes = [r["box"] for r in question["evidence"] if r["page_id"] == missing]
    blocks = [
        ocr_tokens(block.get("text") or "")
        for block in page(missing).layout
        if block.get("box") and any(touches(block["box"], b) for b in boxes)
    ]
    best = (0, 0)
    for pid in sorted(cited):
        other = page(pid)
        if other is None or pid == missing:
            continue
        matcher = SequenceMatcher(None, [], ocr_tokens(other.content_md), autojunk=False)
        for block in blocks:
            matcher.set_seq1(block)
            for span in matcher.get_matching_blocks():
                shared = len(terms.intersection(block[span.a : span.a + span.size]))
                best = max(best, (span.size, shared))
    return best


def duplication(question, claims, page):
    references = {r["page_id"] for r in question["evidence"]}
    cited = {p for c in claims for p in c["pages"]}
    missing = references - cited
    spans = [repeated(question, pid, cited, page) for pid in sorted(missing)]
    alternatives = (
        spans
        if not cited & references
        else [repeated(question, pid, cited - references, page) for pid in sorted(missing)]
    )
    return {
        "missing_pages": len(missing),
        "largest_repeat": max((n for n, _ in spans), default=None),
        "repeat_12_any": any(n >= 12 for n, _ in spans),
        "repeat_12_all": bool(spans) and all(n >= 12 for n, _ in spans),
        "repeat_12_alternative": bool(alternatives) and all(n >= 12 for n, _ in alternatives),
        "repeat_12_terms": bool(alternatives) and all(n >= 12 and k >= 2 for n, k in alternatives),
        "repeat_20_terms": bool(alternatives) and all(n >= 20 and k >= 2 for n, k in alternatives),
    }
