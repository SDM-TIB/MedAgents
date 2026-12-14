"""Non-semantic checks of reported labels, numbers and their cited table cells.

A mismatch is a lead for inspection. OCR does not supersede the image. No string
operation can establish a factual pass or attach a value to the right patient.
"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

from infra.refine.literal import DIMENSION, normalize, ocr_tokens

# Keep the original literal-match diagnostic unchanged for comparability.
# Narrative answers can put a linking word between a heading and its value.
GRADE = re.compile(
    r"\b(class(?: of recommendation)?|cor|level(?: of evidence)?|evidence level|loe)"
    r"(?:\s+(?:of|is))?\s*[:\-]?\s*([iv]{1,3}[ab]?|[123][ab]?|[abc](?:[-‐‑](?:nr|r|ld|eo))?)\b"
)
CLASS = re.compile(r"(?:i|ii|iia|iib|iii|1|2|2a|2b|3)")
LEVEL = re.compile(r"(?:[abc]|b-(?:nr|r)|c-(?:ld|eo))")
NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)")
ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
CELL = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
SEVERITY = re.compile(r"\b(?:nyha|functional|killip|ccs|ehra)\s*$")


def code(value):
    """Use the benchmark's numeric to Roman class normalization."""
    value = normalize(value).replace("‐", "-").replace("‑", "-")
    if value[:1] in ("1", "2", "3"):
        return "i" * int(value[0]) + value[1:]
    return value


def printed(text):
    """Extract labels by dimension. Do not equate symptom classes to advice."""
    values = {"class": [], "level": []}
    text = normalize(text).replace("*", "")
    for match in GRADE.finditer(text):
        name, value = match.groups()
        label = "class" if name.startswith("class") or name == "cor" else "level"
        if label == "class" and SEVERITY.search(text[: match.start()]):
            continue
        value = code(value)
        if (CLASS if label == "class" else LEVEL).fullmatch(value):
            values[label].append(value)
    return values


def compare_labels(question, claims):
    """Records agreement on the requested axis without penalizing other information."""
    task = question["task_type"]
    dimension = DIMENSION.get(task)
    if not dimension:
        return None
    target = printed(question["reference"])[dimension]
    if task == "mh_compare":
        # Identical grades in different settings are two requested results.
        parts = [printed(s)[dimension] for s in question["reference"].split(";")]
        if len(parts) != 2 or not all(len(part) == 1 for part in parts):
            return "unreadable_reference"
        target = [part[0] for part in parts]
    if len(target) != (2 if task == "mh_compare" else 1):
        return "unreadable_reference"
    if not claims:
        return "no_answer"
    values = [v for c in claims for v in printed(c["text"])[dimension]]
    if not values:
        return "no_label"
    if len(target) == 1:
        if len(set(values)) != 1:
            return "multiple_values"
        return "same" if values[0] == target[0] else "different"
    if len(values) < len(target):
        return "incomplete"
    if len(values) > len(target):
        return "multiple_values"
    if values == target:
        return "same"
    return "different_order" if sorted(target) == sorted(values) else "different"


def table_rows(source):
    """Conservative pairs in adjacent printed cells of the same OCR row."""
    for row in ROW.findall(source):
        cells = CELL.findall(row)
        for i in range(1, len(cells) - 1):
            strength, level = (code(re.sub(r"<[^>]*>", "", cell).strip()) for cell in cells[i : i + 2])
            if not (CLASS.fullmatch(strength) and LEVEL.fullmatch(level)):
                continue
            statement = ocr_tokens(cells[i - 1])
            if len(statement) >= 3:
                yield (strength, level), statement


def numbers(text):
    return set(NUMBER.findall(normalize(re.sub(r"</?[a-zA-Z][^>]*>", " ", text))))


def pair_signal(claim, pages):
    """Separate finding a pair anywhere from matching its surrounding text."""
    values = printed(claim)
    if not all(values.values()):
        return None
    if not all(len(set(parts)) == 1 for parts in values.values()):
        return "multiple_pairs"
    target = values["class"][0], values["level"][0]
    rows = [row for page in pages for row in table_rows(page.content_md)]
    if not rows:
        return "no_readable_rows"
    # The question may concern a different row from a supplemental claim.
    # A row link requires shared wording in this claim itself.
    tokens = ocr_tokens(claim)
    linked = {
        pair
        for pair, text in rows
        if SequenceMatcher(None, tokens, text, autojunk=False).find_longest_match().size >= 8
    }
    if len(linked) == 1:
        return "same_in_shared_text" if target in linked else "different_in_shared_text"
    if len(linked) > 1:
        return "several_rows"
    return "pair_only" if target in {pair for pair, _ in rows} else "pair_not_found"


def inspect(question, claims, page):
    """Keep every observation attributable to a claim. No claim text leaves this function."""
    signals = []
    for i, claim in enumerate(claims, 1):
        pages = [p for pid in claim["pages"] if (p := page(pid)) is not None]
        text = claim["text"]
        added = numbers(text) - numbers(question["question"])
        missing = added.difference(*(numbers(p.content_md) for p in pages))
        years = {str(getattr(p, "year", None)) for p in pages}
        signals.append(
            {
                "claim": i,
                "new_numbers": len(added),
                "numbers_absent_from_ocr": len(missing),
                "numbers_matching_document_year_only": len(missing & years),
                "grade_pair": pair_signal(text, pages),
                "without_source": not pages,
            }
        )
    return {
        "requested_grade": compare_labels(question, claims),
        "opening_grade": compare_labels(question, claims[:1])
        if question["task_type"] in ("cor", "loe")
        else None,
        "checks": signals,
        "numeric_gap": any(s["numbers_absent_from_ocr"] for s in signals),
        "numeric_gap_beyond_year": any(
            s["numbers_absent_from_ocr"] > s["numbers_matching_document_year_only"] for s in signals
        ),
        "paired_grade_flag": any(s["grade_pair"] == "different_in_shared_text" for s in signals),
    }


def summary(data):
    claims = [c for r in data for c in r["checks"]]
    return {
        "requested_grades": dict(Counter(r["requested_grade"] for r in data if r["requested_grade"])),
        "first_claim_single_grade_questions": dict(
            Counter(r["opening_grade"] for r in data if r["opening_grade"])
        ),
        "questions_with_grade_pairs": sum(any(c["grade_pair"] for c in r["checks"]) for r in data),
        "grade_pairs_by_claim": dict(Counter(c["grade_pair"] for c in claims if c["grade_pair"])),
        "answers_with_quantity": sum(any(c["new_numbers"] for c in r["checks"]) for r in data),
        "answers_with_unlocated_quantity": sum(r["numeric_gap"] for r in data),
        "unlocated_beyond_document_year": sum(r["numeric_gap_beyond_year"] for r in data),
        "claims": len(claims),
        "claims_without_source": sum(c["without_source"] for c in claims),
    }
