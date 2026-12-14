"""Locate additional numbers on cited sheets. No inference about units or clinical meaning."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

from eval.core import require
from infra.refine import figure_labels
from infra.refine.signals import numbers

GROUPED = re.compile(r"[1-9]\d{0,2}(?:,\d{3})+")


class Sources:
    """Load a verified text layer only for a cited page with missing OCR values."""

    def __init__(self):
        self.files = {}
        self.read = lru_cache(maxsize=128)(self._read)

    def _read(self, document, sheet):
        import pymupdf

        if document not in self.files:
            self.files[document] = figure_labels.source(document)
        with pymupdf.open(self.files[document]) as pdf:
            require(1 <= sheet <= len(pdf), "Invalid PDF sheet")
            return numbers(pdf[sheet - 1].get_text("text", sort=False))


def locate(missing, pages, sources):
    """Report each additional value once per claim, in order of the evidence checked."""
    if not missing:
        return {}
    labels = set().union(*(numbers(p.label()) for p in pages))
    pdf = set().union(*(sources.read(p.doc_id, p.page_num) for p in pages))
    ocr = set().union(*(numbers(p.content_md) for p in pages))
    counts = Counter()
    for value in missing:
        if value in pdf:
            counts["pdf_text"] += 1
        elif value in labels:
            counts["document_label"] += 1
        elif GROUPED.fullmatch(value) and value.replace(",", "") in pdf | ocr:
            # The punctuation itself can be meaningful. Preserve as a flag.
            counts["possible_thousands_separator"] += 1
        else:
            counts["unlocated"] += 1
    return dict(counts)


def enrich(question, claims, checks, page, sources):
    for claim, check in zip(claims, checks, strict=True):
        if not check["numbers_absent_from_ocr"]:
            continue
        pages = [p for pid in claim["pages"] if (p := page(pid)) is not None]
        added = numbers(claim["text"]) - numbers(question["question"])
        missing = added.difference(*(numbers(p.content_md) for p in pages))
        check["number_locations"] = locate(missing, pages, sources)
        require(
            sum(check["number_locations"].values()) == check["numbers_absent_from_ocr"],
            "Incomplete number trace",
        )


def summary(positive):
    counts = Counter()
    unresolved = 0
    for row in positive:
        these = Counter()
        for check in row["checks"]:
            these.update(check.get("number_locations", {}))
        counts.update(these)
        unresolved += bool(these["unlocated"])
    return {"number_locations_by_claim": dict(counts), "answers_with_unlocated_value": unresolved}
