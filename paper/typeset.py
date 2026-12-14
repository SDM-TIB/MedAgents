"""Plain text and numeric cells for the local LaTeX editions.

Only literal templates contain TeX. Escape input values before interpolation.
Fractions are printed as percentages. Differences use percentage points.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

from eval.core import require
from retrieval.metrics import SINGLES

from .render import _tex as tex

ENCODERS = {"dense": "Dense", "late": "Late", "bm25": "BM25", "bm25_en": "BM25 EN"}
UNITS = {
    "page": "page",
    "chunk": "chunk",
    "context": "context",
    "caption": "caption",
    "image": "page image",
    "crop": "crop",
}


def search(name: str) -> str:
    """Use one unambiguous English label for every single retrieval channel."""
    if name in SINGLES:
        prefix, unit = name.rsplit("_", 1)
        return ENCODERS[prefix] + " " + UNITS[unit]
    head, *parts = name.split("+")
    require(head == "rrf" and parts and all(x in SINGLES for x in parts), "Invalid search name")
    return "RRF (" + " + ".join(search(x) for x in parts) + ")"


def value(x, *, signed=False, digits=1):
    if x is None or x == "":
        return "n/a"
    n = float(x)
    require(math.isfinite(n) and (-1 if signed else 0) <= n <= 1, "Invalid reported fraction")
    sign = "+" if signed and n > 0 else ""
    return sign + f"{100 * n:.{digits}f}"


def ci(bounds, *, signed=False, digits=1):
    if not bounds or any(x is None or x == "" for x in bounds):
        return "n/a"
    require(len(bounds) == 2 and float(bounds[0]) <= float(bounds[1]), "Invalid interval")
    return "[" + ", ".join(value(x, signed=signed, digits=digits) for x in bounds) + "]"


def rate(cell):
    require(cell["count"] <= cell["denominator"], "Invalid count")
    return str(cell["count"]) + "/" + str(cell["denominator"])


def fill(source, **fields):
    """Refuse unused entries and missing data in templates."""
    names = set(re.findall(r"@@([a-z0-9_]+)@@", source))
    require(names == fields.keys(), "Template and supplied values differ")
    return re.sub(r"@@([a-z0-9_]+)@@", lambda m: str(fields[m[1]]), source.strip()) + "\n"


def tabular(headers: Iterable, rows: Iterable, align=None):
    """A booktabs table with plain data. All cell contents are escaped exactly once."""
    headers = list(headers)
    pattern = align or "l" + "r" * (len(headers) - 1)
    require(re.fullmatch(r"[lrc]+", pattern) and len(pattern) == len(headers), "Invalid table alignment")

    def line(items):
        require(len(items) == len(headers), "Unexpected number of columns")
        return " & ".join(tex(str(v)) for v in items) + r" \\"

    return "\n".join(
        [
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + pattern + r"@{}}",
            r"\toprule",
            line(headers),
            r"\midrule",
            *[line(row) for row in rows],
            r"\bottomrule",
            r"\end{tabular*}",
        ]
    )


def acm_table(caption, key, headers, rows, *, align=None):
    require(re.fullmatch(r"[a-z]+", key), "Invalid table label")
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\caption{" + tex(caption) + "}",
            r"\label{tab:" + key + "}",
            r"\small\setlength{\tabcolsep}{2pt}",
            tabular(headers, rows, align),
            r"\end{table}",
        ]
    )


def split_counts(split):
    for key, label in (
        ("brink", "BRINK-derived"),
        ("kg_multihop", "Two statements"),
        ("kg_figure", "Figure-based"),
        ("gap", "Targeted gap"),
    ):
        yield (label, *(split[group]["pairs_by_origin"][key] for group in ("dev", "test", "overall")))
    for key, label in (
        ("pairs", "Question pairs"),
        ("formulations", "Formulations"),
        ("families", "Families"),
    ):
        yield (label, *(split[group][key] for group in ("dev", "test", "overall")))


def p2_rows(data):
    return {(r["method"], r["stratum"]): r for r in data["retrieval"]["rows"]}


def method_order(data):
    """Channel order is fixed across technical tables. Fusion names follow the P2 output."""
    names = {m for m, group in p2_rows(data) if group == "all"}
    require(names >= set(SINGLES), "Incomplete retrieval matrix")
    return [*SINGLES, *sorted(names - set(SINGLES))]


def p2_label(methods, method):
    return search(method) if method in SINGLES else f"Fusion {methods.index(method) - len(SINGLES) + 1}"
