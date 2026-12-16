"""S2 · Slide 15 · Lexical channel. Okapi BM25. An item's own length and frequency define its score."""

import re
import unicodedata
from collections import Counter, defaultdict
from html import unescape
from math import log1p

K1 = 1.2
B = 0.75
# Exclude markup and local file names, retain cell text, alt text and link labels.
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s+[^<>]*)?\s*/?>")
_TOKEN = re.compile(r"\d+[.,]\d+|[^\W_]+|<=|>=|≤|≥|<|>|%")


def tokens(text: str) -> list[str]:
    text = _TAG.sub(" ", _LINK.sub(r"\1", text))
    text = unicodedata.normalize("NFKC", unescape(text)).casefold()
    text = text.replace("<=", "≤").replace(">=", "≥")
    return [word.replace(",", ".") for word in _TOKEN.findall(text)]


class BM25:
    """An inverted index over one unit type. Never fill missing hits with zeroes."""

    def __init__(self, documents: dict[str, str]):
        counts = {key: Counter(tokens(text)) for key, text in documents.items()}
        n = len(counts)
        average = sum(counter.total() for counter in counts.values()) / n if n else 0
        self.postings = defaultdict(list)
        if not average:
            return
        frequencies = Counter(term for counter in counts.values() for term in counter)
        for key, counter in counts.items():
            norm = K1 * (1 - B + B * counter.total() / average)
            for term, tf in counter.items():
                df = frequencies[term]
                idf = log1p((n - df + 0.5) / (df + 0.5))
                self.postings[term].append((key, idf * tf * (K1 + 1) / (tf + norm)))

    def score(self, query: str) -> dict[str, float]:
        scores = defaultdict(float)
        for term in sorted(set(tokens(query))):
            for key, value in self.postings.get(term, ()):
                scores[key] += value
        return dict(scores)
