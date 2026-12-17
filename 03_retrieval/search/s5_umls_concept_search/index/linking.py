"""S2 · Slides 16–19 · UMLS index · Conservative search heuristic. Always preserve the raw candidates and all CUI ties."""

import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer


@dataclass(frozen=True, slots=True)
class Alias:
    id: int
    name: str
    cuis: tuple[str, ...]
    active: tuple[str, ...]


def decode(row):
    if row is None:
        return None
    i, name, cuis, active = row
    return Alias(i, name, tuple(cuis.split(",")), tuple(active.split(",")) if active else ())


def connect(p):
    db = sqlite3.connect(Path(p).resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("pragma query_only=ON")
    return db


class Vocabulary:
    def __init__(self, path, tok):
        self.db = connect(path)
        self.db.execute("pragma cache_size=-100000")
        self.t = Tokenizer.from_file(str(tok))
        self.t.no_truncation()
        self.t.no_padding()
        self.alias = lru_cache(maxsize=60000)(self._alias)

    def exact(self, name):
        return decode(
            self.db.execute("select id,name,cuis,active from alias where name=?", (name,)).fetchone()
        )

    def _alias(self, i):
        a = decode(
            self.db.execute("select id,name,cuis,active from alias where id=?", (int(i),)).fetchone()
        )
        if a is None:
            raise ValueError("missing alias")
        return a

    def truncated(self, name):
        return len(self.t.encode(name).ids) > 25

    def close(self):
        self.alias.cache_clear()
        self.db.close()


@dataclass(frozen=True, slots=True)
class Decision:
    reason: str
    cui: str | None = None
    alias_id: int | None = None
    score: float | None = None
    margin: float | None = None


def decide(surface, truncated, candidates, exact, too_long):
    """Candidates are already sorted by descending vector score. All ties are explicit."""
    if truncated:
        return Decision("truncated")
    if "|" in surface:
        return Decision("cell_boundary")
    if sum(c.isalpha() for c in surface) < 3:
        return Decision("short")
    if not candidates:
        raise ValueError("no candidates")
    first, s = candidates[0]
    if exact:
        if not exact.active:
            return Decision("inactive_exact")
        if len(exact.active) > 1:
            return Decision("ambiguous_exact")
        code = exact.active[0]
        hit = next((v for a, v in candidates if a.id == exact.id), None)
        if hit is None or hit < 0.99:
            return Decision("exact_not_confirmed")
        other = max(
            (v for a, v in candidates if any(c != code for c in a.active)), default=candidates[-1][1]
        )
        if hit - other <= 0.001:
            return Decision("exact_tie")
        return Decision("exact", code, exact.id, hit, hit - other)
    if not first.active:
        return Decision("inactive_top")
    if len(first.active) > 1:
        return Decision("ambiguous_top")
    if s < 0.85:
        return Decision("low_score")
    if too_long(first.name):
        return Decision("truncated_top")
    code = first.active[0]
    other = max((v for a, v in candidates if any(c != code for c in a.active)), default=candidates[-1][1])
    if s - other < 0.03:
        return Decision("small_margin")
    return Decision("semantic", code, first.id, s, s - other)
