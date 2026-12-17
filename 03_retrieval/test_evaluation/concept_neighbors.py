"""Exhaustive BioELX search over the original alias matrix on the index host."""

import json
import sys
from pathlib import Path

import numpy as np

work = Path(sys.argv[1])
aliases = np.load(work / "aliases.npz")
vectors = aliases["vectors"].astype(np.float32)
kb = np.load(sys.argv[2], mmap_mode="r")
assert kb.shape == (8580995, 1024) and kb.dtype == np.float16
assert len(vectors) == len(json.loads((work / "unknown.json").read_text()))
best = [[] for _ in vectors]
for start in range(0, len(kb), 65536):
    scores = vectors @ kb[start : start + 65536].astype(np.float32).T
    for hits, row in zip(best, scores, strict=True):
        cutoff = np.partition(row, -32)[-32]
        hits.extend(
            (-float(row[i]), int(start + i)) for i in np.flatnonzero(row >= cutoff)
        )
        hits.sort()
        del hits[32:]
records = [
    dict(truncated=bool(flag), ids=[i for _, i in hits], scores=[-s for s, _ in hits])
    for flag, hits in zip(aliases["flags"], best, strict=True)
]
with (work / "search.json").open("x") as out:
    json.dump({"rows": records, "device": "cpu"}, out)
