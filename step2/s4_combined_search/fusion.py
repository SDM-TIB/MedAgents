"""S2 · Slide 20 · Reciprocal rank fusion (k = 60). Rank by distinct image before combining channels."""

import math
from collections import defaultdict
from dataclasses import dataclass

RRF_K = 60


@dataclass(frozen=True, slots=True)
class Hit:
    page_id: str
    image_sha256: str
    score: float


def collapse(scores: dict[str, float], items: dict[str, dict]) -> list[Hit]:
    """Take the best item for each image, using stable, label-blind ties."""
    best = {}
    for item_id, score in scores.items():
        if not math.isfinite(score):
            raise ValueError("Non-finite score")
        item = items[item_id]
        sha, page = item["image_sha256"], item["page_id"]
        old = best.get(sha)
        if old is None or (-score, page) < (-old.score, old.page_id):
            best[sha] = Hit(page, sha, score)
    return sorted(best.values(), key=lambda hit: (-hit.score, hit.image_sha256))


def rrf(rankings: list[list[Hit]]) -> list[Hit]:
    """One vote per channel and image. No vote for a missing image."""
    votes = defaultdict(list)
    representatives = {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, start=1):
            sha = hit.image_sha256
            if sha in seen:
                raise ValueError("Duplicate image in channel ranking")
            seen.add(sha)
            votes[sha].append(1.0 / (RRF_K + rank))
            candidate = (rank, hit.page_id)
            representatives[sha] = min(representatives.get(sha, candidate), candidate)
    hits = [Hit(representatives[sha][1], sha, math.fsum(parts)) for sha, parts in votes.items()]
    return sorted(hits, key=lambda hit: (-hit.score, hit.image_sha256))
