"""Worker entry for P6: up to 100 pages of the frozen late-image ranking per query.

Loaded next to the sealed retrieval sources. It reads one JSON request per line and
writes one JSON reply per line. Encoding, scoring and stored page vectors are those of
``FrozenSearch.gpu.rankings``. Only the cut-off differs from the frozen ten-page search.
"""

import json
import sys
from contextlib import redirect_stdout

from retrieval.live import FrozenSearch
from retrieval.records import digest, encode, require

CHANNEL = "late_image"
LIMIT = 100
FREEZE = "retrieval/FROZEN.yaml"


def wide(search, query, k):
    """Follow ``FrozenSearch.__call__`` for its single neural channel with a wider cut-off."""
    require(isinstance(query, str) and query.strip(), "Expected non-empty search query")
    require(type(k) is int and 1 <= k <= LIMIT, f"Wide search budget is one to {LIMIT} unique pages")
    query = query.strip()
    with search.lock:
        require(not search.closed, "Closed search object")
        require(
            tuple(search.channels) == (CHANNEL,), "Wide search needs the frozen late-image channel alone"
        )
        rankings = search.gpu.rankings(query)
        require(set(rankings) == {CHANNEL}, "Missing live channel")
        hits = rankings[CHANNEL]
    return [
        {"page_id": hit.page_id, "image_sha256": hit.image_sha256, "score": hit.score, "rank": rank}
        for rank, hit in enumerate(hits[:k], 1)
    ]


def serve(search, freeze_sha256, source, output):
    """Every reply names the channel and the freeze it was computed under."""
    for line in source:
        try:
            request = json.loads(line)
            require(isinstance(request, dict) and set(request) == {"query", "k"}, "Bad search request")
            reply = {"channel": CHANNEL, "freeze_sha256": freeze_sha256, "hits": wide(search, **request)}
        except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
            reply = {"error": type(exc).__name__}
        print(encode(reply), file=output, flush=True)


def main():
    # Keep all model-library output off the line-oriented response channel.
    output = sys.stdout
    with redirect_stdout(sys.stderr), FrozenSearch(worker=True) as search:
        require(search.channels == (CHANNEL,), "Wide search needs the frozen late-image channel alone")
        serve(search, digest(search.root / FREEZE), sys.stdin, output)


if __name__ == "__main__":
    main()
