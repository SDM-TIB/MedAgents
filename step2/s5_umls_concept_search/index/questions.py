"""S2 · Slides 16–19 · UMLS index · Link a finite batch of free input texts offline. Returns concept identifiers, never a page ranking."""

import argparse
import json
import os
import sys
from pathlib import Path


def offline():
    """Call before the first model import. No network access and a bounded thread count."""
    os.umask(0o077)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ.setdefault(var, "3")


def main():
    offline()
    from step2.s5_umls_concept_search.index.query import link_texts

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True, help="Private index folder or run folder")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--candidates", action="store_true", help="Also print the candidates of every mention")
    args = p.parse_args()
    items = [json.loads(line) for line in sys.stdin if line.strip()]
    for row in link_texts(args.index, items, device=args.device, candidates=args.candidates):
        print(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
