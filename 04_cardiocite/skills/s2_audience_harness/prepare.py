"""Reconstruct the archived 3B subset from the original local development file."""

import hashlib
import json

from step4.s2_audience_harness.harness import DEV, REPO


def prepare():
    source = REPO / "step1/s6_question_set/dev.jsonl"
    rows = [
        r
        for r in map(json.loads, source.read_text().splitlines())
        if (r["seed_id"], r["audience"]) != ("FIG-0074", "patient")
    ]
    data = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode()
    if (
        hashlib.sha256(data).hexdigest()
        != "0525c1b8b7a05cb5a9cd99525ea8e2b4a2f8eff20a217b57ad1572981b4aa19f"
    ):
        raise ValueError("Source no longer reproduces the development set")
    if DEV.exists() and DEV.read_bytes() == data:
        return DEV
    DEV.parent.mkdir(parents=True, exist_ok=True)
    with DEV.open("xb") as f:
        f.write(data)
    return DEV
