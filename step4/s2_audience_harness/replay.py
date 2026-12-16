"""Audit the recorded API boundary, skill reads and scores without a model call."""

import json
import random
from pathlib import Path

from step4.s2_audience_harness.harness import (
    CFG,
    DEV,
    REPO,
    SKILLS,
    activate,
    digest,
    discover,
    request,
    score,
)


def replay(directory):
    folder = Path(directory)
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["abort"] or meta["completed"] != 101:
        raise ValueError("Incomplete run")
    for base, key in ((REPO, "inputs"), (folder, "outputs")):
        for path, expected in meta[key].items():
            if digest(base / path) != expected:
                raise ValueError(f"Digest mismatch for {path}")
    rows = {r["question_id"]: r for r in map(json.loads, DEV.read_text().splitlines())}
    keys = sorted(rows)
    random.Random(CFG["order_seed"]).shuffle(keys)
    order = {k: bool(i % 2) for i, k in enumerate(keys)}
    catalog = discover(SKILLS)
    traces = {}
    for line in (folder / "responses.jsonl").read_text().splitlines():
        item = json.loads(line)
        key = item["question_id"]
        menu = sorted(catalog.values(), key=lambda s: s.name, reverse=order[key])
        if key in traces or item["request"] != request(rows[key]["question"], menu):
            raise ValueError("Duplicate or unexpected model input")
        selected, packet = activate(item["response"]["message"], catalog)
        expected = catalog[selected].sha256 if packet else None
        if selected != item["selection"] or expected != item["loaded_sha256"]:
            raise ValueError("Skill dispatch mismatch")
        traces[key] = item
    result = score(rows, traces)
    if result != json.loads((folder / "summary.json").read_text()):
        raise ValueError("Offline scoring mismatch")
    return result
