"""Reconstruct the repeated test split without editing the Step 1 benchmark."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP = HERE.parent
SOURCE = STEP.parent / "step1/s6_question_set/test.jsonl"
SOURCE_SHA = "9d93d47e843bc759af7f0a416b3e7d202f73e22b699e69f0aaac379b3dc7e34a"
SEAL = json.loads((HERE / "seal.json").read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def roster():
    raw = SOURCE.read_bytes()
    check(sha(raw) == SOURCE_SHA, "Original benchmark has changed")
    lines = raw.splitlines(keepends=True)
    audit = json.loads((HERE / "audit.json").read_text())
    ids = [json.loads(line)["question_id"] for line in lines]
    check(len(lines) == len(set(ids)) == 114, "Invalid source roster")
    check({ids[i - 1] for i in audit["source_lines"]} == set(audit["excluded"]), "Audit mismatch")
    filtered = b"".join(line for qid, line in zip(ids, lines) if qid not in audit["excluded"])
    check(sha(filtered) == SEAL["filtered_sha256"], "Filtered roster has changed")
    return [json.loads(line) for line in filtered.splitlines()]
