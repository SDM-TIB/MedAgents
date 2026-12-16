"""S2 · Shared · Bridge from this repository to the study's frozen search.

The study froze its search with the archive's code paths (retrieval/…) and file names
(benchmark/…, corpus/…). This repository moved the same code into step2/ and changed only
paths, imports and comments (see protocols/DEVIATIONS.md). protocols/P2-study-map.tsv records,
per file, the current path and digest next to the study path and digest. With it, the stored
study artifacts (index, GPU outputs, evaluation run) can be replayed here without new inference.

Columns: path, sha256, study_path, study_sha256. "-" marks a file that exists on one side only.
Regenerate after any code change: python -m step2.shared.study_map
"""

from __future__ import annotations

import csv
from pathlib import Path

from step2.shared.records import (
    DB,
    LOCK,
    LOCK_KEY,
    PROTOCOL,
    ROOT,
    SIDECAR,
    code_hashes,
    digest,
    lock_hashes,
    read,
    require,
    verify,
)

MAP = "protocols/P2-study-map.tsv"
STUDY_SIDECAR = "protocols/P2.sha256"  # byte-identical copy of the study's code lock
FROZEN = "step2/s4_combined_search/FROZEN.yaml"
W = "step2/s1_search_models/embedding_worker/"
PORTED = {
    "step2/shared/records.py": "retrieval/records.py",
    "step2/shared/corpus.py": "retrieval/corpus.py",
    "step2/s1_search_models/bm25.py": "retrieval/channels/bm25.py",
    **{W + f"{m}.py": f"retrieval/gpu/{m}.py" for m in
       "__init__ backends cuda_utils io_schema models scoring storage worker".split()},
    "step2/s2_text_search/translate_corpus.py": "retrieval/translation.py",
    "step2/s2_text_search/contextual_prefix.py": "retrieval/enrichment.py",
    "step2/s2_text_search/text_embedding_channel.py": "retrieval/channels/text_emb.py",
    "step2/s3_figure_search/image_embedding_channel.py": "retrieval/channels/image_emb.py",
    "step2/s4_combined_search/fusion.py": "retrieval/channels/fusion.py",
    "step2/s4_combined_search/metrics.py": "retrieval/metrics.py",
    "step2/s4_combined_search/search_jobs.py": "retrieval/adapter.py",
    "step2/s4_combined_search/run_comparison.py": "retrieval/pipeline.py",
    "step2/s4_combined_search/frozen_search.py": "retrieval/live.py",
    "step2/__main__.py": "retrieval/__main__.py",
}


def build(root: Path = ROOT) -> Path:
    """Write the map from the working tree and the study digests stored in FROZEN.yaml."""
    study = read(root / FROZEN)["inputs_sha256"]["code"]
    current = code_hashes()
    require(set(PORTED.values()) <= set(study) and set(PORTED) <= set(current), "Unknown mapped file")
    rows = [(p, current[p], PORTED.get(p, "-"), study.get(PORTED.get(p), "-")) for p in sorted(current)]
    rows += [("-", "-", s, study[s]) for s in sorted(set(study) - set(PORTED.values()))]
    with (root / MAP).open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(("path", "sha256", "study_path", "study_sha256"))
        writer.writerows(rows)
    return root / MAP


def study_code(root: Path = ROOT) -> dict[str, str]:
    """The study's code inventory, valid only while every current file matches the locked map."""
    verify(root / MAP, lock_hashes(root / SIDECAR).get(MAP))
    with (root / MAP).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    current = {r["path"]: r["sha256"] for r in rows if r["path"] != "-"}
    require(current == code_hashes(), "Search code differs from the study map")
    return {r["study_path"]: r["study_sha256"] for r in rows if r["study_path"] != "-"}


def study_view(source: dict, root: Path = ROOT) -> dict:
    """Rename a current input snapshot to the names the study recorded."""
    names = {**LOCK_KEY, LOCK: "benchmark/LOCK.sha256", PROTOCOL: PROTOCOL, DB: DB}
    require(set(source["files"]) <= set(names) | {SIDECAR}, "Unknown input")
    files = {names[k]: v for k, v in source["files"].items() if k != SIDECAR}
    files[STUDY_SIDECAR] = digest(root / STUDY_SIDECAR)
    return {"files": files, "code": study_code(root)}


def same_source(recorded: dict, source: dict, root: Path = ROOT) -> bool:
    """True for a snapshot of this repository or for the identical study snapshot."""
    if recorded == source:
        return True
    try:
        return recorded == study_view(source, root)
    except (KeyError, ValueError, OSError):
        return False


if __name__ == "__main__":
    print(build().relative_to(ROOT))
