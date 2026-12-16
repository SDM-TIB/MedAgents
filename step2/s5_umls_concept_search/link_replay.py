"""S2 · Slides 16–19 · Replay v1 linking from the stored numerical outputs, without running a model.

The host and the standalone implementation must agree on every mention,
Unicode interval, rejection, candidate, active CUI, score and margin. The
detector spans and candidate arrays are taken as measured. This step does
not estimate entity-linking accuracy or test the correctness of UMLS.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def stages(query, embeddings, edition, folder):
    """Use the original query API with just the numerical operations substituted."""
    import numpy as np

    requests = query.read(folder / "requests.json")
    detections = query.read(folder / "detect.json")["rows"]
    detected = [{(a, b): d for a, b, d in row} for row in detections]
    names = query.read(folder / "unknown.json")
    candidates = query.read(folder / "search.json")["rows"] if names else []
    calls = []
    original = embeddings.pack

    def pack(tokenizer, values):
        if names != values:
            raise ValueError("Cache miss order changed")
        ids, flags = original(tokenizer, values)
        if flags != [row["truncated"] for row in candidates]:
            raise ValueError("Tokenization changed")
        calls.append("pack")
        return ids, flags

    def neighbors(vectors, matrix):
        calls.append("search")
        return tuple(np.asarray([row[key] for row in candidates]) for key in ("ids", "scores"))

    with ExitStack() as context:
        context.enter_context(patch.object(query, "detect", return_value=detected))
        context.enter_context(patch.object(embeddings, "pack", pack))
        context.enter_context(patch.object(embeddings, "load_model", return_value=None))
        context.enter_context(patch.object(embeddings, "embed", return_value=None))
        context.enter_context(patch.object(embeddings, "search", neighbors))
        outputs = query.link_texts(edition, requests, device="cuda", candidates=True)
    if calls != (["pack", "search"] if names else []):
        raise ValueError("Incomplete replay")
    return outputs


def offline(folder, root):
    """Child entry point, run isolated. The caller passes the repository root and private folder."""
    import json

    edition = root / "build/umls-v1"
    sys.path.insert(0, str(root))
    from step2.s5_umls_concept_search.index import embeddings, query

    outputs = stages(query, embeddings, edition, folder)
    with (folder / "links.jsonl").open(encoding="utf-8") as source:
        for replay, actual in zip(outputs, source, strict=True):
            if replay != json.loads(actual):
                raise ValueError("Standalone and split decisions differ")
    print(
        json.dumps(
            {
                "requests": len(outputs),
                "mentions": sum(len(r["mentions"]) for r in outputs),
                "candidates": sum(len(m["candidates"]) for r in outputs for m in r["mentions"]),
                "all_fields_equal": True,
            }
        )
    )


def audit(folder, index, python):
    import json

    from step2.s4_combined_search.run_comparison import _load
    from step2.s5_umls_concept_search import concept_search
    from step2.s5_umls_concept_search import link_questions as concept_queries
    from step2.s5_umls_concept_search import run_record as record
    from step2.shared.records import ROOT, checked_dir, inputs, require

    source = inputs(ROOT)
    index = checked_dir(ROOT, index, "build")
    _, _, queries, _, _ = _load(ROOT, index, source)
    files = concept_queries.manifest(source)
    checked, linked = concept_search.checked_links(folder, index, queries, files)
    evidence = [
        Path(__file__),
        ROOT / concept_search.SIDE,
        concept_queries.EDITION / "SHA256SUMS",
        checked / "manifest.json",
        checked / "links.jsonl",
    ]
    params = {"inference": False, "selection": False, "input": checked.name}
    with record.run("concept-replay", evidence, params) as out:
        replay = subprocess.check_output(
            [python, "-B", "-I", Path(__file__), "--child", checked, ROOT],
            env={"PATH": os.environ["PATH"], "OMP_NUM_THREADS": "1", "LANG": "C.UTF-8"},
        )
        result = json.loads(replay)
        require(result["requests"] == len(linked) and result["all_fields_equal"] is True, "Partial replay")
        record.write(out / "match.json", result)
        print(result)


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        offline(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--queries", type=Path, required=True)
        cli.add_argument("--index", type=Path, required=True)
        cli.add_argument("--link-python", type=Path, required=True)
        args = cli.parse_args()
        audit(args.queries, args.index, args.link_python)
