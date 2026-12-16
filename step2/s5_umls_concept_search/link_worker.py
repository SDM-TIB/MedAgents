"""S2 · Slides 16–19 · Numerical half of the question linker, run on one CUDA GPU.

The stage boundary keeps the licensed vocabulary and the corpus with link_resolve.py.
Only offsets from Liquid and numerical neighbours from BioELX come back.
"""

import json
import os
import time
from pathlib import Path


def search(root, worker, names):
    import numpy as np

    from step2.s5_umls_concept_search.index import embeddings as enc
    from step2.s5_umls_concept_search.index.query import checked

    src = root / "inputs/bioelx"
    for name, checksum in worker["input"]["hashes"].items():
        if name.startswith("bioelx/"):
            checked(root / "inputs" / name, checksum)
    ids, flags = enc.pack(enc.tokenizer(src), names)
    vectors = enc.embed(enc.load_model(src, "cuda"), ids, 1536)
    path = checked(root / "kb.f16.npy", worker["outputs"]["kb.f16.npy"]["sha256"])
    kb = np.load(path, mmap_mode="r", allow_pickle=False)
    if kb.shape != (worker["input"]["aliases"], 1024) or kb.dtype != np.float16:
        raise ValueError("Unexpected matrix shape or precision")
    indices, scores = enc.search(vectors, kb)
    return [
        {"truncated": flag, "ids": ix.tolist(), "scores": values.tolist()}
        for flag, ix, values in zip(flags, indices, scores, strict=True)
    ]


def main():
    import torch

    from step2.s5_umls_concept_search.index import query

    start = time.monotonic()
    root = Path.cwd()
    phase = os.environ["CC_PHASE"]
    worker = query.read(root / "job.json")
    if phase not in {"detect", "search"} or not torch.cuda.is_available():
        raise ValueError("Expected a query phase and CUDA")
    torch.manual_seed(worker["input"]["seed"])
    name = "requests.json" if phase == "detect" else "unknown.json"
    payload = query.read(query.checked(root / name, os.environ["CC_INPUT"]))
    if phase == "detect":
        query.validate_requests(payload)
        spans = query.detect(root, worker, payload, "cuda")
        result = [[[a, b, d] for (a, b), d in sorted(row.items())] for row in spans]
    else:
        result = search(root, worker, payload)
    torch.cuda.synchronize()
    record = {
        "phase": phase,
        "input_sha256": os.environ["CC_INPUT"],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "seconds": time.monotonic() - start,
        "rows": result,
    }
    with (root / f"{phase}.json").open("x") as stream:
        json.dump(record, stream, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
