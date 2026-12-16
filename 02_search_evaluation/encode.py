"""Encode only question strings with the pinned P2 CUDA backends."""

import json

import numpy as np
import torch
from step2.s1_search_models.embedding_worker.backends import create_backend
from step2.s1_search_models.embedding_worker.models import (
    NEMOTRON_MODEL_KEY,
    PPLX_LATE_MODEL_KEY,
)

torch.manual_seed(20261213)
texts = [x["text"] for x in json.load(open("requests.json"))]
for name, key in [("dense", NEMOTRON_MODEL_KEY), ("late", PPLX_LATE_MODEL_KEY)]:
    print(name, flush=True)
    model = create_backend(key, attn_implementation="sdpa")
    vectors, _, _ = model.encode_queries(texts, batch_size=1, allow_oom_backoff=False)
    assert len(vectors) == len(texts)
    if name == "dense":
        np.save("dense.npy", np.asarray(vectors, dtype=np.float32))
    else:
        np.save("late.npy", np.concatenate(vectors).astype(np.float16))
        np.save("offsets.npy", np.cumsum([0] + [len(v) for v in vectors]))
    model.close()
