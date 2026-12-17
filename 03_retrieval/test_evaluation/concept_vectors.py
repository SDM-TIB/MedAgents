"""Encode previously unseen aliases with the original BioELX tokenizer and model."""

import json
from pathlib import Path

import numpy as np
import torch
from step2.s5_umls_concept_search.index import embeddings as enc

torch.manual_seed(20261214)
src = Path("inputs/bioelx")
ids, flags = enc.pack(enc.tokenizer(src), json.load(open("unknown.json")))
vectors = enc.embed(enc.load_model(src, "cuda"), ids, 1536)
np.savez("aliases.npz", vectors=vectors.cpu().numpy(), flags=np.array(flags))
