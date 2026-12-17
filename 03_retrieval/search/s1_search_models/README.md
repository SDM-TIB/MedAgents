# S2 · Slide 15 · Search models fixed in advance

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../../docs/reproduce.md).

| Channel | Model | Revision | Licence | Scoring |
|---|---|---|---|---|
| Lexical | Okapi BM25 (`bm25.py`) | – | – | k1 = 1.2, b = 0.75, positive IDF, NFKC + case folding, no stemming, no stop list |
| Dense | `nvidia/Nemotron-3.5-Embed-8B-BF16` | `a9e9f4e2bcfbebc07bfc37f415e90ec88e3ed894` | OpenMDW-1.1 | one 4096-dim vector, normalized dot product |
| Late | `perplexity-ai/pplx-embed-v2-late-9b` | `e6f9fd05b69356dec68b9b15443d3e963f3d2c09` | MIT | token/patch vectors (128-dim), MaxSim |

`embedding_worker/models.py` is the authoritative registry (prompts, token and image limits). Licences are taken from that registry. Both models are fixed in protocol P2 before any measurement; there is no model contest on the development set. Closed embedding APIs are excluded because their revisions cannot be frozen.

## Embedding worker

`embedding_worker/` encodes text or images on one CUDA GPU, writes resumable shards with SHA-256 digests, scores exactly and verifies the returned files. CPU inference is disabled.

```sh
bash step2/s1_search_models/embedding_worker/setup_worker.sh   # pinned environment + preflight
source .venv-embed/bin/activate
python -m step2.s1_search_models.embedding_worker.worker run --help
```

Settings from P2: BF16 inference, SDPA, default processor sizes, query batch size 1, dense float32 and late float16 storage, float32 scoring. The four jobs (dense/late × text/image) and their exact arguments are written by `python -m step2 prepare` into `gpu_jobs.json`. Run them only on authorized hardware within a bounded job.

Tests: `tests/test_embed_pipeline.py` uses constant vectors and no inference. The check against two real page images runs only with `CARDIOCITE_PRIVATE_IMAGE_SAMPLE=1`.

## Study records

The stored study runs of this experiment are in `records/`. See [`../RECORDS.md`](../RECORDS.md) for what each file holds.
