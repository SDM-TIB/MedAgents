# CardioCite GPU embedding worker (`retrieval/gpu/`)

Step 2 embeds text and images with two models chosen before the development measurements.

| Key | Hugging Face repository | Pinned revision (SHA) | License | Architecture / mode | Output / scoring |
|---|---|---|---|---|---|
| `nemotron-3.5-embed-8b` | `nvidia/Nemotron-3.5-Embed-8B-BF16` | `a9e9f4e2bcfbebc07bfc37f415e90ec88e3ed894` | OpenMDW-1.1 | `Mistral3Model` (`Ministral3` + `Pixtral`), `is_causal=false`, mean pooling + L2 norm | One 4096-dim vector per document/query, cosine (= dot product) |
| `pplx-embed-v2-late-9b` | `perplexity-ai/pplx-embed-v2-late-9b` | `e6f9fd05b69356dec68b9b15443d3e963f3d2c09` | MIT | `Qwen3_5Model` (24 `linear_attention` + 8 `full_attention`, `is_causal=false`), 4096→128 dense + `MultiVectorMask` + L2 norm, **symmetric 9B/9B** | Variable token/patch matrix `(L_i, 128)`, exact **MaxSim** in `float32` |

The registry in `models.py` is the authoritative copy of these values.

## Where this worker fits

The worker encodes inputs, writes resumable shards, scores stored vectors and verifies the returned files.

- [Prepare the search index](../README.md) with `python -m retrieval prepare`. This writes `gpu_jobs.json` with the exact arguments for each job. Results land in `gpu/{dense,late}-{text,image}/` inside the index.
- [Run a finite GPU job](../../infra/retrieval_gpu/README.md) with the controller. It provisions the worker on one leased GPU and returns verified shards. The same controller supports resuming an interrupted job.
- [Keep and restore the index](../../docs/study.md#reuse-and-privately-archive-a-frozen-index) specified by the relative path in `retrieval/FROZEN.yaml`. The worker writes corpus vectors once. Live searches encode the new query and reuse those stored vectors.

Only use the examples below on an authorized CUDA host within a bounded job.

## Primary sources

- The [pinned Nemotron configuration](https://huggingface.co/nvidia/Nemotron-3.5-Embed-8B-BF16/tree/a9e9f4e2bcfbebc07bfc37f415e90ec88e3ed894) applies mean pooling including prompts and normalization. It uses `query: ` and `passage: `, up to 32,768 tokens and a default longest image edge of 1,120 pixels (maximum 1,540). See [Babakhin et al.](https://arxiv.org/abs/2612.02850).
- The [pinned PPLX configuration](https://huggingface.co/perplexity-ai/pplx-embed-v2-late-9b/tree/e6f9fd05b69356dec68b9b15443d3e963f3d2c09) limits queries to 1,024 tokens and documents to 4,096. A bias-free projection maps 4,096 dimensions to 128. The document mask removes ASCII punctuation before normalization. See [Krimmel et al.](https://arxiv.org/abs/2610.29523).
- The [package lock](requirements.lock.txt) pins `sentence-transformers==6.1.0` and `transformers==5.20.0`.

## Files

Each input is UTF-8 JSONL with unique string identifiers.

| Role | Example record |
| --- | --- |
| Text corpus | `{"id":"d1","text":"Example text"}` |
| Page or crop | `{"id":"i1","image":"images/page.webp"}` |
| Query | `{"id":"q1","text":"Example question"}` |

Image paths are relative to `--image-root`. The loader rejects absolute paths and `..` components. It follows symlinks inside the root, including the study's read-only data link.

| Output under `--output-dir` | Contents |
| --- | --- |
| `shards/{document,query}/shard_XXXXX/` | Atomically written shards and `shard_meta.json` with input and file digests |
| `corpus/`, `queries/` | Memory-mappable arrays, `ids.jsonl` and `index_meta.json` |
| `rankings.jsonl` | Query identifier, model key and revision, modality, similarity, candidate count and ordered hits with rank, ID and score. Use `--top-k 0` for every candidate. |
| `manifest.json` | Revision, inputs, seed, parameters, hardware, peak VRAM, timings, resumption, memory retries, failures and file digests |

A dense index stores `embeddings.npy` of shape `(N, 4096)`. A late-interaction index stores `tokens.npy` of shape `(T, 128)` and `offsets.npy` with `N + 1` int64 positions.

## Commands (CUDA required)

```bash
# 1. Set up the environment once on the GPU host (checks CUDA and runs the preflight)
bash retrieval/gpu/vast_setup.sh
source .venv-embed/bin/activate

# 2. Encode a text corpus and queries with Nemotron
python3 -m retrieval.gpu.worker run \
  --model nemotron-3.5-embed-8b \
  --modality text \
  --corpus build/inputs/pages_text.jsonl \
  --queries build/inputs/dev_queries.jsonl \
  --output-dir build/embed-nemotron-text \
  --batch-size 16 --shard-size 512 --top-k 0

# 3. Encode full-page images and queries with the same PPLX model
python3 -m retrieval.gpu.worker run \
  --model pplx-embed-v2-late-9b \
  --modality image \
  --corpus build/inputs/pages_images.jsonl \
  --image-root . \
  --queries build/inputs/dev_queries.jsonl \
  --output-dir build/embed-pplx-pages \
  --dtype bfloat16 --storage-dtype float16 \
  --batch-size 2 --shard-size 64 --top-k 0

# 4. Integrity check after completion or transfer
python3 -m retrieval.gpu.worker verify --run-dir build/embed-pplx-pages
```

The paths above are illustrative. Study jobs take their exact arguments from `gpu_jobs.json`.

Use `preflight` to check CUDA, VRAM, packages and disk, `encode` to build an index and `score` to rank stored vectors. Repeating `run` on an interrupted output directory resumes from verified shards. The worker exits with 0 for success, 10 for failed CUDA checks, 11 for an integrity error and 1 for other worker failures.

## Offline tests

```bash
.venv/bin/python -B -m pytest -q -p no:cacheprovider retrieval/gpu/tests
```

The suite needs no GPU, network, model download or private file. It runs schema, shard, resume, integrity, scoring, OOM backoff and channel checks against a deterministic mock backend. The read-only image check uses fictional WebP pages in a temporary directory behind a symlink that mimics the `data` link.

The same check on two real page images is private and opt-in. Run it only on a host that holds the protected `data/images`.

```bash
CARDIOCITE_PRIVATE_IMAGE_SAMPLE=1 .venv/bin/python -B -m pytest -q -p no:cacheprovider \
  retrieval/gpu/tests -k real_data_images
```

Without the variable the test is skipped before it looks for `data/`. With it, missing images fail the test. The test uses the same mock backend and compares the SHA-256 digest of each image before and after the run.

## Operational limits

- **Hardware.** Inference requires CUDA. The runtime rejects CPU, MPS and missing devices. Only `search_by_vector` and `score --allow-cpu-scoring` can use previously stored vectors on the CPU. The setup script selects the `cu128` wheel index on a CUDA 12 driver unless `TORCH_INDEX_URL` is set.
- **Memory.** The PPLX FP32 checkpoint is about 33.6 GB. BF16 weights take roughly 17 GB before runtime allocations. The model keeps its state-space dtype at FP32. Provisioning 48 GB for FP32 is a planning estimate. For FP16 token storage, multiply the total patch count by 128 dimensions and two bytes, then add offsets and metadata.
- **Modalities.** Encode text and image inputs in separate batches. Both PPLX channels use the same 9B model for queries and documents. The scorer rejects incompatible revisions.
- **Token handling.** PPLX uses the native `MultiVectorEncoder` with `[Q] ` or `[D] ` in first position. PyLate has different conventions. The document mask removes 32 ASCII punctuation tokens. A document left with zero tokens receives the scoring sentinel `-1e9` and is excluded from page ranking.
- **Numerics.** GPU generation, batch size and the attention implementation can affect scores. Keep the hardware and parameter manifest when checking rankings across environments.
- **Scope.** The offline tests establish file and scoring behavior on scripted data. Actual CUDA measurements have private run records from the finite controller.
