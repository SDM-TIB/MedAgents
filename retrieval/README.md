# P2 retrieval

[Protocol P2](../protocols/P2.md) fixes the methods, outcomes and selection rule. Generated indices, retrieved content, model replies and per-question records stay under private `build/search-*` and `runs/search-*` paths. The two public result files are created only after a complete, verified development comparison.

## 1. Prepare

Run from the repository root with the locked project environment. Index preparation requires a validated OCR record for every placement and local image assets. `protocols/P2.sha256` must include the digest of `protocols/P2.md`. A later call to `prepare` also requires the sealed P1 benchmark and catalog digests.

The optional `context` command generates contextual prefixes and corpus translations without looking for questions. Before SQLite publication, add `--available` to process only P1 pages that already pass the available-page validation. Context requires the completed direct neighbors within the document. Corpus translation requires only the current page. Rerun as more pages finish. This mode checks the P1 catalog manifest and records the validated OCR snapshot. It never writes an index. Use an authorized generation limit as `P2_CALL_LIMIT`. The default limit of zero reads cached replies only. A limit below the number of missing requests fails before generation and reports the number needed. A fresh invocation reuses successful content-addressed replies. English queries need no translation. The dedicated translated BM25 arms use an English version of German passages in the corpus.

```bash
uv run --frozen python -m retrieval context --available --max-calls "$P2_CALL_LIMIT" --workers 4
uv run --frozen python -m retrieval context --max-calls "$P2_CALL_LIMIT" --workers 4
P2_INDEX=$(uv run --frozen python -m retrieval prepare)
```

A single `prepare --max-calls "$P2_CALL_LIMIT"` can run both steps after the split is locked. Hosted contextual prefixes and German corpus translation use the registered Qwen4 model through OpenRouter. The optional German query translation route uses Google. Credentials are read only on demand from the environment or private `../.env`. A private alternative for all text preprocessing requires `--local-port 8000 --local-revision "$P2_MODEL_REVISION"` on both commands. The service must expose the same Qwen4-35B-A3B model on IPv4 loopback at `/v1/chat/completions`. Serve its name as `Qwen/Qwen4-35B-A3B`. No keys are sent to the local endpoint. Never forward credentials to a worker.

The index contains original `text.jsonl`, the separate lexical projection `text_en.jsonl`, `image.jsonl`, `queries.jsonl`, the local unit map, job arguments and a digest manifest. Queries contain only `id` and `text`. Corpus items contain `id` and either `text` or `image`. Image paths are relative to the project root. Retain the preparation run with the same basename as the index. The `plan.json` report lists uncached requests by task and a digest of the request set. `coverage.json` in a corpus-only run records counts and digests of the accepted prefixes and translations. The final `index.json` records file digests, model revisions and the number of translated units that differ from their source. Keep all generated strings private. They are retrieval aids and cannot be used as evidence.

## 2. Run the four authorized CUDA jobs

For one lease per model, resume and private live serving, see [finite retrieval workers](../infra/retrieval_gpu/README.md). Use the [worker environment](gpu/README.md) on a CUDA host within a bounded job. Each entry in `$P2_INDEX/gpu_jobs.json` is a complete argument vector. The worker needs the retrieval code, these arguments, the three input JSONL files and the image files named in `image.jsonl`, at matching relative paths. Restrict all transfers to authorized private infrastructure.

For example, the following prints the four commands for a job controller. It does not allocate resources.

```bash
python3 - "$P2_INDEX" <<'PY'
import json
import shlex
import sys
from pathlib import Path

jobs = json.loads((Path(sys.argv[1]) / "gpu_jobs.json").read_text())
for name, arguments in jobs.items():
    print(name, shlex.join(arguments))
PY
```

The jobs write `gpu/{dense,late}-{text,image}/` inside the index. Use a fresh directory per job and preserve any failed attempt before resuming verified shards. Keep the whole job record privately. At minimum return `manifest.json`, `rankings.jsonl`, all of `corpus/`, and `queries/index_meta.json` for each job. Image jobs also require `shards/document/shard_*/shard_meta.json` to validate the image bytes used. A partial set blocks evaluation. Release the worker immediately upon completion and verify release.

## 3. Measure and freeze

```bash
P2_RUN=$(uv run --frozen python -m retrieval evaluate --index "$P2_INDEX")
uv run --frozen python -m retrieval freeze --run "$P2_RUN"
```

The evaluation run contains per-query hits and evidence ranks in `responses.jsonl`, aggregate comparisons in `scores.tsv`, fixed ablations in `paired.tsv`, denominators in `coverage.json`, and the selected roles and promotion decision in `decision.json`. Inspect the paired deltas as development diagnostics. A missing interval marks insufficient independent families. `freeze` replays the rule and creates `retrieval/dev_results.tsv` and `retrieval/FROZEN.yaml` once. The latter is JSON-compatible YAML. Keep the private index available for all subsequent stages.

## 4. Search the frozen corpus

```python
from retrieval import FrozenSearch

with FrozenSearch() as search:
    first = search("first search query", k=10)
    followup = search("related terms", k=3)
```

The command `python -m retrieval search --query "search terms" --k 10` writes one JSON array. `python -m retrieval serve` provides the same operation over standard input and output, one JSON object per line. A request such as `{"query":"terms","k":10,"language":"en"}` returns a ranked array of objects with `page_id`, `image_sha256`, `score` and one-based `rank`. The range for `k` is 1–10. A valid no-match response is `[]`. Treat an error object as a failed search. Allow the process to exit by closing input.

For a credential-free private GPU worker, use `python -m retrieval serve --worker` or `FrozenSearch(worker=True)`. Stage the frozen retrieval code including its configuration, index-relative `index.json` and `items.json`, `text.jsonl` for original lexical channels, `text_en.jsonl` for translated lexical channels, and the complete `corpus/` subdirectories of selected GPU jobs. No question set, private keys, development rankings or SQLite file are required on that worker. Verify the SQLite digest against the freeze on the trusted host. The server holds selected indices across requests, sharing each model's query encoder between its text and image channels. All neural query encoding and scoring require CUDA.

Only if a translated BM25 arm won and the incoming query is German, add the host-provided `translation` string. The helper `retrieval.translation_for(query, language)` returns it or `None`. Use the same language label in both places. The private worker never contacts the translation service.

## Synthetic checks

```bash
uv run --frozen python -m pytest -p no:cacheprovider retrieval/tests
```

The tests use temporary synthetic catalogs, two families, repeated images, a missing holdout file, mocked text generation and constant numerical vectors. They exercise early and final generation equivalence, translated and original channels, table preservation, the worker file formats, selection, tamper rejection and CLI without network traffic, model inference or real benchmark measurements.

## Optional graphic lettering diagnostic

Run `python -m infra.figure_search` locally **after** the primary freeze, retaining the original four CUDA outputs and the sealed figure export. To locate that export explicitly, add `--edition runs/FIGURE_INDEX_RUN`. This reconstructs the full rankings without inference, checks the primary top ten and evidence ranks against the frozen evaluation, and writes a new private `runs/search-figure-diagnostic-*/` directory. The primary configuration stays unchanged. See [the registered comparison](../protocols/P2.md) for the placement rule, denominators and pairing. Search strings never appear in answer prompts.
