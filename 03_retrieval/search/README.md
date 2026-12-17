# Step 2 · Search

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../docs/reproduce.md).

Step 2 compares search methods in isolation on the development questions and freezes exactly one search configuration for Step 3. No answer model takes part. Protocols: [P2](../../protocols/P2.md) (frozen text, version 1.3), [figure-ocr](../../protocols/figure-ocr.md) and [umls-dev](../../protocols/umls-dev.md) for the figure-text and concept channels. The folders follow the slide order.

| Folder | Slide | Content |
|---|---:|---|
| `s1_search_models/` | 15 | The fixed search models: Okapi BM25 and the two embedding models with pinned revisions, plus the CUDA embedding worker |
| `s2_text_search/` | 16–19 | Text and table search: contextual prefixes, DE → EN corpus translation, text embedding channel |
| `s3_figure_search/` | 20–23 | Figure search: image embedding channel for crops and pages, BM25 over editor figure text and over figure lettering |
| `s4_combined_search/` | 24–28 | Measurement, fixed RRF combinations, selection rule and the frozen configuration |
| `s5_umls_concept_search/` | 16–23 | UMLS concept index, question linking and concept ranking |
| `results/` | 16–28 | Results by experiment (2A, 2B, 2C): input and output files of each experiment, built from the stored runs |
| `shared/` | – | Corpus units, question loading, input locks, run records and the bridge to the study's frozen search (`study_map.py`) |
| `tests/` | – | Synthetic end-to-end checks (no network, no model, no real questions) |

## Flow

Run from the repository root. Every command writes a new private run folder `runs/search-*`; indices stay under `build/search-*`. Nothing is overwritten.

```sh
uv run --frozen python -m step2 context --max-calls "$P2_CALL_LIMIT"   # slide 16: prefixes and corpus translation, no questions read
P2_INDEX=$(uv run --frozen python -m step2 prepare)                    # all units, the locked dev questions, gpu_jobs.json
# four CUDA jobs (dense/late × text/image), each a complete argument vector in $P2_INDEX/gpu_jobs.json   (slides 15–23)
P2_RUN=$(uv run --frozen python -m step2 evaluate --index "$P2_INDEX") # slides 24–26: 19 single channels, ≤ 3 RRF fusions, paired bootstrap
uv run --frozen python -m step2 freeze --run "$P2_RUN"                 # replays the rule, writes FROZEN.yaml and dev_results.tsv once
```

`--max-calls 0` (default) only replays cached preprocessing replies. The hosted route for Qwen4-35B-A3B needs `OPENROUTER_API_KEY`; the optional German query translation needs a Google key. Both are read from the environment or `.env`, never logged. `--local-port PORT --local-revision REV` uses the same Qwen checkpoint on a loopback server instead.

## Inputs

- Corpus: `build/corpus/corpus.sqlite`, edition `CC-astra-native-v1.1` from Step 1 (S5).
- Questions: `step1/s6_question_set/dev.jsonl`, checked against the sealed `LOCK.sha256`. The test file is never opened. The lock still names its files by their study paths (`benchmark/…`, `corpus/…`); `shared/records.py` maps them (`LOCK_KEY`).
- Code lock: `protocols/P2-repo.sha256` (P2 text and every Step 2 source file). Regenerate it after any code change and record the change in `protocols/DEVIATIONS.md`.

## Study record

`s4_combined_search/FROZEN.yaml` and `dev_results.tsv` are the published results of the study run (selected configuration: `late_image`). They name the archive's files (`retrieval/…`, `benchmark/…`). `protocols/P2-study-map.tsv` maps every current file and digest to the study's file and digest; with it the stored study artifacts (index, GPU rankings, evaluation run) are replayed here without inference. Regenerate the map after any code change (`python -m step2.shared.study_map`), then `protocols/P2-repo.sha256`. `protocols/P2.sha256` stays the record of the study run.

## Checks

```sh
uv run --frozen python -m pytest -q -p no:cacheprovider step2
```

The scientific code is unchanged from the study: apart from strings and import lines, the syntax trees of all ported modules are identical to the archive, except for paths, the removed pre-publication mode and the CLI flag for request parallelism.

## Study records

Input and result traces of every step 2 experiment are stored next to the code. See [`RECORDS.md`](RECORDS.md).
