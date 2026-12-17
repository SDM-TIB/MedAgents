# Step 2 · Study records

Every experiment of step 2 has its stored study run next to its code, in `records/<run id>/`. The files are copies of the original run folders. Nothing was recomputed. `records/INDEX.tsv` in each folder lists every file with its role, size, SHA-256 and its path in the study archive.

All step 2 experiments use the same questions: the 102 development formulations in `step1/s6_question_set/dev.jsonl` (82 answerable, 20 gap questions). The test set was not used in step 2.

The same results sorted by experiment (2A, 2B, 2C), with input and output files per experiment, are in [`results/`](results/README.md).

## Experiments

| Slide | Experiment | Folder | Run | Input trace | Result trace |
|---|---|---|---|---|---|
| 15 | Embedding with the two neural models (corpus units and questions) | `s1_search_models/records/` | `…retrieval-dense-97b754bab1`, `…retrieval-dense-acc653bbca`, `…retrieval-late-a9d0ec100b`, `…retrieval-late-721f858044` | `manifest.json`: model revision, job plan, input digests | `dense-*.json(l)`, `late-*.json(l)`: one record per embedded shard with vector digests |
| 16 | Corpus preprocessing: contextual prefix per chunk, German → English projection | `s2_text_search/records/` | `search-prepare-20261214T002228Z-136ccbf1` | `plan.json`, `index.json`: all search units by channel | `preprocessing.jsonl` (one line per unit: prefix, translation, fallback), `preprocessing-cache/` (3,934 stored model replies with request digest) |
| 16–19, 20–23, 24–26 | Comparison of the 19 single channels and three fusions | `s4_combined_search/records/` | `search-evaluate-20261214T030037Z-ec0caf13` | `manifest.json`: channels, fusions, metric parameters, input digests | `responses.jsonl` (ranked pages per question and channel), `scores.tsv` (all metrics per channel and stratum), `paired.tsv` (15 paired contrasts), `decision.json` |
| 24–26 | Freeze of the search configuration | `s4_combined_search/records/` | `search-freeze-20261214T030213Z-ea740507` | the comparison run above | `frozen.json` (published as `FROZEN.yaml`) |
| 20–23 | BM25 over figure text (editor blocks) and figure lettering | `s3_figure_search/records/` | `20261213T234025Z-figure-index-d26dedef5c`, `search-figure-diagnostic-20261214T030226Z-76c91b3b` | `placements.jsonl`, `readings.jsonl`, `search.jsonl`: the indexed text per figure placement | `responses.jsonl`, `targets.jsonl`, `scores.tsv`, `paired.tsv`, `coverage.json` |
| 16–23 | UMLS concept search | `s5_umls_concept_search/records/` | `20261214T023410Z-concept-queries-3bc9ca9afa`, `search-concept-diagnostic-20261214T030230Z-0b4e729f` | `requests.json` (the questions as sent), `detect.json` (recognised mentions), `links.jsonl` (candidates and chosen concepts per question) | `responses.jsonl`, `gaps.jsonl`, `scores.tsv`, `coverage.json` |

Independent checks of the same results are stored with them: `search-lexical-verify-…` (second BM25 implementation, 714 rankings), `search-ranking-audit-…` (1,530 neural and fusion rankings), `…supplement-replay-…` (816 rankings of the figure-text and concept channels) and `…concept-replay-…` (question linking replayed without a model).

The two embedding jobs were each interrupted once and resumed from their verified shards. Both parts of each job are kept, because together they form the final index.

## Reading a result

`scores.tsv` has one row per channel and stratum (`all`, `text`, `figure`). The slide tables are these rows, unrounded in the file and rounded to two decimals on the slide. `responses.jsonl` holds the ranking behind every row: one line per question and channel with page identifiers, image digests and scores.

## What is not in this folder

| Item | Why | Where |
|---|---|---|
| Embedding vectors and the search index (9.1 GB) | Size | study archive, `build/search-prepare-20261214T002228Z-136ccbf1` |
| UMLS concept index (21 GB) | Size and UMLS licence | study archive, `build/umls-v1` |
| Page images and figure crops | Protected guideline content | study archive, `data/images`, `build/figures` |
| Rental, connection and transfer logs of the GPU jobs | Operational, no scientific content | study archive, original run folders |

## Protected content

`preprocessing.jsonl`, `preprocessing-cache/` and the figure-text files contain guideline text. They are kept locally and are excluded from Git by `.gitignore`. Git tracks only manifests, score tables, coverage and decision files and the index. Do not publish the local files without rights clearance.
