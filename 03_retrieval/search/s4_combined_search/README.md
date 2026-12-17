# S2 · Slides 24–28 · Experiment 2C · From single measurements to the combined search

1. **Measure** (`metrics.py`, `run_comparison.py`): 19 single channels on the development questions. Each image counts once (best item per WebP hash). Primary outcome Recall@10 on distinct evidence pages; also Recall@1, @3, MRR and complete coverage at 10, for all targets, text/table targets and figure targets.
2. **Shortlist**: the best overall single channel is the comparator. Roles are filled from the best lexical, text-embedding, text/table and graphical channels.
3. **Combine** (`fusion.py`): at most three RRF fusions fixed in advance, equal weights `1/(60 + rank)`, no weight tuning.
4. **Promote** only if mean Recall@10 rises and the paired family bootstrap (10,000 resamples, seed 20261213) has a lower bound at `0.025/3` strictly above zero. Otherwise the best single channel stays.
5. **Freeze** (`run_comparison.freeze`): replays the rule and writes `FROZEN.yaml` and `dev_results.tsv` once. `frozen_search.py` serves the frozen configuration unchanged to Step 3.

`search_jobs.py` is the contract between the GPU jobs, the scoring and the live search. The test set is never read.

The two files here are the study result: selected configuration `late_image` (pplx late, whole page image). See `../README.md` for why they cannot be served directly from this repository.

## Study records

The stored study runs of this experiment are in `records/`. See [`../RECORDS.md`](../RECORDS.md) for what each file holds.
