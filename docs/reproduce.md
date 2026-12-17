# Reproduce the public analyses

Clone the repository with Git. Use a fresh output directory for each run. Allow several GiB for the checkout, the frozen study layout and temporary results. Run from the repository root with Python 3.12. Keep assertions enabled.

```sh
python3 reproduce.py --out build/review
uv sync --frozen
uv run --frozen python reproduce.py --full --out build/full
uv run --frozen make check-release
```

The first command uses the standard library. The full workflow adds the archived BRINK tree, label checks, paired test statistics and figure generation. Install the system Cairo library for PNG rendering. The release checks also need Git, GNU Make, sha256sum and a POSIX shell. They compare tracked files to their inventories, check the desktop launcher, regenerate outputs and run the historical tests. Optional harness environments and restricted records account for skipped tests. See the skip report for details.

## Follow one result

1. Inspect [test IDs and sources](../02_benchmark_construction/question_set/test.jsonl) and the [excluded pair](../05_evaluation/correctness/s1_inputs/audit.json).
2. Join by question ID to [ranked pages](../03_retrieval/test_evaluation/outputs/top10.csv) and [per-question scores](../03_retrieval/test_evaluation/outputs/per_question.csv). Compare these with the generated files in `build/review/retrieval`.
3. Inspect the paired counts in `pairs/counts.json`, citation results in `weighting/`, family uncertainty in `intervals/`, and model totals in `correctness.log` under the same output directory. The [figure guide](../05_evaluation/figures/) identifies the inputs for each graphic.
4. Read `replay.json` for the environment, audit fingerprints, seed and executed analyses. Record your checkout separately with `git rev-parse HEAD`.

## Historical commands

[reproduce.py](../reproduce.py) copies the [study inventory](study-files.txt) into an isolated study directory and verifies the original protocol file hashes. Run historical commands referring to step1 through step5 from `build/full/study`. The two independent supplements under benchmark construction and retrieval each have their own Makefile. Run those from their published directories.

The replay uses archived rankings and technical judgments. It does not regenerate answers, repeat human review or execute upstream binaries. Fresh OCR, full indexing and inference require separately authorized sources, weights, credentials and compute. Follow the [study sequence](study.md) and [deviations](../protocols/DEVIATIONS.md). Keep new trials separate and document their input fingerprints, revisions, seed, hardware, runtime, costs and failures. Reusing an exposed split for model selection makes the comparison exploratory.
