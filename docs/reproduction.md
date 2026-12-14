# Reproduce CardioCite

This guide follows the five steps of the study and ends with the paper tables. It states for each step what you need, the exact command and what the result does and does not show. The protocols in [protocols/](../protocols/) are binding. This guide only orders them.

Three levels of reproduction are possible. Choose by the material you hold.

| Level | You hold | You can check |
| --- | --- | --- |
| A. Public checkout | This repository | Locks, software tests, and that the published tables match `provenance.json` |
| B. Private run archive | A, plus the `runs/` and `build/` folders of the study | That every table cell follows from the recorded runs, down to page regions |
| C. Full rerun | B, plus the source PDFs, GPU access and model endpoints | Every step again. Hosted models may answer differently even with the same seed |

Run from the project root on Linux with Python 3.12, Git, Make and uv. Install both test environments once with `make setup-tests`. The main environment uses the repository lock. The smaller sandbox has its own pinned Pillow and NumPy versions. Activate the main environment with `source .venv/bin/activate`. Levels A and B need no network after installation. The [full offline checks](../README.md#verify-the-checkout-offline) also exercise Bubblewrap.

## Level A. Verify a public checkout

The same commands work in the directory extracted from the software ZIP. Fictional score and search fixtures supply their own source revision. Real experiment writers continue to require a Git checkout. The private benchmark accounting test is invoked explicitly by `make check-step1`.

```sh
make check-study
.venv/bin/python -m pytest -q -p no:cacheprovider paper/tests retrieval/tests eval/tests
# Only for an edition that includes released tables
.venv/bin/python -m paper check --out paper
```

The first command verifies the P2 to P5 software locks and runs a fictional study. A public checkout contains the four benchmark files listed in `benchmark/LOCK.sha256`. The test suites use synthetic data only. The last command compares the published tables under `paper/tables/` and `evidence_chain.tsv` with the digests in `paper/provenance.json`.

This level shows that the published files are intact and that the software behaves as specified. It does not recompute a result.

## Level B. Rebuild the tables from the recorded runs

Use an authorized private Git checkout with the locked benchmark, the archived run folders under `runs/` and the private files they name under `build/`. The standalone software archive omits this material. Keep the working tree clean. The `builder` entry in `paper/provenance.json` identifies the original table code and its commit. Use a new private folder for the local reconstruction.

```sh
python -m paper check --out paper --spec paper/spec.json
python -m eval replay --run runs/SCORE_OR_COMPARISON_RUN
python -m paper build --out build/paper/reproduction --spec paper/spec.json
python -m paper trace --out build/paper/reproduction --table test_primary --row open_s3 --column "Strict success (%)"
python -m paper trace --out build/paper/reproduction --table test_primary --row open_s3 --column "Strict success (%)" --question QUESTION_ID
```

1. `paper check --spec` verifies every run named in [the spec](../paper/README.md#the-spec), recomputes each summary from its per-question rows, rebuilds all tables and requires identical bytes.
2. Replace `SCORE_OR_COMPARISON_RUN` with a score or comparison folder from `provenance.json`. The [evaluator](../eval/README.md) replays its recorded judge responses offline. Retrieval runs use separate checks.
3. `paper build` includes the private evidence chain. `paper trace` prints the questions behind one cell. Use an identifier from that output for `QUESTION_ID` to follow claims to pages and boxes. Keep these outputs private.

The evaluator's integrity check requires that the evaluator code, the protocols and the locked inputs are unchanged since each run. A mismatch stops with `[run-integrity]`. Compare your checkout with the commit recorded in the run's `manifest.json` in that case. Do not edit a manifest.

This level shows that the paper's numbers follow from the recorded artifacts. It cannot show that a recorded model reply was correct.

### Verify the private evidence chain

This additional check requires the original PDFs and WebP files, the segmented PDFs, the corpus manifest and `build/corpus/page_lineage.tsv`. Use the complete local table folder from the previous step.

```sh
python -m infra.evidence_check --tables build/paper/reproduction --spec paper/spec.json --workers 3
```

The [source check](../infra/source_lineage.py) counts positions from the actual PDF lengths, verifies all image bytes, resolves duplicate occurrences and checks shared inserts. The [evidence check](../infra/evidence_check.py) joins the original answer claims to the assessed atoms. It verifies every recorded region and every chain row, including repetitions, unlinked statements and judgments without regions. It exercises each sourced cell and opens one question detail per eligible table row. Configuration cells have no question denominator.

The new `runs/*-evidence-check-*/` directory records hashes and counts. No model is called. The check preserves a draft watermark and never upgrades the underlying judgments. Check each edition separately. A reused development arm also appears in screening, so their counts overlap.

## Level C. Run the study again

Each step writes a new, immutable `runs/<run_id>/` folder with commit, seed, input digests, parameters, duration and raw results. Steps that call a model or rent a GPU need separate authorization and cost money. Nothing below starts such a step by itself.

### Step 1. Corpus and locked benchmark

Follow the [portable pipeline](portable.md) for the corpus and the [question workflow](../benchmark/construct/README.md) for the benchmark. The result is the catalog under `corpus/`, the private database `build/corpus/corpus.sqlite` and the locked `benchmark/` files. Verify with `make check-step1`.

The split is by document family and is locked in `benchmark/LOCK.sha256` before any search or answer experiment. Do not open or tune on the test questions.

### Step 2. Retrieval on development questions

Follow the [retrieval guide](../retrieval/README.md). In short:

```sh
P2_INDEX=$(uv run --frozen python -m retrieval prepare)
# run the four CUDA jobs listed in $P2_INDEX/gpu_jobs.json on an authorized, finite worker
P2_RUN=$(uv run --frozen python -m retrieval evaluate --index "$P2_INDEX")
uv run --frozen python -m retrieval freeze --run "$P2_RUN"
```

`freeze` writes `retrieval/FROZEN.yaml` and `retrieval/dev_results.tsv` exactly once. All later steps use this one search. The supplementary BM25 channel over figure lettering is a separate descriptive run under [its own protocol](../protocols/figure-ocr.md). It changes neither the frozen search nor the selection.

### Step 3. Model screen and stages 0 to 3

Use the [registered controller and exact sequence](study.md) for all live stages. Follow the [harness guide](../agent/harness/README.md) and the [selection seal](../protocols/P3-selection.md). The seal fixes the order: generate one development run per candidate, seal the response digests, score each run, then select once.

For the registered run use the controller to supply the fixed provider, contingency and limits before the first score. The stages `s0_closed`, `s1_text_rag`, `s2_mm_rag` and `s3_agent` share the harness, the frozen search and the budget. `--images off` gives the control without page images.

### Step 4. Audience skills on identical evidence

Follow [the skills guide](skills.md). Render each sealed S3 answer twice with `agent.stages.render`, once with `--skills off` and once with `--skills auto`, then score both arms and compare them with `python -m eval compare --skills`.

### Step 5. Locked test and paper tables

Freeze the arms and comparisons in the private plan before generation, as the [evaluation guide](../eval/README.md#locked-test) describes. Each registered arm and comparison can be reserved once.

```sh
python -m paper build --spec paper/spec.json --out build/paper/v1
python -m paper check --out build/paper/v1 --spec paper/spec.json
```

The study edition binds the run folders and diagnostic digests in `paper/spec.json`. To assemble a new edition, use the [registered receipts](../paper/README.md#rebuild-from-registered-receipts). `paper build` stops if a registered arm is missing, if a further test run exists that the spec does not disclose, or if runs differ in lock, protocol, judge or commit. The [guard list](../paper/README.md#guards) names every condition. Use `--draft` only for a watermarked working copy.

After a strict rebuild, review `provenance.json`, `diagnostics.json` and the aggregate `.tsv` and `.md` tables for inclusion under `paper/`. Use the separate [software export](study-release.md). The working tree includes material that must stay private. The export excludes the question-level evidence chain and the manuscript's LaTeX files.

## The provenance chain

Paper cell → `run_id` → `question_id` → `claim_id` → `page_id` and pixel box → `image_sha256` → `doc_id`, with `source_sha256` for collected PDFs.

| Link | Recorded in |
| --- | --- |
| Cell to run, file and exact value | `provenance.json`, `tables.<id>.cells[]` |
| Cell to its questions | `cells[].questions` selects rows of the run's `scores.jsonl`, `deltas.jsonl` or `preferences.jsonl` |
| Question to claim, atom and verdict | `evidence_chain.tsv`. Empty in the P5 v2 edition, see below. |
| Atom to page, box, image and document | `evidence_chain.tsv`, checked against `corpus/pages.tsv` at scoring time. Empty in the P5 v2 edition. |
| Work position to original PDF position | Join `page_id` to `corpus/pages.tsv` for `source_sha256` and `source_page_num`. Keep `page_num` within the work and `printed_page` as a separate label. |
| Run to commit, seed, protocol and inputs | `provenance.json`, `runs.<run_id>`, and the run's own `manifest.json` |

The P5 v2 rescore ([protocols/P5-v2.md](../protocols/P5-v2.md)) removed the atom-level evidence verdicts from the scored runs. The published `evidence_chain.tsv` of this edition therefore holds only its header. Table cells trace to their questions through `provenance.json`. The claim, atom and page links exist only in the superseded P5 v1 runs.

Pixel boxes are zero-based and half-open, `[x0,y0,x1,y1]` from the top left of the original page image.

## What a successful reproduction does not show

The original content judge rejected correct synthetic answers and accepted some incorrect ones. Content and strict pass counts cannot establish a quality ranking or a noninferiority claim. Replaying a judgment verifies what was recorded. Independent clinical calibration remains outstanding. With fewer than 20 families, intervals are descriptive. All development results are exploratory.
