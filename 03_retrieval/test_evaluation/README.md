# Experiment 2C · Test set search evaluation

[Open both heatmaps](http://62.238.122.79/r/cardiocite-test-search-2c-06cfc8e5/) · [Workbook](outputs/retrieval.xlsx) · [Method scores](outputs/scores.csv) · [Question scores](outputs/per_question.csv) · [Ranked pages](outputs/top10.csv) · [Paired differences](outputs/paired.csv)

The same twelve rows as the development comparison are evaluated on the [112-question test roster](../../02_benchmark_construction/complexity_judging/inputs/testset.jsonl). Retrieval ran for every question. The 92 answerable questions represent 46 pairs in seven guideline families. The 20 evidence gaps have no relevant page and receive blank metrics. Performance measures retrieval only.

[Download editable LaTeX](outputs/difficulty.tex) · [PNG](outputs/difficulty.png) · [SVG](outputs/difficulty.svg) · [Differences and intervals](outputs/difficulty.csv)

![Search scores by difficulty](outputs/difficulty.png)

Blue encodes Recall@10 and teal encodes MRR. Both heatmaps display scores to three decimal places directly in each cell. The PNG and LaTeX exports use the same layout.

The supplementary difficulty.csv reports Not hard minus Hard from unrounded scores. Its exploratory 95% percentile intervals use 10,000 whole-family bootstrap draws with seed 20261213. The same draws apply to every method and both metrics. Three draws lacked one group, leaving 9,997 usable draws. There is no adjustment for multiple comparisons.

Compile the self-contained figure with `pdflatex difficulty.tex` using TikZ, standalone and Helvetica. The download buttons in the presentation and viewer include the files for offline use.

## Generate the heatmaps from question results

Keep the `02_benchmark_construction/complexity_judging` directory in place for label verification. From this directory, install the plotting dependencies and run the offline command with a fresh destination.

```sh
python3 -m pip install -r requirements.txt
python3 heatmaps.py outputs/per_question.csv build/heatmaps
```

[heatmaps.py](heatmaps.py) reads the 1,344 question–method records in [per_question.csv](outputs/per_question.csv). Each record already carries the difficulty label and its source. For each of the twelve methods, the script excludes evidence gaps and averages the unrounded scores separately over the 65 Hard and 27 Not hard questions. Each wording receives equal weight. Only the displayed cells are rounded to three decimal places.

The destination contains the aggregated `scores.csv`, the supplementary `difficulty.csv` with intervals and both heatmaps together in `difficulty.png`, `difficulty.svg` and `difficulty.tex`. The command runs without a GPU, network access or HTML generation. To start from component rankings instead, first run `python3 evaluate.py build/replay` and pass `build/replay/per_question.csv` to the same command.

## Interpretation

Late interaction over page images was selected on development data. On test it achieved 0.713 MRR and 0.957 Recall@10. No combination exceeded this overall on either metric. Text late interaction had higher MRR on the 27 not-hard questions. The search configuration remains unchanged.

Difficulty is a proxy for review selection. The [judging table](../../02_benchmark_construction/complexity_judging/outputs/all_112.csv) supplies expert selection for 31 BRINK questions and majority votes for 50 other questions. The primary view copies the expert label to each corresponding BRINK patient wording by seed. The source column marks each copy. Among answerable questions this yields 65 Hard and 27 Not hard. The sensitivity view drops the 31 copies and retains 45 Hard and 16 Not hard. The original judging table is unchanged.

This is a post hoc comparison. Question types, audience and family composition vary between groups. One family contributes 58 of 92 wordings. The comparisons in paired.csv use method minus the preselected image search with 10,000 paired family bootstrap draws and percentile 95% intervals. Seven families provide limited precision. Intervals are exploratory and unadjusted for multiplicity.

## Offline replay

Run in this directory with Python 3.12 and the benchmark complexity_judging directory. Only the Python standard library is needed for the scores. Choose a new output directory for each run.

```sh
python3 evaluate.py build/replay
python3 check.py build/replay
python3 -m pip install -r requirements.txt
python3 supplement.py build/replay
python3 figures.py build/replay
make check-release
```

CairoSVG uses the system Cairo library. The workbook contains questions, reference answers, label sources, scores, top ten pages, intervals and a method key. The viewer works offline. The optional slide generator takes the original 53-slide HTML deck and a new filename via `python3 insert_slides.py original.html updated.html`.

## Ranking and measurement

Each compressed input line holds the question ID and the full ordered list of page ID and score pairs for one component. The page map resolves repeated page images by SHA-256. The highest scoring item represents each image. Ties use page ID within the image and image hash across images. Image search has 2,392 distinct images, text search 2,389 and dense crop search 477. BM25 returns matching documents only.

Each combination sums 1 / (60 + rank) over component lists containing that image, using every available rank. Each distinct gold image counts once. Recall@k is the fraction of a question’s gold images found by k. Reciprocal rank uses the first gold image anywhere in the list and is zero for a miss. Scores are means over questions. Gold ranks in per_question.csv follow sorted image hashes, with null for misses. Top ten ranks retain the actual representative page.

## Optional regeneration from source indices

The full offline replay above requires no model, GPU or licensed assets. Fresh inference additionally uses the [pinned Step 2 implementation](https://github.com/SDM-TIB/MedAgents/tree/3d819a17a2ccc08c0c279dc9eb94ed23b42a5e14/step2), its CUDA worker dependencies, and the original P2 corpus, figure and UMLS assets. Set PYTHONPATH to that absolute checkout and P2_DATA to the study tree with step1, data and build. Use a writable build directory in the checkout. The index name is pinned in retrieve.py. No lease management or credentials are required by the scripts.

```sh
python3 prepare.py build/queries
mkdir -p build/ranks
python3 retrieve.py lexical build/queries build/ranks
python3 retrieve.py neural build/queries build/ranks
python3 retrieve.py concepts build/queries build/ranks
RANKINGS=build/ranks python3 evaluate.py build/fresh
python3 check.py build/fresh
```

For neural scoring from the archived test query vectors use inputs in place of build/queries. Dense scoring uses normalized dot products. Late scoring sums the maximum document-token similarity for each query token. CPU float32 reductions can differ slightly from CUDA. UMLS uses the original detector, BioELX embeddings and exhaustive alias matching on the index host. No UMLS vocabulary, guideline text, page images or credentials are redistributed here. See [run metadata](run.json) and [checksums](SHA256SUMS).
