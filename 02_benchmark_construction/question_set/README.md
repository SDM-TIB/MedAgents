# 6 · Building the question set

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../docs/reproduce.md).

Slides 9–14. The questions come from four sources. Each one is worded for experts and patients, filtered, checked on the original page image and split by document family. The folders follow the six stages on slide 9. Stage 1 has one subfolder per source.

The exact rules, counts and examples are in [DEFINITIONS.md](DEFINITIONS.md). Browse [Mahsa’s original BRINK data](stage1_sources/source1_brink/upstream/data/AgentKG) or see the [BRINK source guide](stage1_sources/source1_brink/README.md) for the original generation code and study input.

```
s6_question_set/
├── stage1_sources/                    1 · Where the questions come from
│   ├── source1_brink/                     BRINK rows (slides 10–11)
│   │   ├── data/val_cleaned_final_with_complexity.tsv   299 BRINK source rows
│   │   ├── step1_anchor.py                anchor each row to a guideline statement   299 → 188
│   │   ├── step2_audit.py                 audit against graph and page OCR
│   │   └── step3_tasks.py                 one usable task per statement               188 → 156
│   ├── source2_two_statement/
│   │   └── build_pairs.py                 two statements, one document (slide 12)     43 seeds
│   ├── source3_unanswerable/
│   │   └── build_probes.py                no answer in the corpus (slide 13)          28 seeds
│   └── source4_figures/
│       └── build_figure_questions.py      answer inside a figure (slide 14)           149 items
├── stage2_wording/wording.py          2 · expert and patient question, one LLM
├── stage3_source_filter/source_filter.py   3 · no guideline names, years or table numbers
├── stage4_closed_book/closed_book_filter.py   4 · dropped if all three LLMs answer without sources
├── stage5_image_check/                5 · check on the original page image
│   ├── read.py                            two vision models locate and read the evidence
│   ├── unanswerable_check.py              unanswerable: alias scan and two negative readers
│   └── final_edition_veto.py              unanswerable: veto on a hit in the final corpus
├── stage6_split/split.py              6 · whole families to dev or test, hash lock
├── run_text_questions.py              runs sources 1–3 and stages 2–4 in one run
├── shared/                            graph and OCR access, helpers, run report
├── tests/
└── dev.jsonl · test.jsonl · evidence.tsv · verification.tsv · LOCK.sha256   locked result
```

## How to run

Run every command from the repository root. Inputs belong in `data/` (git-ignored). The API key comes from `OPENROUTER_API_KEY` or a git-ignored `.env`.

| Order | Command | Result |
|---|---|---|
| 1 | `python -m step1.s6_question_set.stage1_sources.source1_brink.step1_anchor --out build/brink` | 188 anchored BRINK rows |
| 2 | `python -m step1.s6_question_set.run_text_questions --tag main` | audit and tasks, two-statement and unanswerable seeds, stages 2–4 → 122 candidates |
| 3 | `python -m step1.s6_question_set.stage1_sources.source4_figures.build_figure_questions --tag main` | figure questions through stages 2–4 → 35 candidates |
| 4 | `python -m step1.s6_question_set.stage5_image_check.read answer`, then `… read gap` | 108 of 157 confirmed |
| 5 | `python -m step1.s6_question_set.stage6_split.split` | dev 51 pairs, test 57 pairs |

To replay step 1 exactly, add `--study`. The command then fails if any input or output hash differs from the study run.

The run settings are the seed 20261213 and the multihop and gaps sample sizes in `run_text_questions.py`. The models are listed in `step1/models.json` under `question_set`.

## Result

Each pair has an expert and a patient wording, 216 questions in total.

| Split | BRINK | Two-statement | Figure | Unanswerable | Pairs |
|---|---:|---:|---:|---:|---:|
| Dev | 26 | 7 | 8 | 10 | 51 |
| Test | 31 | 8 | 8 | 10 | 57 |

In the code, unanswerable questions have the task types `gap_out_of_corpus` and `gap_unpaired`, and two-statement questions have `mh_compare` and `mh_bridge`.

## Study records

`records/` holds the stored runs of every stage: seeds, model requests and replies, rejections, image checks and the split. See [../RECORDS.md](../../01_corpus_construction/RECORDS.md).

The [BRINK validation TSV](stage1_sources/source1_brink/data/val_cleaned_final_with_complexity.tsv) is included for rebuilding the questions. Its SHA-256 is `5c2247ceeafef00134d749bf9d8f7a57186316cb4769b0245292bd4a8a14d192`.
