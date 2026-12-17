# Step 2 · Results by experiment

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../../docs/reproduce.md).

One folder per experiment, each with the files that went in and the files that came out. All values are taken from the stored study runs in `step2/*/records/`; `build_results.py` rewrites this view from them and checks every per-question value against the stored score tables.

| Folder | Slides | Questions | Methods |
|---|---:|---:|---:|
| `experiment_2A_text_and_table_search/` | 16–19 | 78 (text or table target, 8 families) | 14 |
| `experiment_2B_figure_search/` | 20–23 | 16 (figure target, 5 families) | 11 |
| `experiment_2C_combined_search/` | 24–28 | 82 (all answerable, 8 families) | 12 |

## Files in every experiment folder

| File | Content |
|---|---|
| `input/questions.tsv` | The evaluated development questions: id, family, audience, origin, number of gold pages, and the query as sent to the search |
| `input/gold.tsv` | The gold regions per question from `evidence.tsv`: `page_id`, `kind`, `box`, `image_sha256` |
| `input/methods.tsv` | The compared methods: id in the run, search method, search unit, source run |
| `output/rankings.jsonl` | Per question and method: the ten top-ranked pages with score, gold pages marked |
| `output/per_question.tsv` | Per question and method: rank of each gold page, Recall@1/3/10, reciprocal rank |
| `output/scores.tsv` | Per method: mean over the questions, the rows of the results slide (unrounded) |
| `output/paired.tsv` | Paired contrasts in Recall@10 with 95% interval (family bootstrap, 10,000 resamples) |

Source runs: `search-evaluate-20261214T030037Z-ec0caf13` (single channels and RRF fusions), `search-figure-diagnostic-20261214T030226Z-76c91b3b` (figure text and lettering), `search-concept-diagnostic-20261214T030230Z-0b4e729f` (UMLS concepts). The full run folders are described in [`../RECORDS.md`](../RECORDS.md).

```sh
python step2/results/build_results.py
```
