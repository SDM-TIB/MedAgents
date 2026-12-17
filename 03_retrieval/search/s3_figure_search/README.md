# S2 · Slides 20–23 · Experiment 2B · Figure search

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../../docs/reproduce.md).

| Method | Unit | Code |
|---|---|---|
| BM25 raw / DE → EN | `figures[].caption` | `s1_search_models/bm25.py`, `s2_text_search/translate_corpus.py` |
| Text embedding (dense, late) | caption | `s2_text_search/text_embedding_channel.py` |
| Image embedding (dense, late) | figure crop `figures[].file`, no OCR | `image_embedding_channel.py` |
| Image embedding (dense, late) | whole page image, no OCR | `image_embedding_channel.py` |
| BM25 figure text | editor `figure_text` blocks at least 80% inside the crop | `figure_text_search.py` |
| BM25 figure lettering | all confirmed lettering read from the crop (uncertain regions excluded) | `figure_text_search.py` |
| UMLS concept search | concepts of the question, one vote per page image | `../s5_umls_concept_search/` |

Crops and pages enter the models as original image bytes; every image is bound to its digest in the GPU shards. A target counts as graphical if a crop covers at least half of its evidence box (heuristic from P2); the figure stratum is reported separately. Crop versus page and crop versus caption are fixed diagnostic contrasts that do not influence the selection.

## Reproduce the figure-text numbers without inference

```sh
python -m step2.s3_figure_search.figure_text_search   # reads build/figure-ocr-v1/edition and the stored study runs
```

Checked on 15 December 2026: `scores.tsv`, `paired.tsv`, `responses.jsonl`, `targets.jsonl` and `coverage.json` are byte-identical to the study run `search-figure-diagnostic-20261214T030226Z-76c91b3b`.

## Study records

The stored study runs of this experiment are in `records/`. See [`../RECORDS.md`](../RECORDS.md) for what each file holds.
