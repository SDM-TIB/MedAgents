# S2 · Slides 16–23 · UMLS concept search

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../../docs/reproduce.md).

Finds pages through medical concepts instead of words: `Hypertonie` and `hypertension` share the UMLS concept `C0020538`. The method appears on the text slides (16–18) and the figure slides (19–21), because the concept index covers page text, tables, editor figure text, captions and figure lettering. Protocols: [index](index/protocol.md) (frozen before the model run, German) and [search](../../../protocols/umls-dev.md).

| Step | Code | Model | Device |
|---|---|---|---|
| 1. Concept index over the corpus | `index/` | MedExtractor Liquid, BioELX Retriever | one GPU stage, rest CPU |
| 2. Link each question to concepts | `link_questions.py` → `link_worker.py`, `link_resolve.py` | same two models | GPU for new forms, CPU for known ones |
| 3. Rank pages and measure | `concept_search.py` | none | CPU |

## Pinned inputs

| Input | Pin |
| --- | --- |
| UMLS Metathesaurus 2026AA, `MRCONSO.RRF`, ENG and GER (licensed, never in Git) | SHA-256 `1bb9833e…f45de8b3` |
| Corpus edition with captions, `build/corpus/corpus.sqlite` | SHA-256 `4e38be64…c41c9f37` |
| Confirmed figure lettering, `build/figure-ocr-v1/edition/manifest.json` | SHA-256 `f52af6e7…aad11f14e3` |
| [lion-ai/medextractor-liquid](https://huggingface.co/lion-ai/medextractor-liquid), recognition | revision `07bb5800a96a9626a826d717a326adf65457a21c` |
| [bioelx-nlp/bioelx_retriever](https://huggingface.co/bioelx-nlp/bioelx_retriever), name vectors | revision `36f43008ef1941adcc4beac844303ef0fafb0df4` |

Full digests in `index/common.py`, model files in `index/inputs.py`, CPU packages in `index/requirements.txt`, GPU packages in `index/setup.sh`. Seed 20261214.

## 1 · Concept index (`index/`)

1. **Vocabulary** (`lexicon.py`, `pack.py`): every ENG and GER name, one row per lowercase name with all its CUIs and the active subset; each name packed into 25 tokens.
2. **Corpus units** (`sources.py`, `texts.py`): every nonempty OCR block, table, editor figure text, final caption and confirmed lettering region, each with its exact character position. Units above 1,300 tokens are split with 112 tokens overlap.
3. **Recognition** (`recognize.py`): MedExtractor Liquid, ten English list fields, threshold 0.30.
4. **Candidates** (`embeddings.py`): BioELX CLS vector of each mention, exhaustive inner product over all names, 32 candidates, no reranker.
5. **Decision** (`linking.py`): a fixed heuristic, not a probability. An exact name with one active CUI needs score ≥ 0.99 and no other concept within 0.001; otherwise a unique active top name with score ≥ 0.85 and margin ≥ 0.03. Ambiguous, cut or very short mentions get no CUI. All candidates stay stored.
6. **Index** (`assemble.py`, `schema.sql`, `verify.py`): every mention mapped back to page, block, cell or crop; `posting` holds each pair of page image and CUI once.

```sh
export UMLS_WORK="$PWD/build/umls-work"        # private, outside Git; place MRCONSO.RRF and model files under inputs/
python -m step2.s5_umls_concept_search.index.inputs
python -m step2.s5_umls_concept_search.index.lexicon
python -m step2.s5_umls_concept_search.index.pack
python -m step2.s5_umls_concept_search.index.sources
python -m step2.s5_umls_concept_search.index.gpu_run --run   # the only GPU step, local CUDA
python -m step2.s5_umls_concept_search.index.assemble
python -m step2.s5_umls_concept_search.index.verify
```

## 2 · Question linking

Only the question ID and text enter the models. Known forms take the stored decision of the index; new forms are embedded and decided by the same rule. `link_replay.py` re-derives every decision from the stored numerical outputs without a model.

## 3 · Ranking

Each distinct question CUI gives one vote to every page image carrying it, weighted `log((N + 1)/(df + 0.5))` (N = distinct page images, df = images with that CUI). Ties by image digest. The ranking is measured alone and fused with the frozen search (RRF, k = 60); paired family bootstrap with 10,000 draws, seed 20261213.

## Reproduce the study numbers without inference

```sh
python -m step2.s5_umls_concept_search.concept_search --queries runs/20261214T023410Z-concept-queries-3bc9ca9afa
python -m step2.s5_umls_concept_search.link_replay --queries runs/20261214T023410Z-concept-queries-3bc9ca9afa \
  --index build/search-prepare-20261214T002228Z-136ccbf1 --link-python <python with tokenizers 0.23.3>
```

Checked on 15 December 2026 against the stored study artifacts: `scores.tsv`, `responses.jsonl`, `gaps.jsonl` and `coverage.json` are byte-identical to the study run; the linking replay matches all 102 questions, 582 mentions and 18,624 candidates.

## Tests

`tests/` runs with the project environment. `index/tests/` needs `tokenizers`, `torch`, `transformers` and `pymupdf` (`index/requirements.txt`); it uses invented names, pages and stand-in models and measures no linking quality.

## Study records

The stored study runs of this experiment are in `records/`. See [`../RECORDS.md`](../RECORDS.md) for what each file holds.
