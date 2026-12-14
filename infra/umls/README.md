# UMLS concept index

A private search supplement. It links terms in the final OCR edition and in free input texts to concept identifiers of the UMLS Metathesaurus, so that two forms of one term, such as `Hypertonie` and `hypertension`, share one key. It is separate from the frozen study: it reads no question, reference, split or system answer, and it changes no frozen search. Whether the index helps evidence search is an open hypothesis. No clinical validation.

The binding description is [protocol.md](protocol.md), frozen before the full model run. This folder holds the code of that run. Inputs, weights, vectors and the index stay private and never enter Git.

## Pinned inputs

| Input | Pin |
| --- | --- |
| UMLS Metathesaurus 2026AA, `MRCONSO.RRF`, languages ENG and GER | SHA-256 `1bb9833e…f45de8b3` |
| Active OCR edition with captions, `build/corpus/corpus.sqlite` | SHA-256 `4e38be64…c41c9f37` |
| Confirmed figure lettering, `build/figure-ocr-v1/edition/manifest.json` | SHA-256 `f52af6e7…aad11f14e3` |
| [lion-ai/medextractor-liquid](https://huggingface.co/lion-ai/medextractor-liquid) for recognition | revision `07bb5800a96a9626a826d717a326adf65457a21c` |
| [bioelx-nlp/bioelx_retriever](https://huggingface.co/bioelx-nlp/bioelx_retriever) for name vectors | revision `36f43008ef1941adcc4beac844303ef0fafb0df4` |

The full digests are in [common.py](common.py), the digest of every model file in [inputs.py](inputs.py). Local packages are pinned in [requirements.txt](requirements.txt), the packages of the GPU worker in [setup.sh](setup.sh). Seed 20261214.

## Method and parameters

1. **Vocabulary**, [lexicon.py](lexicon.py). Every ENG and GER atom including suppressed ones, one row per lowercase name in byte order. Each row keeps all its CUIs and the subset with at least one atom with `SUPPRESS=N`. [pack.py](pack.py) packs each name into 25 token ids, cut on the right.
2. **Corpus units**, [sources.py](sources.py). Every nonempty OCR block, table and editor block, the final caption of each figure and every confirmed lettering region is one unit with its own position. [texts.py](texts.py) renders tables and Markdown for the model and keeps the source interval of every character. Units above 1,300 tokens are split with 112 tokens overlap. Equal window texts are processed once.
3. **Recognition**, [recognize.py](recognize.py). MedExtractor Liquid with ten English list fields and start threshold 0.30. Truncation inside the model aborts the run.
4. **Candidates**, [embeddings.py](embeddings.py). The mention after `strip().lower()`, at most 25 tokens, normalised CLS vector stored in FP16. Inference in BF16 on one GPU, FP32 on CPU. Exhaustive inner product over all names, 32 names per mention. No reranker.
5. **Decision**, [linking.py](linking.py). A fixed heuristic, not a probability. No identifier for fewer than three letters, a cell boundary, a cut mention, or an ambiguous or inactive exact name. An exact name with one active CUI needs its own row among the candidates with score at least 0.99 and no other concept within 0.001. Otherwise only a unique active top name with score at least 0.85, margin at least 0.03 and an uncut name. All candidates stay stored.
6. **Index**, [assemble.py](assemble.py) and [schema.sql](schema.sql). Mentions return to model text, raw block, page Markdown and table cell. `posting` holds each pair of page image and CUI once.

Offsets are zero-based Unicode code points, right-open.

## Repeat the run

Use the repository environment with [requirements.txt](requirements.txt) installed on top, and run from the repository root. `UMLS_WORK` names a new private folder outside Git.

```bash
umask 077
export UMLS_WORK="$PWD/build/umls-work"
mkdir -p "$UMLS_WORK/inputs"
```

Place the inputs there by hand: the licensed `MRCONSO.RRF`, and the files of the two model revisions listed in [inputs.py](inputs.py) under `inputs/liquid` and `inputs/bioelx`. The active corpus edition and the confirmed figure export must be installed under `build/` as in the study. Then:

```bash
python -m infra.umls.inputs              # digests of all inputs, creates the run folders
python -m infra.umls.lexicon             # artifacts/aliases.sqlite
python -m infra.umls.pack                # scratch/kb.npy
python -m infra.umls.sources             # pages, figures, units, model windows
python -m infra.umls.controller --prepare-only
python -m infra.umls.controller --run    # one rented GPU, see below
python -m infra.umls.assemble            # artifacts/index.sqlite and index.json
python -m infra.umls.verify              # artifacts/verification.json
python -m infra.umls.selfcheck --index "$UMLS_WORK"
```

Each stage writes a manifest with commit, input and output digests, parameters, seed, runtime and abort state under `logs/`, and refuses to replace an existing output. A different input edition fails at the pinned digests and counts.

`controller --run` rents one Vast.ai instance through [infra/vast.py](../vast.py) for a bounded time and releases it on every exit path. It costs money and needs a prior approval. It sends only the listed model files, [worker.py](worker.py), [embeddings.py](embeddings.py), [recognize.py](recognize.py), [setup.sh](setup.sh), the packed name tokens and the anonymous window texts. The worker first runs twelve constructed examples and stops on a failure. The finished run built the index while the vector matrix was still in transfer, with [positions.py](positions.py) and [overlap.py](overlap.py). Both orders store the same rows.

## Link input texts

```bash
printf '%s\n' '{"id":"one","text":"Hypertonie"}' '{"id":"two","text":"Hypertension"}' |
  python -m infra.umls.questions --index "$UMLS_WORK"
```

One line per input with only `id` and `text`. `--index` takes the run folder or a handed-over index folder with `index.sqlite` at the top and all other files under `Daten`. The result holds `cuis`, the text positions under `mentions`, the decision per mention and the index digest. `--candidates` adds the 32 candidates. A known spelling takes the stored decision. A new spelling is compared with all name vectors. The output is no page ranking. Fix inputs, device and search rule before any evaluation.

## Checks

```bash
python -m unittest infra.umls.test_index infra.umls.test_vectors infra.umls.test_pipeline
```

The tests use invented names, pages and stand-in models from [synthetic.py](synthetic.py) and skip when the pinned packages are missing. They cover the vocabulary, source positions, table cells, window overlap, candidate search, the decision rules, the index, the detection of changed offsets, sources, postings and scores, and the question path in both folder layouts. They show that the software is consistent. They measure neither recognition quality nor linking quality.

[verify.py](verify.py) compares every unit and mention of a built index again with the installed OCR edition and the confirmed figure regions, recomputes every stored inner product and runs an exhaustive search for fixed and random probes. [selfcheck.py](selfcheck.py) runs seven constructed inputs through the question path.

## Limits

- German recognition is experimental. The model output is kept unchanged, including fragments.
- Stored FP16 vectors can give inner products slightly above 1. Ties at the last rank can differ between libraries. The order alone never resolves an ambiguity.
- The uploaded worker files of the finished run differ from the files here in formatting and import layout only. Stages are split into functions for the synthetic tests, and paths are relative to the repository.
- A lost connection during the run was handled once by hand on the same lease. That recovery and the packing of the handed-over folder are not part of this code.
- Generated captions and figure lettering serve search only. The source page remains the evidence.
