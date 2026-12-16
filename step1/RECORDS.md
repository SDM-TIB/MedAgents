# Step 1 · Study records

Every experiment of step 1 has a `records/` folder next to its code. It holds the stored study runs: what went in (input trace) and what came out (result trace). Nothing was rerun to produce these folders. They are copies of the study run folders, and `records/INDEX.tsv` lists every file with its size, SHA-256 and original study path.

Only the final runs are here. Pilots, aborted starts, integration smoke tests and synthetic checks are left out. Where a result was produced by several runs, all parts are here and the table says so.

## What is protected

`INDEX.tsv` has a column `kept_in`.

| Value | Meaning |
|---|---|
| `git` | Run-level aggregates: manifests, start records, summaries, checks. No guideline text and no question text. 67 files, 6 MB. |
| `local` | Everything else, 29,410 files, 566 MB. These files contain OCR text and model transcriptions of the guideline pages, PDF words, captions, or question text including the locked test set. They must stay local and never enter a public Git repository. |

Restricted records may contain source text and identifying metadata. Only the indexed release files are included.

## Records by experiment

| Slide | Folder | Study run(s) | Input trace | Result trace |
|---|---|---|---|---|
| 2 | `s1_split_dedup/records/` | `sequences-20261213T204059Z-5a48029e6b16`, `catalog-build/` (from `build/corpus`) | 204 source PDFs and 2,780 page occurrences, named by digest in `manifest.json` | `summary.json` (342 segments, 230 documents, 2,415 placements, 2,392 distinct images), `checks.json` (19 reconstruction checks), `page_lineage.tsv` (2,780 rows, one per source occurrence), `id_lookup.json`, `insert_regions.json`, `shared_page_references.json` |
| 3 | `s2_document_families/records/` | same `sequences-…` run | the catalogue of slide 2 | `family_edges.jsonl` (every link that joins two documents into a family, with its layer), `summary.json` (40 families: 19 multi-document, 21 singletons), `checks.json` (zero cross-family leaks on three layers) |
| 4 | `s3_ocr_three_readers/records/` | MinerU `20261213T203030Z-ocr-miner-d71d4ff2a6` · PaddleOCR-VL `20261213T203030Z-ocr-paddle-91920f254e` · Chandra in three parts: `…202727Z-ocr-chandra-bf42044e5a` (132 pages), `…204119Z-ocr-chandra-a56f3840a3` (1,412), `…212152Z-ocr-chandra-618cc7715a` (848) | `images.json` per run: the page images sent, by digest | `raw.jsonl` per run: the raw reader output per page (2,392 each; the three Chandra parts are disjoint and sum to 2,392). `normalized-blocks/<reader>/<image_sha256>.json`: the same readings in the shared block schema that S4 reads (7,176 files) |
| 6 | `s4_vlm_merge/records/` | packets `20261213T222548Z-astra-sources-5c45810e3e` · sessions `20261213T222823Z-astra-native-bf17582c6d` | `packets/<image_sha256>/words.json` (embedded PDF words with positions, 2,392 pages; 2,113 have words), `inventory.json`, `schema.txt`, `coverage.json` | One folder per page image (2,392): `turn-N-request.json` (full prompt with OCR blocks and PDF words, image digests), `turn-N-response.json`, `tool-N.json` where a tool was used, `decision.json` (the edit program), `runtime.json`, `derived.json`. `pages/<image_sha256>.json` is the merged page record. `outcomes.jsonl`: 2,392 of 2,392 accepted, one tool request, no format repair |
| 7–8 | `s5_corpus_structure/records/` database | `20261213T224030Z-astra-publication-5f70836870` (edition v1) · `20261213T224451Z-astra-retain-1f0bece039` (v1.1) · `20261213T224505Z-astra-activate-6850d681c2` | the S4 sessions | `page_ocr.jsonl` (2,415 placements), `placements.jsonl`, `lineage.jsonl`, `summary.json` (base reader chosen: Chandra 1,495, MinerU 789, Paddle 108; 1,255 tables in v1.1), `retained.jsonl` (134 figure-text blocks added in v1.1), `activation.json` |
| 7–8 | `s5_corpus_structure/records/` captions | sessions `20261213T225103Z-figure-review-d53e9d93aa` · edition `20261213T225526Z-caption-publication-623d75a780` · check `20261213T230618Z-caption-integrity-3a18848db1` · install `20261213T232258Z-caption-install-c412296fda` | `inventory.json` (631 figure placements with their source packets) | One folder per placement: requests, responses, `result.json`. Edition: `page_ocr.jsonl`, `lineage.jsonl`, `summary.json` (368 printed, 81 recovered, 182 generated captions). `checks.json`, `cases.json`, `activation.json` |
| 7–8 | `s5_corpus_structure/records/` spot-check inputs | `20261213T223353Z-native-review-sample-b557523957`, `20261213T225546Z-publication-check-sample-97022aae91`, `native-visual-fable-20`, `close-review-b1` … `b4` | the 20 + 96 sampled page views | `review.jsonl`: the second-model reader's verdict per page. Read by step 6; reported in `checks.json` as a record, not as a correctness estimate |
| 7–8 | `s5_corpus_structure/records/` figure transcription | sessions `20261213T233444Z-figure-labels-8d1f1e0419` · edition `20261213T234025Z-figure-index-d26dedef5c` | `inventory.json` (625 distinct crops for 631 placements) | One folder per crop: requests, responses, `result.json`. Edition: `readings.jsonl` (8,220 regions, 646 marked uncertain), `search.jsonl` (385 crops with confirmed text), `placements.jsonl`, `lineage.jsonl` |
| 9–11 | `s6_question_set/records/brink-anchoring/` | deterministic output of `step1_anchor` | the 299 BRINK rows (`stage1_sources/source1_brink/data/`) | `resolved_candidates.jsonl` (188 anchored), `discarded.jsonl` (111), `summary.json` |
| 9–13 | `s6_question_set/records/` text questions | `questions-20261213T204144Z-main`, `candidates-text/` (from `build/questions`) | `01_audit`, `02_tasks`, `03_multihop`, `04_gaps`: the seeds per source with exclusions | `05_verbalize`, `06_source_filter`, `07_closed_book`, `08_judge`: every model request and reply per stage; `09_assemble` and `candidates-text/`: 122 candidates, 137 rejected with the stage that rejected them, `REPORT.md` |
| 14 | `s6_question_set/records/` figure questions | `questions-figures-20261213T210146Z-main`, `candidates-figures/` (from `build/question_figures`) | `01_screen`, `02_select`: figure statements and page selection | stages 5–9 as above: 35 candidates, 114 rejected |
| 9 (stage 5) | `s6_question_set/records/` image check | answers `20261213T205257Z-verify-answer-3950d82629` (97 text items) and `20261213T210851Z-verify-answer-9219153aa3` (35 figure items) · unanswerable `20261213T220814Z-verify-gap-a62e0d7550` (25 items) · `verified-ledger/` (from `build/verified/main`, 136 items) | the candidates above | One folder per item: locator and reader requests, replies and `result.json`; `outcomes.jsonl`, `counts.json`. `verified-ledger/<item>.json` is the accepted outcome per item that the split reads |
| 9 (stage 6) | `s6_question_set/records/20261213T224517Z-split-19329af2ee/` | split and lock | the verified ledger and both candidate files | `assignment.json`, `dev.jsonl`, `test.jsonl`, `evidence.tsv`, `verification.tsv`, `gap-confirmation.json` (final-edition veto for the 20 unanswerable pairs), `summary.json` (108 pairs, 216 questions, 18 families), `LOCK.sha256` |

Notes on single runs:

- The three image-check runs carry `abort: RuntimeError` in their manifest. They ran to the end of their item lists; the error records that 21 items had no valid reader format after both attempts. Those items are excluded, as written in `protocols/DEVIATIONS.md` (P1 verification ledger). No item was retried outside the run.
- The catalogue was built twice with identical results (`sequences-20261213T204059Z-…` and `sequences-20261213T204403Z-…`). The first one is here because the code refers to it.
- `20261213T234025Z-figure-index-d26dedef5c` is also the input of the figure-text search in step 2.

## What is not here and where it is

| Not copied | Why | Where |
|---|---|---|
| Source PDFs, one-page PDFs, page images (WebP), figure crops and tool images (PNG) | protected originals and derived images | study archive `data/`, `build/corpus/pdfs`, `build/figures`, and the `packets/`, `figures/` and per-item folders of the runs named above |
| `corpus.sqlite` of each edition | binary database; the same rows are in `page_ocr.jsonl` | the edition runs named above, active copy `build/corpus/corpus.sqlite` |
| GPU rental, connection and transfer records, worker logs | operational, no scientific content | study archive, same run folders |
| Pilots, aborted starts, the 200-page paired OCR comparison, replay and consistency checks | not a reported experiment | study archive `runs/` |

The study archive is the folder `repo/` next to this repository. Each row of `INDEX.tsv` gives the path of the original file inside it.
