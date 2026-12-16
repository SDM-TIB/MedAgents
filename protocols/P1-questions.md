# P1-questions · Question candidates from the BRINK graph questions

Version 1.0 · frozen 2026-12-13 before the main run · research use only, no clinical application

This protocol covers step 1 of the plan, question construction: resolve and audit the BRINK graph
questions, verbalize them, filter them source-free, filter them closed-book on three LLMs, and add
genuine multi-hop questions and targeted gap questions. The output is a set of **candidates**. Every
reference still has to be verified on the original page image by the project team; that step and the
family split are outside this protocol.

## 1 Inputs (immutable, hashed in every run manifest)

| Input | Path (relative to the workspace) |
|---|---|
| BRINK graph questions, raw | `step1/s6_question_set/stage1_sources/source1_brink/data/val_cleaned_final_with_complexity.tsv` |
| BRINK questions resolved against the graph (188 candidates) | `build/brink/resolved_candidates.jsonl` |
| GuideLineKG step 5 (Level-4 JSON of 3,264 units, step-3 N-Triples) | `data/guidelinekg/GuideLineKG_step5.zip` |
| Page OCR transcriptions and manifest (2,780 pages) | `data/ocr/` |
| Page images (existence check only) | `data/images/` |
| Physician wording examples (private, style only) | `repo/build/inputs/doctor.docx` |

No split, family assignment or test material is read. `family_id` is left empty for the split stage.

## 2 Stages

Code: `benchmark/construct/`. One command runs all stages into a new `runs/questions-<UTC>-<tag>/`.

1. **Resolution audit** (`kg.py`, deterministic). Each of the 188 candidates is re-resolved from the
   raw TSV row and the Level-4 JSON. Checks: R1 unit and node mapping; R2 agreement with the resolved
   input record; R3 BRINK answer against the records linked to the node itself; R4 every grounding
   triple against the step-3 graph; R5 number of distinct statements and pages the grounding touches;
   R6 page in OCR manifest, image file exists, lexical support of the statement in the page OCR (word
   5-gram recall) and, for grades, the grade cell of the OCR table row; R7 viability heuristics
   (fragment, mid-sentence start, not a recommendation, missing context, same statement elsewhere,
   conflicting grades). Verdict `fail` on any hard check.
2. **Task derivation** (`tasks.py`, deterministic). One task per statement: `cor`, `loe`,
   `entity_target`, `entity_condition`. Direction questions all have the answer FOR and are re-tasked
   to the recommended intervention of the same assertion (`derived = retasked_from_direction`).
   Excluded with reasons: audit failures, non-recommendations, fragments under six tokens, statements
   with conflicting grades, duplicates.
3. **Genuine multi-hop seeds** (`multihop.py`, deterministic, seeded). From the full graph, pairs of
   graded recommendations on different pages of the same document: `mh_compare` (same intervention,
   different class in two settings; the answer needs both statements) and `mh_bridge` (statement A
   singles out an intervention, statement B advises on patients receiving it). At most 30 + 30 seeds,
   at most 3 per document, both statements with OCR 5-gram recall >= 0.8 and existing images.
4. **Targeted gap seeds** (`gaps.py`, deterministic, seeded). `gap_out_of_corpus`: a real
   cardiovascular agent from a fixed list whose name occurs on no OCR page and in no KG entity label
   (at most 20). `gap_unpaired`: a medication and a condition that are each frequent in the corpus but
   never share an OCR page or a KG unit (at most 8). Expected behaviour: abstain.
5. **Verbalization** (`verbalize.py`, one LLM). English expert question and English patient question
   on the same fact with the same answer, styled after the physician examples. References of grade and
   comparison questions are set by code from the KG values, never by the model. Entity references must
   be a phrase of the evidence statement and match a KG candidate. The model may reject an item.
6. **Source-free filter** (`source_filter.py`, deterministic). Hard: society or guideline-body names,
   years, table/figure/section/page references, graph identifiers, source phrases, author/document
   keys, non-English text, the answer in the question, the class or level stated in a grade question,
   strength wording that reveals the class. Soft flags are kept. One repair round by the verbalizer,
   then removal.
7. **Closed-book filter** (`filter_3llm.py`, three LLMs of different families). Each model receives a
   fixed system prompt and the question string only, for both variants. Grade answers are scored by a
   deterministic parser; free-text answers by a fourth model that sees question, reference and answer
   but no evidence. A question is removed if all three models answer the **expert** variant correctly.
   Patient-variant results are recorded and do not decide. Gap questions skip this stage.
8. **Assembly** (`pipeline.py`). `candidates.jsonl`, `rejected.jsonl`, `audit.jsonl`, `summary.json`
   and `candidates.meta.json` in `build/questions/`. Earlier outputs are moved to `_superseded/`.

## 3 Fixed parameters

| Parameter | Value |
|---|---|
| Seed | 20261213 (sampling of seeds; also sent as `seed` with every request) |
| Temperature | 0 |
| Verbalizer | `deepseek/deepseek-v4.1-flash-1017`, reasoning effort low, max 4,000 tokens |
| Closed-book models | `z-ai/glm-5.3-flash`, `nvidia/nemotron-3.5-lightning`, `minimax/minimax-m3.1-flash`, reasoning effort low, max 4,000 tokens |
| Answer judge | `tencent/hy4-flash`, reasoning effort low, max 3,000 tokens |
| Provider routing | OpenRouter, `data_collection: deny`; dated canonical slug, returned model and provider logged per request |
| Concurrency / retries | 8 workers; at most 4 attempts; one retry with a tripled token budget after a length stop |
| Request budgets | verbalize 700, closed book 2,600, judge 2,000 |

All five models are open-weight. None is one of the step-3 agent models or the frontier reference, so
the closed-book filter does not select questions against a model that is evaluated later.

## 4 Recorded per run

Run id, protocol version and hash, git commit and dirty state, SHA-256 of every code file and input,
prompt hashes, parameters, seed, catalogue metadata of each model (dated canonical slug, Hugging Face
id), hardware, stage timings, aborts, every request and full response (`raw.jsonl` per stage), counts.
No cost tracking: cost, price and billing fields are removed recursively from provider responses
before anything is stored. The API key is read from `../.env` and is never logged.

## 5 Status of every statement in the output

- **Measurement**: counts of the audit; presence of a triple in the graph; OCR n-gram recall; string
  absence in OCR and KG labels; closed-book answers of the three models.
- **Heuristic**: the OCR page of a statement; the pairing of two statements; viability flags; the LLM
  judge's verdict on free-text answers.
- **Hypothesis**: that a KG statement and its grade are on the page as extracted; that a gap question
  has no answer anywhere in the corpus; that a multi-hop pair relates as claimed.

The KG is machine-extracted (`requires_human_review` is set on its units). A candidate is not a fact.

## 6 Known limits (see the run report for numbers)

1. BRINK "2-hop" questions follow AMIE rules. In this set almost all of them touch one statement; the
   hop count is a property of the rule, not of the evidence needed.
2. Grade questions have three or four possible answers. Removing only 3-of-3 solved questions leaves
   questions that a model can answer by chance or by the prior that most recommendations are Class I.
3. A source-free question about a class can have different answers in different guidelines. Only exact
   duplicate statements are checked for conflicts; paraphrased conflicts are not detected.
4. The OCR transcriptions used for support checks are model-generated and may share errors with the KG.
5. Gap questions rest on string absence. Brand names, synonyms, abbreviations and OCR errors are not
   covered.
6. `mh_bridge` questions can sometimes be answered from statement B alone.
7. Model revisions are identified by dated provider slugs, not by weight hashes; the serving provider
   can vary between requests. Seeds do not guarantee identical outputs on hosted endpoints.
8. The five physician examples come from another BRINK question set; overlap of topics with candidates
   is possible and is not removed automatically.

## 7 Deviations

Changes after freezing get a new version number, a dated entry here and a new run directory.
