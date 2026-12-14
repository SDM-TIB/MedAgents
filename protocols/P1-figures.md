# P1-figures · Question candidates anchored in figures

Version 1.0 · frozen 2026-12-13 before the first generation run · research use only, no clinical application

Supplement to `P1-questions.md` within the same study. The BRINK graph questions yield about one
figure-marked statement, which is too few to measure the search on graphics (step 2). This protocol
selects further question candidates from statements that GuideLineKG marks verbatim as part of a
figure, before any family split. The output is a set of **candidates**. Every reference still has to
be verified on the original page image by a separate locator and image reader
(`benchmark/verification`); no image is opened or interpreted here.

No split, family assignment, test material, retrieval result or answer result is read. No earlier
project, data split or experiment is used. `family_id` stays empty for the split stage.

## 1 Inputs (immutable, hashed in every run manifest)

| Input | Path (relative to the workspace) |
|---|---|
| GuideLineKG step 5 (Level-4 JSON, step-3 N-Triples) | `scratchpad/guidelinekg/GuideLineKG_step5.zip` |
| Page OCR transcriptions and manifest | `data/ocr/` |
| Page images (existence check only) | `data/images/` |
| Main task items and published main candidates (statement ids only) | `repo/runs/<main run>/02_tasks/items.jsonl`, `repo/build/questions/candidates.jsonl` |
| Physician wording examples (private, style only) | `repo/build/inputs/doctor.docx` |

## 2 Statement screen (deterministic, `benchmark/construct/figure_seeds.py`)

Unit: one normative assertion of a text unit in the Level-4 JSON. An assertion is eligible only if
all of the following hold.

1. **Figure head.** A segment of `header_path` starts with `Figure`, `Fig.`, `Abbildung`, `Abb.`,
   `Central Illustration`, `Graphical Abstract` or `Visual Abstract` (case-insensitive, not followed
   by a further letter).
2. **No table prefix.** `header_path[0]` does not start with `Table`, `Tab.`, `Tabelle`, an ordinal or
   `Supplementary` followed by one of these, or `tbody`/`thead`.
3. **No footnote, reference-only or continuation head.** No segment contains `footnote(s)` /
   `Fußnote(n)`, consists only of a footnote mark (`*`, `†`, `‡`, `§`, `¶`, `#`, a superscript letter,
   or a single lower-case letter a–i, optionally bracketed), contains `continu…`, `Fortsetz…`,
   `cont.` or `Forts.`, starts with `see`, `siehe`, `vgl.` or `cf.`, or is a list of figures.
4. **Recommendation.** `recommendation_status = PRESENT` in the JSON, and the step-3 graph contains
   the assertion's `recommendationStatus "PRESENT"`, the text unit's `hasNormativeAssertion` link to
   it, and a `verbatimText` equal to the JSON text after normalisation.
5. **One page.** The unit has exactly one page id; its WebP image exists and its OCR transcription is
   present and non-empty.
6. **Length.** `len(verbatim_text.split()) >= 6`.
7. **OCR support.** Word 5-gram recall of the statement in the page OCR `>= 0.5`
   (`common.shingle_recall`).
8. **Not also running text.** The normalised text does not occur in the same document in a text unit
   without a figure head.
9. **Not in the main set.** The statement id (document + normalised text) is not among the statements
   of the 156 main task items, nor among the statements of the published main candidates.
10. **A task direction exists in the graph** (see 3).

Eligible assertions are de-duplicated by document and normalised text; the first by the ranking of
section 4 is kept.

## 3 Task directions (no guessed edges)

As in the main pipeline: `cor`, `loe`, `entity_target`, `entity_condition`.

- `entity_target` / `entity_condition`: the assertion lists entity ids in the role, all of them are
  entities of the same text unit, and the set of `hasTargetEntity` / `hasConditionEntity` triples of
  the assertion in the step-3 graph equals that id list. The reference candidates are the surface
  forms.
- `cor` / `loe`: the assertion links grade records of the dimension that all carry one plain value
  (no combined or free-text grades), the assertion's `hasClassOfRecommendation` /
  `hasLevelOfEvidence` triples carry exactly this value, and no text unit with the same normalised
  text carries a different value of that dimension anywhere in the graph.

A statement gets one task type: among its derivable directions the one with the smallest
SHA-256 of `"<seed>|task|<statement id>|<type>"`.

## 4 One task per image page

Ranking of the eligible statements of a page:

1. **Clearly derivable first** (tier 0): the text unit has exactly one present assertion, a target
   entity (action) and a population or condition entity verified as in section 3, and the text occurs
   on one figure page of the document only. All others are tier 1.
2. Higher OCR support.
3. Smaller SHA-256 of `"<seed>|rank|<unit>/<assertion>"`.

The first three statements of every page become work items with ids `FIG-NNNN` (page order, then
rank) and pass through all later stages. The candidate of a page is its **first-ranked item that
survives every stage**. Lower-ranked survivors are rejected (`page_already_represented`), so no page
is counted twice. A page without a surviving item yields no candidate. The fallback to ranks 2 and 3
is fixed here and does not depend on any result other than the stage verdicts defined below.

## 5 Language stages (unchanged from P1-questions v1.0)

Verbalizer prompt and post-processing (`verbalize.py`), physician style examples, source filter
(`source_filter.py`) with one repair round, closed-book prompt, three closed-book models, grade
parser, judge prompt and judge model (`filter_3llm.py`), client, seed, temperature, budgets and
routing are imported from the P1-questions code and are not modified. Question and reference come
from the graph record only; the reference of a grade question is set by code, an entity reference
must be a phrase of the statement and match a graph candidate.

| Parameter | Value |
|---|---|
| Seed | 20261213 |
| Temperature | 0 |
| Verbalizer | `deepseek/deepseek-v4.1-flash-1017`, reasoning effort low, max 4,000 tokens |
| Closed-book models | `z-ai/glm-5.3-flash`, `nvidia/nemotron-3.5-lightning`, `minimax/minimax-m3.1-flash`, reasoning effort low, max 4,000 tokens |
| Answer judge | `tencent/hy4-flash`, reasoning effort low, max 3,000 tokens |
| Provider routing | OpenRouter, `data_collection: deny` |
| Concurrency / retries | 8 workers; at most 4 attempts; one retry with a tripled token budget after a length stop |
| Request budgets | verbalize 700, closed book 2,600, judge 2,000 |
| Statements per page | 3 |

One supplementary hard rule of the source filter applies to both variants: the question must not
point at a graphic (`figure`, `fig.`, `illustration`, `flowchart`, `diagram`, `graphical abstract`,
`infographic`, `depicted`, `pictured`, `as shown`, `shown in`, `panel X`). Title, year and table or
figure numbers are already hard violations of the imported filter.

**Retention.** An item is kept only if it was verbalized, passed the source filter, has graded
answers of all three closed-book models for **both** the expert and the patient variant, and is not
answered correctly by all three models in the expert variant.

## 6 Outputs

`build/question_figures/`: `candidates.jsonl` (same record schema as `build/questions/candidates.jsonl`,
`origin = kg_figure`, `protocol = P1-figures v1.0`), `rejected.jsonl`, `audit.jsonl` (the screen
record of every assertion under a figure head), `summary.json`, `candidates.meta.json`. Each call
creates a new `runs/questions-figures-<UTC>-<tag>/` with manifest (protocol and code hashes, git
state, input hashes, prompts, parameters, seed, model catalogue metadata, hardware, timings, aborts,
counts) and every request and full response per stage. Cost, price and billing fields are removed
before storage; the API key is never logged. `build/` and `runs/` are not part of the repository.

## 7 Freeze

`protocols/P1-figures.sha256` records the SHA-256 of this file, of `figure_seeds.py` and of the
imported P1-questions modules. `figure_seeds.py` refuses to run when any of them differs.

Disclosure: before the freeze, the graph was inspected for the structure of figure heads, grade
triples and counts of statements and pages under a draft of the screen (82 pages). No question had
been generated and no model had been called at that point.

## 8 Status of every statement in the output

- **Measurement**: head patterns in the graph; presence of triples; OCR n-gram recall; existence of
  image and OCR files; closed-book answers.
- **Heuristic**: that a figure head in `header_path` means the statement is printed inside a figure;
  the tier "clearly derivable"; the judge's verdict on free-text answers.
- **Hypothesis**: that statement, role entities and grade are on the page as extracted, that the
  page is the only place answering the question, and that the question needs the figure.

The graph is machine-extracted. A candidate is not a fact.

## 9 Known limits

1. `header_path` is produced by the extraction model; figure captions, legends and text next to a
   figure can carry a figure head. Whether the evidence is graphical is decided at image verification.
2. The screen removes verbatim duplicates in running text only; a paraphrase elsewhere in the
   document or in another document can answer the same question from text.
3. OCR support uses model-generated transcriptions, which may share errors with the graph. Text
   inside graphics is transcribed less reliably than running text, so the 0.5 threshold favours
   figures with legible text.
4. Short flowchart nodes depend on their path; the verbalizer sees the header path but not the image,
   and may reject or under-specify such items.
5. The fallback to ranks 2 and 3 conditions the choice of statement on verbalizer and closed-book
   verdicts, exactly as the closed-book filter conditions the main set.
6. The limits of P1-questions section 6 on grade questions, hosted model revisions and the style
   examples apply unchanged. No level-of-evidence direction is expected to be available.

## 10 Deviations

Changes after freezing get a new version number, a dated entry here, a new freeze file entry and a
new run directory.
