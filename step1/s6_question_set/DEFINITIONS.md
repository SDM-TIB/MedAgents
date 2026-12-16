# Question set · definitions

These are the exact selection rules behind slides 9 to 14. Every rule is deterministic unless a model is named. All counts come from the study run (seed 20261213).

## Source 1 · BRINK rows

**Input.** The file `stage1_sources/source1_brink/data/val_cleaned_final_with_complexity.tsv` has 299 rows. BRINK produced them from AMIE3 rules over GuideLineKG. Each row holds a question, an answer, the rule, its grounding triples and the declared hops.

### Anchored (299 → 188) · `source1_brink/step1_anchor.py`

A row is kept if all three conditions hold:

1. The question names a graph node in the form `unit/node`. The node can be a text unit `tu`, an assertion `na`, an entity `e` or a grade record `gr`/`sg`.
2. The first answer is not a graph label from `SCHEMA_DISCARD_ANSWERS`. These labels are recommendation status, entity type, operation and ontology class.
3. The first question node resolves in the GuideLineKG Step 5 archive. The archive returns its document, page and verbatim statement.

The 111 dropped rows break down as follows:

| Reason | Rows |
|---|---:|
| Answer is a graph label (65 of them answer `PRESENT`) | 96 |
| Ontology question without a node (`type_of_chemical_entity`) | 11 |
| Question names no node | 4 |

Every dropped row is listed with its reason in `discarded.jsonl`.

### Usable (188 → 156) · `source1_brink/step2_audit.py`, `source1_brink/step3_tasks.py`

An anchored row becomes one question task if none of the rules below fires. A row can break several rules, so the rows column sums to more than 32. In total, 32 rows were excluded.

| Rule | Exact test | Rows |
|---|---|---:|
| Unsupported form | The rule head asks for neither a grade, nor an entity role, nor a direction. In this run all three cases were `occursInAssertion`. | 3 |
| Grade not unique | The node links to more than one grade value of the asked dimension. The same statement text also carries a different grade elsewhere in the graph. | 2 |
| Not a recommendation | The assertion's `recommendation_status` is not `PRESENT`. | 7 |
| Fragment | The statement has fewer than six words. | 10 |
| Duplicate | Same document, same normalised statement, same task and same reference answer as an earlier row. This catches 7 rows; 2 more are caught after retasking. | 9 |
| Direction without target | Direction questions always answer `FOR`. Each is retasked to ask for the intervention its assertion recommends, and dropped if the assertion names none. | 2 |

Some checks never caused an exclusion in this run:

- All 532 grounding triples exist in the N-Triples graph.
- No BRINK answer contradicts the linked grade.
- No page or page image is missing.

Of the 188 rows declared as 2-hop, 152 touch only one statement. For this reason every BRINK task requires exactly one statement.

## Source 2 · two-statement questions (own construction) · `source2_two_statement/build_pairs.py`

| Step | Rule | Result |
|---|---|---:|
| Pool | Text units with 8–90 words, exactly one assertion with status `PRESENT`, exactly one linked class (I, IIa, IIb, III), and on one page. Duplicates within a document are removed. | 2,127 |
| Compare | Same document, different pages, the same single target intervention (no generic label) and different classes. One random pair is drawn per document and intervention. | 56 pairs |
| Bridge | Same document, different pages. The target of A (two words or more) occurs as a whole word in the population or condition of B, and B recommends something else. | 25 pairs |
| Sampling | At most 30 pairs per type and 3 per document. OCR 5-gram recall must be ≥ 0.8 for both statements, and both page images must exist. | 22 + 21 |

The pairing is a string heuristic on graph labels. That the two statements relate as claimed is a hypothesis. The wording model and the image check test it; clinical experts do not.

## Source 3 · unanswerable questions (own construction; code name `gap`) · `source3_unanswerable/build_probes.py`, `stage5_image_check/unanswerable_check.py`

**Out of corpus.** The list `OOC_TERMS` fixes 30 agents or procedures, each with a clinical setting. A term is kept if its normalised name appears in none of the 2,780 original OCR page texts and in none of the 44,255 graph entity labels. This leaves 24 terms; 20 are drawn.

**Unpaired.** A medication and a condition are paired under these conditions:

- The medication is the target of a recommendation in at least 3 documents.
- The condition occurs in at least 3 documents.
- Both appear on at least 5 OCR pages each, but never on the same page and never in the same graph unit.

This yields 11,259 pairs; 8 are drawn, and each name is used once.

**Verification.** A candidate goes through three checks:

1. A model lists synonyms, German names, abbreviations and trade names for the term.
2. A whole-word search runs over the final corpus. Any hit for an out-of-corpus term rejects the candidate. For an unpaired candidate, a joint hit rejects it, and so does a medication that appears on no page or on more than 12 pages.
3. Two vision models read the three best-matching setting pages and every page that names the intervention. Both must judge the question sensible, not leading, without a false premise, and unanswered.

**Result.** All 20 out-of-corpus candidates were confirmed. All 5 unpaired candidates were dropped: 3 by the coverage rule and 2 because of an invalid review format.

Absence is measured on strings and on a sample of pages. That the whole corpus contains no answer is a hypothesis.

## Source 4 · figure questions (own construction) · `source4_figures/build_figure_questions.py`

A figure question is answered by a recommendation printed inside a figure, such as an algorithm, a flow chart or a central illustration. This source runs stages 2–4 itself, with the same models, prompts and seed as the text questions.

| Step | Rule | Result |
|---|---|---:|
| Screen | A graph assertion is screened if its heading path names a figure. Headings that mark a table, footnote, continuation or cross-reference exclude it. To be eligible, it needs six words or more and OCR 5-gram recall ≥ 0.5, and its page image must exist. A grade or entity is taken only where the JSON and the N-Triples agree. Statements already used by a text question are excluded. | 1,007 → 204 |
| Select | Up to 3 statements per page, ranked: clearly derivable first, then OCR support | 149 items |
| Wording and filters | As for text questions. The question must also not point at the graphic. | 82 and 14 dropped |
| One per page | The best surviving item of each page becomes the candidate | 35 |
| Image check | On the original page image | 16 final |

"Inside a figure" is inferred from the heading path in the graph. The image check confirms it.

