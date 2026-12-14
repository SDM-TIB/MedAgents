# From the BRINK export to the locked question set

The study starts from the supplied BRINK file `val_cleaned_final_with_complexity.tsv`. Its 299 rows are graph questions. The first step follows their identifiers into GuideLineKG to recover the underlying statements. The upstream project and the private input table are separate from the software export. Authorized custodians can use the path below and the upstream notes in `evaluation/brink/README.md`.

**57 retained pairs come from BRINK.** Of these, 38 preserve the original task type. The other 19 ask which intervention was recommended. The corresponding direction tasks all shared the answer `FOR`. Keeping those tasks unchanged would reward a constant answer. The ledger labels each conversion `retasked_from_direction`. The 57 pairs draw on 54 distinct statements. Each pair includes one English expert question and one English patient question.

## Accounting

| Stage | Output | Reason for the change |
|---|---:|---|
| [Resolve the supplied rows](../resolve_brink.py) | 188 of 299 | 111 rows fail the source-node or task eligibility rules. Each has a disposition in the private discard ledger. |
| [Audit evidence](kg.py) and [derive tasks](tasks.py) | 156 of 188 | Check graph edges and grade links, reject conflicts and incomplete tasks, retarget direction questions and deduplicate again. |
| [Add statement pairs](multihop.py) and [provisional gaps](gaps.py) | 227 | Add 43 two-statement tasks and 28 candidate gaps, each with a separate origin. The number of graph hops cannot establish how many statements a reader needs. |
| [Draft both wordings](verbalize.py) and [remove source clues](source_filter.py) | 176 | The verbalizer accepts 177 tasks. One fails after the allowed source-filter repair. The five private clinician examples guide phrasing. |
| [Test difficulty](filter_3llm.py) | 122 | Three models receive the question alone. Remove 54 tasks all three solve in expert wording. Gaps bypass this filter. The remaining set has 68 BRINK, 29 two-statement and 25 gap candidates. |
| [Build a separate figure pool](figure_seeds.py) | 35 additional | From 149 tasks, 67 survive wording checks, 14 are solved by all three models and 18 rank behind another eligible task on the same page. |
| [Verify evidence](../verification/read.py) and [check absence](../verification/gaps.py) | 108 of 157 | Retain 57 BRINK, 15 two-statement, 16 figure and 20 gap pairs. Each passed its technical verification procedure. |

The closed-book models answer both wordings. The unanimity rule uses only the expert version. A separate admission rule requires three graded answers for **each** wording of any retained positive. Exact class and evidence-level questions use deterministic grading. Free-text answers use a separate judge.

The first image reader proposes criteria and page rectangles. The second sees the selected full pages, proposed cutouts, questions, references and criteria. It checks equivalence, support, uniqueness, completeness, sufficiency and necessity. These are model-based decisions. Clinical review remains separate.

The 49 exclusions at verification comprise 21 invalid review formats, 12 candidates without confirmed graphical evidence, five second-reader rejections, four failed localizations, three incomplete closed-book panels, three failed gap coverage checks and one missing second evidence page. A technical failure does not establish that the question itself was wrong.

All retained gaps are absent-target probes. The review expands English and German aliases, scans the bounded collection and inspects control images. A [rescan](../verification/rescan.py) can veto a putative gap. Zero matches cannot rule out every synonym or OCR omission.

## Files and counting units

| File | Meaning |
|---|---|
| `benchmark/verification.tsv` | One disposition for each of the 157 candidates. A blank split means exclusion. Join using `seed_id`. |
| `benchmark/dev.jsonl` | 51 pairs and 102 wordings for development. Each pair shares its evidence, family and verification identifier. |
| `benchmark/test.jsonl` | 57 pairs and 114 held-out wordings. Keep references and evidence outside the answering system. |
| `benchmark/evidence.tsv` | 378 links from wordings to regions. The two wordings share 189 region assignments. Use `question_id` and the region number within a wording. |
| [LOCK.sha256](../LOCK.sha256) | Hashes of the four exports, catalog and protocol inputs. [The allocation code](split.py) keeps families together and checks for overlap. |

## Reproduce the question set

### Offline resolution from the supplied graph

Run from the repository root in an environment prepared as in the [main README](../../README.md). Place the authorized Step 5 archive at `../scratchpad/guidelinekg/GuideLineKG_step5.zip` or supply `--graph` explicitly. The resolver uses the repository copy of the input TSV by default.

```sh
.venv/bin/python -m benchmark.resolve_brink --study --out build/brink-reproduction
```

The destination must be new. Study mode checks the hashes of both inputs and all three deterministic products. The file `resolved_candidates.jsonl` is the exact input for the candidate run. The two other files are `discarded.jsonl` and `summary.json`. The path labels inside the summary are stable logical identifiers. For new source material, specify `--tsv` and `--graph`, omit `--study` and keep the result separate.

### Offline replay of the locked edition

```sh
make replay-questions
```

[The replayer](../../infra/replay_questions.py) requires authorized local inputs, the private clinician DOCX, archived responses, page reviews, verification records and the original and caption-enriched database editions. See [the input inventory](../../docs/RIGHTS.md) and [the prompt register](../../docs/step1-prompts.md). A source-only checkout can run the synthetic tests and the lock checks with `make check-step1`.

The replay rebuilds 2,616 distinct acquisition jobs, including 2,661 recorded attempts. It checks the generated model, messages, seed, parameters, metadata and request digest before using each response. It rejoins the saved image decisions and negative controls, recomputes the family split and compares the resulting bytes against the original lock. It also checks the registered gap terms against the active caption edition. It writes only a new private verification record. It does not seek new judgments or replace any benchmark file.

### New acquisition in a separate study workspace

The following commands describe the acquisition order. Use a fresh workspace for a different edition. The language and vision stages send authorized data to the configured provider and require `OPENROUTER_API_KEY`. The example document belongs at `build/inputs/doctor.docx`. The graph, supplied OCR and image paths are specified in [P1-questions](../../protocols/P1-questions.md). The image verifier also uses the catalog and `build/corpus/page_lineage.tsv`. Use the same source edition and family definitions throughout.

```sh
PY=.venv/bin/python
RAW=evaluation/brink/data/AgentKG/modal_output/question/val_cleaned_final_with_complexity.tsv
RESOLVED=build/brink-reproduction/resolved_candidates.jsonl
$PY benchmark/construct/pipeline.py --tag check --input "$RESOLVED" --tsv "$RAW" --offline

# Provider calls start here. The figure stream excludes primary statements.
$PY benchmark/construct/pipeline.py --tag main --input "$RESOLVED" --tsv "$RAW"
$PY benchmark/construct/figure_seeds.py --tag main
$PY -m benchmark.verification.read answer
$PY -m benchmark.verification.read gap
$PY -m benchmark.verification.read answer --candidates build/question_figures/candidates.jsonl
```

The one-time [lock writer](split.py) expects the verified review cache, the original installed page edition and a fresh destination. It refuses to overwrite an existing lock. For this completed edition use the offline replay above. The portable corpus pipeline on its own produces a corpus and cannot supply the private verification cache.

## Method references

[Question construction](../../protocols/P1-questions.md) · [Graphical evidence](../../protocols/P1-figures.md) · [Image and gap checks](../../protocols/P1-verification.md) · [Allocation](../../protocols/P1-split.md) · [Code walkthrough](../../docs/step1-code.md#from-brink-rows-to-candidate-questions)
