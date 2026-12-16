# Study records

The release includes summary results, file inventories and selected run metadata. Each step guide identifies the relevant study runs. Restricted records are stored separately and require independent access permission.

| Step | Guide |
|---|---|
| 1 · Corpus and question set | [`step1/RECORDS.md`](step1/RECORDS.md) |
| 2 · Search in isolation | [`step2/RECORDS.md`](step2/RECORDS.md) |
| 3 · Model and agent | [`step3/RECORDS.md`](step3/RECORDS.md) |
| 4 · Answer skills | [`step4/RECORDS.md`](step4/RECORDS.md) |
| 5 · Final correctness | [`step5/RECORDS.md`](step5/RECORDS.md) |

## File inventories

Each `records/INDEX.tsv` identifies input, result and provenance files by relative path, byte count and SHA-256. The `kept_in` column distinguishes distributed files (`git`) from restricted files (`local`). The index is also a record of source paths in the original study layout.

The full corpus, original publications, model weights, workspaces, unfiltered responses and tool traces are excluded from this archive. The [Step 5 records guide](step5/RECORDS.md) describes the restricted bundle of 224 traces and how to verify the complete replay.

## Public inputs and outputs

Use `question_id` to join each run to the original [development](step1/s6_question_set/dev.jsonl) or [test](step1/s6_question_set/test.jsonl) questions and [evidence](step1/s6_question_set/evidence.tsv). The original split has 102 and 114 questions. Later development and final runs retain 101 and 112 respectively. Use each run's IDs as its roster.

| Directory | Public rows |
|---|---|
| [Step 2](step2/published/) | 3,060 rankings with page IDs, scores and retrieval metrics. The [index fingerprints](step2/published/index/SHA256SUMS) cover four original embedding stores. |
| [Step 3](step3/published/) | 1,547 responses from the model screen, answer stages and runtime study, plus available scores. |
| [Step 4](step4/published/) | 1,365 responses from the writing study, integrated skill runs and exploratory context comparisons, plus available scores. Run names containing `-5-` here refer to the development context experiment. |
| [Step 5](step5/published/) | 224 final responses and 224 per-question correctness decisions. |

Each file retains the source run directory name. Score jobs can have a separate run ID. These files are selected fields from the original records. They omit raw messages, tool arguments, reviewer explanations, page content and error logs. A conservative overlap filter replaced 2,335 of 9,059 claim texts with null and a UTF-8 SHA-256 digest when at least 12 consecutive case-folded word tokens also appeared on a corpus page. This is a screening heuristic. Page references remain intact. Scores refer to the original responses.

Use [Step 2](step2/README.md) to rebuild search from authorized inputs. Vector arrays and licensed terminology resources require separate distribution permission.
