# BRINK question source

The study starts with the [cleaned BRINK table](data/val_cleaned_final_with_complexity.tsv). Its 299 rows contain questions, answers, rules and grounding triples. The final [development](../../dev.jsonl) and [test](../../test.jsonl) files include questions from multiple sources. Filter by the `BRINK-` prefix in `seed_id` to find the BRINK-derived questions. Run the three numbered Python modules here for anchoring, auditing and task construction as described in the [question set guide](../../README.md).

## Original BRINK files

[Mahsa’s original BRINK directory](upstream/) contains all 300 files from the [archived version](https://github.com/SDM-TIB/MedAgents/tree/649d5d277ddb43563a36be2e3b24b82be9139a44/evaluation/brink). The original layout keeps the scripts and their relative paths together.

| Material | Files |
|---|---|
| Validation questions | [Initial](upstream/data/AgentKG/modal_output/question/val.tsv) · [Cleaned](upstream/data/AgentKG/modal_output/question/val_cleaned.tsv) · [Final](upstream/data/AgentKG/modal_output/question/val_cleaned_final.tsv) · [With complexity](upstream/data/AgentKG/modal_output/question/val_cleaned_final_with_complexity.tsv) |
| Rule mining | [Settings](upstream/data/AgentKG/modal_output/RULES_README.md) · [Indexed rules](upstream/data/AgentKG/modal_output/rules_with_global_index.json) |
| Groundings | [Summary](upstream/data/AgentKG/modal_output/grounding_output/grounding_summary.json) · [JSON and TSV files by rule](upstream/data/AgentKG/modal_output/grounding_output/) |
| Generation and evaluation | [Original instructions](upstream/README.md) · [Scripts](upstream/scripts/) · [Evaluation](upstream/evaluation/) |

The study input in `data/` is byte-for-byte identical to the upstream validation table with complexity. The archive covers the files saved by the original authors. See their instructions for external prerequisites.

## Verify the study input

Run this command from the repository root to verify the table against the original study digest.

```sh
echo "5c2247ceeafef00134d749bf9d8f7a57186316cb4769b0245292bd4a8a14d192  step1/s6_question_set/stage1_sources/source1_brink/data/val_cleaned_final_with_complexity.tsv" | sha256sum -c -
```
