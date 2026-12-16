# BRINK question source

The study starts with the [cleaned BRINK table](data/val_cleaned_final_with_complexity.tsv). Its 299 rows contain questions, answers, rules and grounding triples. The final [development](../../dev.jsonl) and [test](../../test.jsonl) files include questions from multiple sources. Filter by the `BRINK-` prefix in `seed_id` to find the BRINK-derived questions. Run the three numbered Python modules here for anchoring, auditing and task construction as described in the [question set guide](../../README.md).

[Upstream code](upstream/) preserves Mahsa-For’s generation and evaluation scripts, dependencies and example inputs. The [original documentation, tools and generated data](https://github.com/SDM-TIB/MedAgents/tree/649d5d277ddb43563a36be2e3b24b82be9139a44/evaluation/brink) remain in the Git history. Use that complete directory to rerun upstream generation.

## Verify the study input

Run this command from the repository root to verify the table against the original study digest.

```sh
echo "5c2247ceeafef00134d749bf9d8f7a57186316cb4769b0245292bd4a8a14d192  step1/s6_question_set/stage1_sources/source1_brink/data/val_cleaned_final_with_complexity.tsv" | sha256sum -c -
```
