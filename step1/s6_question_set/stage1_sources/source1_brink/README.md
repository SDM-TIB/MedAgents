# BRINK question source

The study starts with the cleaned BRINK table. Run the three numbered Python modules here for anchoring, auditing and task construction as described in the [question set guide](../../README.md).

[Upstream code](upstream/) preserves Mahsa-For’s generation and evaluation scripts, dependencies and example inputs. The [original documentation, tools and generated data](https://github.com/SDM-TIB/MedAgents/tree/649d5d277ddb43563a36be2e3b24b82be9139a44/evaluation/brink) remain in the Git history. Use that complete directory to rerun upstream generation.

To restore just the study input from a full clone, run these commands from the repository root in Bash.

```bash
(
  set -eC
  dest=step1/s6_question_set/stage1_sources/source1_brink/data
  mkdir -p "$dest"
  file=val_cleaned_final_with_complexity.tsv
  ref=649d5d277ddb43563a36be2e3b24b82be9139a44
  git show "$ref:evaluation/brink/data/AgentKG/modal_output/question/$file" > "$dest/$file"
  echo "5c2247ceeafef00134d749bf9d8f7a57186316cb4769b0245292bd4a8a14d192  $dest/$file" | sha256sum -c -
)
```
