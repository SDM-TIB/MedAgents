#!/bin/sh
# Regenerate the repository locks (*-repo.sha256) and the study maps after a code change.
# The study locks (P2.sha256 … P5-v2.sha256, captions.sha256, figure-ocr.sha256) are records and are never rewritten.
set -eu
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
src() { find "$@" -type f \( -name "*.py" -o -name "*.txt" -o -name "*.sh" -o -name "*.yaml" -o -name "*.json" -o -name "*.mjs" -o -name "*.md" \) \
  -not -path "*/tests/*" -not -path "*/__pycache__/*" -not -path "*/records/*" -not -path "*/results/*" -not -path "*/tables/*" -not -path "*/example/*" \
  -not -name "README.md" -not -name "RECORDS.md" -not -name "SELECTED.yaml" -not -name "provenance.json" | sort | xargs sha256sum; }
code() { find "$@" -type f \( -name "*.py" -o -name "*.txt" -o -name "*.sh" \) -not -path "*/tests/*" -not -path "*/__pycache__/*" -not -path "*/records/*" -not -path "*/results/*" | sort | xargs sha256sum; }

# Separate release digests for edited protocol copies. Preserve the study inventories.
sha256sum protocols/P1-merge.md protocols/P1-proof.md protocols/P1-questions.md protocols/P1-native.md \
  protocols/P1-spot.md protocols/P1-editor-audit.md protocols/DEVIATIONS.md \
  step2/s5_umls_concept_search/index/protocol.md > protocols/notes-repo.sha256
{ sha256sum protocols/P1-figures.md; tail -n +2 protocols/P1-figures-repo.sha256; } > protocols/P1-figures-repo.tmp
mv protocols/P1-figures-repo.tmp protocols/P1-figures-repo.sha256

{ sha256sum protocols/captions.md protocols/figure-ocr.md; code step1/s5_corpus_structure; } > protocols/captions-repo.sha256

"$PY" -m step2.shared.study_map >/dev/null
{ sha256sum protocols/P2.md protocols/P2-study-map.tsv; code step2; } > protocols/P2-repo.sha256

"$PY" -m step3.study_map >/dev/null
{ sha256sum protocols/P3.md protocols/P3-selection.md protocols/P3-study-map.tsv; src step3 step4/s1_skills/skills.py; } > protocols/P3-repo.sha256
{ sha256sum protocols/P4.md protocols/P4-study-map.tsv; src step4/s1_skills
  sha256sum step3/s2_answer_stages/render.py step3/s2_answer_stages/prompts.py step3/s3_agent_loop/loop.py step3/s3_agent_loop/tools/render.py; } > protocols/P4-repo.sha256

"$PY" -m study_support.s3_scoring.study_map >/dev/null
{ sha256sum protocols/P5.md protocols/P5-v2.md protocols/P5-study-map.tsv
  src step5 step4/s1_skill_generation
  sha256sum step5/results/paired.jsonl step5/*/records/INDEX.tsv
  find study_support step4/s2_skill_comparison -type f \( -name "*.py" -o -name "*.yaml" -o -name "*.json" \) -not -path "*/tests/*" \
    -not -path "*/__pycache__/*" -not -path "*/records/*" -not -path "*/results/*" -not -path "*/tables/*" -not -name provenance.json | sort | xargs sha256sum; } > protocols/P5-repo.sha256

sha256sum -c --quiet protocols/*-repo.sha256 && echo locks-ok
