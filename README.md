# CardioCite

[Open the CardioCite research agent](https://innocent-frank-replacing-separation.trycloudflare.com) · Reviewer demo with IP screening. No password required. This temporary link may change when the tunnel restarts.

Evidence-grounded question answering over cardiology guidelines. The repository is ordered by study step; each step folder follows the order of the project slides.

## Start the desktop app

Install Docker Desktop and Python. For local inference install Ollama as well. Run one command from this directory and choose local download or OpenRouter.

**Windows PowerShell**  `py docker/start.py`

**macOS Terminal**  `python3 docker/start.py`

[Desktop setup](docker/README.md) explains automatic model selection, credentials and how to mount the study corpus. A clean checkout opens a two-line demonstration with local text search. [Public inputs and outputs](RECORDS.md) are organized by study step.

## Study layout

| Folder | Content |
|---|---|
| `step1/` | Corpus and question set: splitting, families, three OCR readers, VLM merge, corpus database, questions, and central `models.json` |
| `step2/` | Search: fixed search models, text and figure search, measurement and the frozen search configuration (protocol P2) |
| `step3/` | Model and agent: model selection on dev, answer stages 0–3, agent loop with tools, native harness per model (protocol P3) |
| `step4/` | Audience inference, Agent Skills and historical writing experiment with `writing-for-experts`, `writing-for-patients`, paired rewrite on the same evidence (protocol P4) |
| `step5/` | [Final test](step5/README.md) · 112 paired questions, correctness only, archived replay and human review |
| `core/` | Shared helpers: generic OpenAI-compatible LLM client (`llm.py`), run records, image utilities, repository paths |
| `protocols/` | Frozen protocols (P1–P5, P5 v2), locks, study maps and documented deviations |

`data/`, `build/` and `runs/` hold private inputs and outputs and are not versioned.

See the [records guide](RECORDS.md) for available outputs and restricted inputs.

## Final evaluation

Run `python -m step5.s3_correctness.replay` offline to reproduce the paired summary. [Step 5](step5/README.md) documents the two measured arms, historical content verdicts and how to review a fresh run without a model judge.

## Configuration

All Step 1 model identifiers and pinned Hugging Face revisions live in `step1/models.json`. Multimodal LLM steps use the provider-agnostic OpenAI-compatible client in `core/llm.py` (`LLM_BASE_URL`, `LLM_API_KEY`).

## Setup

```sh
uv sync
python -m pytest -q step1 step2 step3 step4 step5
```

## Reproducibility and access

The [study sequence](docs/study.md) links the five steps. The [protocol amendments](protocols/DEVIATIONS.md) distinguish the original design from the repeated test. Original study fingerprints are preserved in the protocol inventories. Repository locks cover the files supplied here.

[Mahsa’s complete BRINK directory](step1/s6_question_set/stage1_sources/source1_brink/upstream/) includes the [question tables](step1/s6_question_set/stage1_sources/source1_brink/upstream/data/AgentKG/modal_output/question/), rules, groundings and evaluation scripts. The [BRINK validation table](step1/s6_question_set/stage1_sources/source1_brink/data/val_cleaned_final_with_complexity.tsv) contains the 299 source rows. The [BRINK guide](step1/s6_question_set/stage1_sources/source1_brink/README.md) explains how they were processed into benchmark questions.

Use the [software license](LICENSE) and [data notice](LICENSE-DATA) separately. Source publications and raw traces require separate access. This research software has no clinical validation.
