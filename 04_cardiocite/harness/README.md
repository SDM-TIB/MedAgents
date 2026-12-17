# Step 3 · Model and agent

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../docs/reproduce.md).

Step 3 answers the questions. It first picks one of three open-weights models on the development questions, then compares four answer stages (no sources, text RAG, multimodal RAG, research agent) on the frozen search of Step 2, each model in its native harness, with GPT-6.3 Astra as the fixed reference. Protocol: [P3](../../protocols/P3.md) with the selection sequence in [P3-selection](../../protocols/P3-selection.md). The folders follow the slide order.

| Folder | Slide | Content |
|---|---:|---|
| `s1_model_selection/` | 29–34 | The four model files with pinned revisions, the development screen (`screen_dev.py`) and the recorded choice `SELECTED.yaml` |
| `s2_answer_stages/` | shared | One entry point per stage 0–3 plus the paired rewrite, the shared prompts, the shared budget and the registered study design (14 arms, 11 comparisons) |
| `s3_agent_loop/` | 31 | The loop around one question: tools `search_corpus`, `read_page`, `bash`, the sandbox, corpus and image access, the unified trace |
| `s4_native_harness/` | 30 | Adapters for Qwen-Agent, Codex SDK, Codex CLI and Pi, and the harness environment (`setup.sh`, pinned packages) |
| [`s5_runtime/`](s5_runtime/runtime.py) | 35–39 | Initial evidence, paired timing, tool calls, scoring and the remaining error |
| `tests/` | – | Offline suite with a scripted harness and a synthetic corpus (no network, no model, no real questions) |
| `study_map.py` | – | Bridge to the study's code locks (`protocols/P3-study-map.tsv`, `P4-study-map.tsv`) |

## Results deck · slides 29–39

Run `python -m step3.s5_runtime.runtime` from the repository root with the local records installed. It prints JSON and makes no network requests. The output includes a question and answer excerpts and should stay local.

| Slides | Code and interpretation |
|---|---|
| 29–34 | The original selection stays frozen. `screen()` recounts the three models on the 101 shared development questions after one post hoc exclusion. |
| 35 | `InitialRun` uses the ordinary Qwen S3 harness. Its first search uses the question verbatim and consumes one of twelve searches. The model receives ten page texts and the top three images before its first turn. |
| 36 | `timing()` computes within-question savings and a percentile interval from 10,000 resamples of nine families (seed 20261213). The comparison is descriptive. Concurrency changed from four to eight workers and 3B used throughput routing. |
| 37 | `arm()` checks the traces, including the initial search, before counting tool calls. |
| 38 | `quality()` reports all pairs, then the subset with valid outputs in both arms. Format errors count as incorrect in the main analysis. |
| 39 | `failure()` reads the returned status and two excerpts from the raw response. The expected decision comes from the gap label. The proposed explanation is a hypothesis. |

This exploratory comparison is separate from the registered P3 test design. See [the record guide](RECORDS.md) for the archived inputs.

## Flow

Run from the repository root with the harness environment, `PY=build/harness-env/venv/bin/python` (see `s4_native_harness/`). Every run writes a new folder `runs/<run_id>/` with `manifest.json`, `responses.jsonl`, `traces/` and `work/`. A run folder is never reused.

```sh
D=step1/s6_question_set/dev.jsonl
$PY -m step3.s1_model_selection.screen_dev run --benchmark $D           # slides 29–34: three candidates, stage 3, same search and budget
$PY -m step3.s1_model_selection.screen_dev seal ...                      # bind the three runs before any scoring
$PY -m step3.s1_model_selection.screen_dev select ...                    # apply the P3 rule once, write SELECTED.yaml
$PY -m step3.s2_answer_stages.s0_closed   --model qwen4 --benchmark $D   # question only
$PY -m step3.s2_answer_stages.s1_text_rag --model qwen4 --benchmark $D   # one search, text of the top 10 pages
$PY -m step3.s2_answer_stages.s2_mm_rag   --model qwen4 --benchmark $D   # plus the top 3 page images
$PY -m step3.s2_answer_stages.s3_agent    --model qwen4 --benchmark $D [--images off]   # slide 31: research agent
$PY -m step3.s2_answer_stages.render      --model qwen4 --benchmark $D --source runs/RUN/responses.jsonl --skills off|auto   # Step 4
```

`--model` is `qwen4`, `inkling2`, `lfm3`, `astra` or a path to a model file. The search is an external program, by default `python -m step2 search --query {query} --k {k}` (the frozen configuration of Step 2). The locked test file is refused without a registered design: `python -m step3.s2_answer_stages.study_design test` pins all arms and comparisons from the lock file alone, before any test question is read.

## Inputs

- Questions: `step1/s6_question_set/dev.jsonl` (and `test.jsonl` only through the registered design). Only `question_id`, `question`, `audience` and `language` reach a model.
- Corpus: `build/corpus/corpus.sqlite` from Step 1. Search: `step2/s4_combined_search/FROZEN.yaml`; its digest is written to every run manifest.
- Budget: `s2_answer_stages/budget.yaml` (900 s wall clock, 12 searches, top 10 pages, 3 page images, 2000 px). The same file for every model, harness and stage.
- Credentials: `OPENROUTER_API_KEY` for the hosted open models, an existing `codex` login for Astra, `CARDIOCITE_LFM3_BASE_URL` for the LFM3-VL server. Read from the environment or a local `.env`, never logged or traced.

## Study record

`s1_model_selection/SELECTED.yaml` is the selection as recorded by the study run, byte-identical. It names the archive's files (`benchmark/…`, `runs/…`) and reports the original P5 measure (`strict`: 21, 9 and 9 of 102). The historical P5 v2 rescoring used the same stored judgments (95, 84 and 33 of 102 correct) and retained the order Qwen4-35B-A3B, Inkling 2 Mini, LFM3-VL-2B. The model files, the budget, the prompts and both skills are byte-identical to the study. `protocols/P3-study-map.tsv` lists every file of the study lock `protocols/P3.sha256` next to its file and digest here (`identical`, `ported`, `not ported`). `protocols/P3-repo.sha256` locks the files of this repository.

The study pinned the hosted releases `qwen/qwen4-35b-a3b-20261203` and `thinkingmachines/inkling-2-mini-20261120` to one provider and quantization (`fp4`, no fallback, no data collection). The routing program and the model server for LFM3-VL are not part of this repository (see `protocols/DEVIATIONS.md`). A model file's `base_url_env` and `model_id_env` point a model at any endpoint that serves the pinned revision.

## Checks

```sh
uv run --frozen pytest -q step3 step4/s1_skills            # loop, tool and sandbox tests are skipped without the harness environment
build/harness-env/venv/bin/python -m pytest -q step3       # full offline suite
python -m step3.study_map                                   # rebuild and check the study maps
sha256sum -c --quiet protocols/P3-repo.sha256 protocols/P4-repo.sha256
```

Live checks against real endpoints are opt-in: `CARDIOCITE_LIVE=1 … -m pytest step3/tests/test_live.py -m live`.

## Study records

Input and result traces of every experiment of this step are stored next to the code. See [`RECORDS.md`](RECORDS.md).
