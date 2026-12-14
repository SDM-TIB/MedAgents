# CardioCite agent harness

Stages 0–3 and the paired re-rendering, each model in its native harness. The specification is [protocols/P3.md](../../protocols/P3.md).

## Setup

```sh
agent/harness/setup.sh            # creates build/harness-env (add --locked for the tested versions)
build/harness-env/venv/bin/python -m pytest agent/harness/tests -q
```

Needs `uv`, Node 22 with `npm`, `bwrap`, and `/usr/bin/codex` with an existing login for Astra. OpenRouter access is read from `OPENROUTER_API_KEY` in the environment or the private parent `.env`; the value is never logged. LFM3-VL needs `CARDIOCITE_LFM3_BASE_URL` (and optionally `CARDIOCITE_LFM3_MODEL_ID`, `CARDIOCITE_LFM3_API_KEY`).

## Running

From the repository root, with `PY=build/harness-env/venv/bin/python`:

```sh
$PY -m agent.stages.s0_closed   --model qwen4 --benchmark benchmark/dev.jsonl
$PY -m agent.stages.s1_text_rag --model qwen4 --benchmark benchmark/dev.jsonl
$PY -m agent.stages.s2_mm_rag   --model qwen4 --benchmark benchmark/dev.jsonl
$PY -m agent.stages.s3_agent    --model qwen4 --benchmark benchmark/dev.jsonl [--images off] [--skills off|auto|oracle]
$PY -m agent.stages.render      --model qwen4 --benchmark benchmark/dev.jsonl --source runs/RUN/responses.jsonl --skills off|auto|oracle
$PY -m agent.screen_dev run     --benchmark benchmark/dev.jsonl
```

`--model` is `astra`, `inkling2`, `qwen4`, `lfm3` or a path to a model YAML. Common options: `--run-id`, `--runs-dir`, `--budget`, `--seed`, `--limit`, `--question-id`, `--jobs`, `--corpus`, `--retrieval-cmd`, `--retrieval-mode`, `--retrieval-cwd`. A benchmark file whose name starts with `test` is refused without `--final-test`.

Inputs: benchmark JSON Lines with `question_id`, `question`, `audience` (`language` optional; every other field is ignored and never reaches a model), the corpus database `build/corpus/corpus.sqlite` (`corpus/schema.sql`), and the retrieval program `python -m retrieval search --query TEXT --k K` printing a JSON list of `{page_id, image_sha256, score, rank}`.

Outputs: `runs/<run_id>/{manifest.json, responses.jsonl, traces/, work/}`. A run directory is never reused.

## Layout

| Path | Content |
| --- | --- |
| `loop.py`, `cli.py` | one question, one harness process, wall-clock limit, response record |
| `adapters/` | Codex CLI, Codex SDK, Qwen-Agent, Pi: launch and event translation only |
| `../tools/` | `search_corpus`, `read_page`, `bash`, the tool service and its MCP front end |
| `sandbox.py` | bubblewrap sandbox of `bash` |
| `skills.py` | staging of Agent Skills and measured loading |
| `prompts.py`, `budget.yaml` | shared prompts and budgets |
| `tracer.py` | unified trace, no cost fields |
| `tests/` | offline suite with a scripted harness and a synthetic corpus; `test_live.py` for real endpoints |

Synthetic fixture for manual runs: `$PY -m agent.harness.tests.synthetic build/harness-fixture`.
