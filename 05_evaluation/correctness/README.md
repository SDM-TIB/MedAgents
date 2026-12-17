# Step 5 · Correctness on the repeated test split

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../docs/reproduce.md).

Each model answered the same 112 questions, each in a fresh session. The research harness used Step 4A iteration 3. The web demo has a different scope and prompt.

| Model and native harness | Correct | Answerable | Correct abstentions |
|---|---:|---:|---:|
| Qwen4-35B-A3B · Qwen-Agent | 108/112 (96.4%) | 89/92 | 19/20 |
| GPT-6.3 Astra Low · Codex CLI | 111/112 (99.1%) | 91/92 | 20/20 |

Both passed 107 items. Qwen alone passed one, Astra alone four. Astra minus Qwen was +2.68 percentage points. The descriptive 95% interval runs from −2.33 to +8.11 points (nine families, 10,000 paired family resamples, seed 20261213). The split was used previously. The small number of families limits inference. Qwen had two format failures and two content failures. Astra had one content failure.

## 1 · Inputs

The [protocol](s1_inputs/protocol.md) and [audit](s1_inputs/audit.json) precede generation. Two versions of MH-0021 were excluded because the second reference did not establish the requested route. [Roster construction](s1_inputs/roster.py) verifies the original 114 and the exact filtered file against the [seal](s1_inputs/seal.json). The remaining questions comprise 56 per audience, including 20 intentional evidence gaps overall.

## 2 · Answer generation

[Model settings](s2_generation/models.json) and the [reader instruction](s2_generation/instruction.md) reproduce the study configuration. The [generator](s2_generation/generate.py) assembles the [S3 task and JSON contract](../../04_cardiocite/harness/s2_answer_stages/prompts.py), [initial evidence](../../04_cardiocite/harness/s5_runtime/runtime.py) and [two skills](../../04_cardiocite/skills/s1_skill_generation/.agents/skills). Only the skill catalogue is initially available. The model infers the reader. Both arms received the same ordered top ten texts and first three images on every question. The initial query consumes one of twelve searches. Each session has a 900-second wall clock.

For a new run, prepare the Step 1 corpus and images, Step 2 frozen late_image index and GPU environment, and [Step 3 sandbox](../../04_cardiocite/harness/s4_native_harness/README.md). Use a Python environment containing the required dependencies for the chosen harness and search. Each output directory must be new. Live calls incur charges and transmit questions and evidence to the selected service.

~~~sh
# OpenAI-compatible Chat Completions, one separate run per model.
# Supply OPENAI_API_KEY or LLM_API_KEY via the environment.
# Optional LLM_BASE_URL defaults to https://api.openai.com/v1.
LLM_MODEL=YOUR_MODEL python -m step5.s2_generation.generate astra --transport chat --out runs/chat-astra --live
LLM_MODEL=YOUR_MODEL python -m step5.s2_generation.generate qwen4 --transport chat --out runs/chat-qwen --live

# Historical harnesses require a local Codex login and OPENROUTER_API_KEY respectively.
python -m step5.s2_generation.generate astra --transport native --out runs/native-astra --live
python -m step5.s2_generation.generate qwen4 --transport native --out runs/native-qwen --live
~~~

Chat mode needs vision and tool calling. The Astra slot sends low reasoning effort. Changing transport, model alias or hosted model revision creates a new condition. The original CLI system defaults and hosted inference are outside the repository. Exact historic response bytes are available in the restricted records.

## 3 · Correctness only

The [decision rule](../study_support/s2_levels/decision.py) gives credit for a structured abstention on a gap. Format failures, technical failures, unnecessary abstentions and answers to gaps fail. On an answered, answerable item every required criterion must be met. No style, preference, skill or citation score enters correctness. Extra claims and citation fidelity require separate validation.

**Historical measurement.** The stored figures used Gemma 4 26B A4B IT for content verdicts. The [rubric](../study_support/s2_levels/content.py) and [request envelope](../study_support/s1_judge/judge.py) reconstruct the exact content requests. The offline replay checks their hashes and reads existing replies. It makes no model calls. The original evaluation also produced ancillary ratings. They are excluded from this release.

~~~sh
python -m step5.s3_correctness.replay         # public paired outcomes and interval
python -m step5.s3_correctness.replay --full  # restricted data, traces, prompts, verdicts and scores
python -m pytest -q step5
~~~

**New evaluation.** Use human content review. The first command exports the answer, question, reference and ordered criteria without model names. In a separate copy named reviewed.jsonl, fill each verdict with met, missing, wrong or uncertain. Preserve order and all other fields. The second command validates the completed review against the actual responses. Only met earns credit.

~~~sh
python -m step5.s3_correctness.review runs/chat-astra/responses.jsonl --out runs/blank.jsonl
python -m step5.s3_correctness.review runs/chat-astra/responses.jsonl --review runs/reviewed.jsonl --out runs/correctness.jsonl
~~~

See [records and costs](RECORDS.md), [paired results](results/comparison.json) and [discordant question IDs](results/error_ids.json).
