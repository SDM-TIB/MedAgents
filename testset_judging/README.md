# Test set judging

[**Open the interactive viewer**](http://62.238.122.79/r/cardiocite-testset-judging-c7a87d9d/)

This experiment uses three models to predict which of 50 non-BRINK questions resemble a selected set of BRINK examples. It preserves the original 112-question roster.

[Excel workbook](outputs/testset_judging.xlsx) · [All 112 rows](outputs/all_112.csv) · [Hard selection](outputs/hard.csv) · [Summary](outputs/summary.json) · [Offline viewer](outputs/index.html)

For offline use, download the folder and open `outputs/index.html` in a browser. In Excel, click a prediction's individual judge label to jump to the corresponding record on the Votes sheet. Each vote includes the trace filename and one-based line number.

## Data and scope

| Role | Questions | Use |
|---|---:|---|
| BRINK expert examples | 31 | 20 selected and 11 omitted examples in each request |
| BRINK patient wordings | 31 | Same pairs, excluded from examples and predictions |
| Two statements | 14 | 12 predicted Hard |
| Figures | 16 | 13 predicted Hard |
| Evidence gaps | 20 | 16 predicted Hard |

The [roster](inputs/testset.jsonl) uses [Step 5 question order](https://github.com/SDM-TIB/MedAgents/blob/3d819a17a2ccc08c0c279dc9eb94ed23b42a5e14/step5/published/qwen4/correctness.jsonl) and the [benchmark questions and answers](https://github.com/SDM-TIB/MedAgents/blob/3d819a17a2ccc08c0c279dc9eb94ed23b42a5e14/step1/s6_question_set/test.jsonl) at the same commit. Both wordings of MH-0021 had already been excluded. Each row retains its original question ID, pair ID, source method, task, audience, declared graph hops and evidence page IDs where available. Gold refers to the benchmark answer. Evidence gaps expect abstention.

## Method and limitations

The [ordered examples](inputs/examples.json) encode inclusion in the expert selection as `complex` (Hard) and omission as `simple` (Not hard). These are proxy labels. The clinical review concerned medical correctness. No explicit difficulty ratings were collected. Omission does not establish a medical error. In a separate leave-one-pair-out check, the majority recovered 17 of the 31 selection labels, compared with 20 for always predicting inclusion. Treat these exploratory predictions with caution. They do not establish clinical complexity or justify changing the benchmark.

The [skill](.agents/skills/predict-review-selection/SKILL.md) and [system prompt](prompt.txt) are identical. In separate sessions, all three [models](models.json) received the same 31 labeled example texts and one target text. The user payload contains no gold answer, source, ID, audience label or other model's vote. The wordings of each target pair were evaluated separately. At least two Hard votes assign Hard. Missing or duplicate votes stop replay. Confidence is descriptive and has no weight.

**Result.** 41 of 50 targets received a Hard majority. All three judges agreed on 26 of the 50 decisions. Of the 25 pairs, 18 were Hard in both wordings, five had split labels and two had neither wording marked Hard.

## Reproduce

From this directory with Python 3.11 or later, install the pinned dependencies and run the offline evaluation into a new directory.

```sh
python -m pip install -r requirements.txt
python judging.py --out build/replay
python check_release.py
```

The [three trace files](traces/) store 150 sanitized decisions from the original experiment. Each record includes a short model rationale, label, model ID, time, usage and the SHA-256 digest of the request body serialized with sorted keys, compact separators and UTF-8. The release excludes raw provider envelopes, hidden reasoning, private review files and credentials. The [checksums](SHA256SUMS) cover the inputs, implementation, traces and released outputs.

**Optional paid rerun.** Set `OPENROUTER_API_KEY` in your environment. Run `python judging.py --live --out runs/new-panel`. This transmits the examples and target questions to OpenRouter and stores fresh sanitized traces and results in the new directory. Existing folders are never overwritten. The rerun processes the 50 targets only. Model aliases, scheduling and provider defaults can change.

The recorded calls were made on 16 December 2026 UTC as part of a larger experiment. This release extracts only the 150 non-BRINK calls, each successful on the first attempt. The original run randomized scheduling with seed 20261216. GPT and Gemini used temperature zero and 350 output tokens. Haiku used its default temperature and 2048 output tokens. Immutable hosted revisions, hardware and sampling seeds were unavailable. Costs in the summary cover these 150 responses only.

Keep the [original data notice](https://github.com/SDM-TIB/MedAgents/blob/3d819a17a2ccc08c0c279dc9eb94ed23b42a5e14/LICENSE-DATA) with the benchmark. Research use only.
