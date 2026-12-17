# S1 · Model selection (slides 29–34)

Three open-weights candidates and one fixed frontier reference. Each file pins the model revision, the native harness, the endpoint and the sampling settings; its SHA-256 is written to every run manifest.

| File | Model | Harness | Role |
|---|---|---|---|
| `qwen4.yaml` | Qwen4-35B-A3B | Qwen-Agent | open candidate 1 |
| `inkling2.yaml` | Inkling 2 Mini | Codex SDK | open candidate 2 |
| `lfm3.yaml` | LFM3-VL-2B | Pi | open candidate 3 |
| `astra.yaml` | GPT-6.3 Astra, reasoning effort high | Codex CLI | fixed reference, not a candidate |

`screen_dev.py` runs the development screen (protocol [P3-selection](../../../protocols/P3-selection.md)):

1. `run`: stage 3 with images and without skills for each candidate, on the development questions, same search, budget and seed.
2. `seal`: binds the three complete response files, the protocol locks, the frozen search and the commit before any scoring. One seal per benchmark lock.
3. `select`: reads the three archived development score runs, applies the rule once and writes `SELECTED.yaml`.

Rule (`RULE` in `screen_dev.py`): highest pooled success on the development split over both audiences, gap questions included. Ties: fewer technical failures (abort, error, format, missing, duplicate), then the fixed order `qwen4`, `inkling2`, `lfm3`. Unresolved judgments stay in the denominator; the record also reports the optimistic bound and whether the ranking is invariant to them.

`SELECTED.yaml` is the study's record: `qwen4`. It was written under the original P5 measure and is kept byte-identical; see the Step 3 README for the P5 v2 numbers.

## Study records

The stored study runs of this experiment are in `records/`. See [`../RECORDS.md`](../RECORDS.md) for what each file holds.
