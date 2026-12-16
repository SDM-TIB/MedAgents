# Step 4 · Study records

The skill experiment has its stored study runs in `s2_skill_comparison/records/<run id>/`. The files are copies of the original run folders. Nothing was recomputed and no model was called.

## Experiment 4A · Slide 40

The selection experiment ran on 101 development questions without a retrieval GPU. The restricted manifest records input hashes, configuration, duration and completion. No source commit was recorded for this run. The private journal contains requests, tool calls and file digests for offline replay.

## Historical rewrite without and with skill on the locked test set

Both arms rewrite the stage 3 answer of the same model for the audience of the question. The arm with skill may load `writing-for-experts` or `writing-for-patients`. 114 test questions per arm.

| Arm | Split | Answering run (here) | Judge run with raw judgments | Score run (P5 v2, reported) |
|---|---|---|---|---|
| Qwen4-35B-A3B · rewrite without skill | test | `cc-d23f8e348150-test-open_without` | `eval-score-20261214T054605Z-67fa4e70bd` | `eval-score-20261214T123530Z-31fac118ec` |
| Qwen4-35B-A3B · rewrite with skill | test | `cc-d23f8e348150-test-open_with` | `eval-score-20261214T054137Z-550a4dc961` | `eval-score-20261214T123530Z-4c1752e8cc` |
| GPT-6.3 Astra (high) · rewrite without skill | test | `cc-d23f8e348150-test-astra_without` | `eval-score-20261214T054617Z-040b25d547` | `eval-score-20261214T123531Z-7f0914ff10` |
| GPT-6.3 Astra (high) · rewrite with skill | test | `cc-d23f8e348150-test-astra_with` | `eval-score-20261214T054617Z-c87dcff5c3` | `eval-score-20261214T123531Z-634c0e2c44` |

Paired comparison with the blinded preference judgment:

| Comparison | Judge run with raw preference judgments | Comparison run (P5 v2, reported) |
|---|---|---|
| Qwen4-35B-A3B · with minus without skill | `eval-compare-20261214T055153Z-71b931fae5` | `eval-compare-20261214T123531Z-21a5e36272` |
| GPT-6.3 Astra (high) · with minus without skill | `eval-compare-20261214T055012Z-f9c8b49841` | `eval-compare-20261214T123532Z-a92fda57fc` |

## Files

Each answering run folder holds:

| File | Content |
|---|---|
| `manifest.json` | Input trace of the run: stage, model file and revision, budget, seed, digests of the question file, corpus, frozen search, prompts and skills, harness versions, counts, runtime |
| `responses.jsonl` | Result trace, one line per question: status, parsed claims with cited pages, raw model output, tool and search counts, latency |
| `traces/<question_id>.jsonl` | Full event trace per question: the prompt as sent, every tool call with arguments, every observation (search hits, page text, delivered images by digest), budget events, the final answer |

Historical score IDs refer to the study archive. The Step 3B baseline is retained in `step3/s5_runtime/records/`. The current Step 5 covers only the repeated test.

Each comparison run holds `deltas.jsonl` (per question: correct in both arms, difference), `preferences.jsonl` (per answerable pair: which rewrite the judge preferred, the randomised A/B order, the reason, the skill routing) and `summary.json` (Δ correct with interval, preference for the skill, wins/ties/losses, correct skill choice, noninferiority verdict). The judge run also holds `raw.jsonl` with every judge request digest and reply.

The two skill texts are in `s1_skills/writing-for-experts/SKILL.md` and `s1_skills/writing-for-patients/SKILL.md`.

## Protected content

The answering runs contain guideline page text (in observations) and, on the test split, the locked test questions. They are kept locally and are excluded from Git by the generated `records/.gitignore`. `records/INDEX.tsv` lists every file with role, size, SHA-256 and its path in the study archive. Do not publish the local files without rights clearance.

## What is not in this folder

| Item | Why | Where |
|---|---|---|
| `work/` folders of the runs (page images and crops delivered to the model, sandbox files) | Protected images, size (about 0.5 GB per agent run) | study archive, same run folder |
| The development matrix of 14 arms (`cc-d23f8e348150-dev-*`) | Not part of the reported results: only the model screen (dev) and the locked test run are reported under P5 v2 | study archive `runs/` |
| The P6 refinement runs (`*-refine-*`) | Development work that was not completed | study archive `runs/` |
