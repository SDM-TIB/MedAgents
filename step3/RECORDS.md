# Step 3 · Study records

Every experiment of step 3 has its stored study runs next to its code, in `records/<run id>/`. The files are copies of the original run folders. Nothing was recomputed and no model was called.

## Model screen on the development set (slides 29–34)

Folder `s1_model_selection/records/`. Three open-weight models, each as stage 3 agent in its native harness, on the 102 development questions with the frozen search. `study-design-screen/` holds the registered design and the reservation of each arm before generation and scoring.

| Arm | Split | Answering run (here) | Judge run with raw judgments | Score run (P5 v2, reported) |
|---|---|---|---|---|
| Qwen4-35B-A3B · agent | dev | `cc-d23f8e348150-screen-qwen4` | `eval-score-20261214T034254Z-2a2db1da49` | `eval-score-20261214T123528Z-1b8bdd1d27` |
| Inkling 2 Mini · agent | dev | `cc-d23f8e348150-screen-inkling2` | `eval-score-20261214T034254Z-f36e6c9037` | `eval-score-20261214T123529Z-d1e3e946ab` |
| LFM3-VL-2B · agent | dev | `cc-d23f8e348150-screen-lfm3` | `eval-score-20261214T034254Z-64c1abf201` | `eval-score-20261214T123529Z-243e0d8724` |

## Runtime comparison on development questions (slides 35–39)

Folder `s5_runtime/records/`. The roster `dev.jsonl` omits the patient wording of FIG-0074 after a figure-path error was identified. The expert wording remains. Apply this subset to all three screen arms for slide 34 and use Qwen as the paired baseline. The original 102-question records and selection are unchanged.

| Arm | Generation | Scoring |
|---|---|---|
| 3A | Qwen screen above | Archived P5 v2 scores in `s5_runtime/records/` |
| 3B | `20261216T003204Z-3b-openrouter-dev-2f4b05cc26` | `20261216T003849Z-3b-content-dev-1ed3371501` |

The 3B run used an NVIDIA RTX 6000D for retrieval (driver 610.57.04, 85,651 MiB reported). The retrieval journal contains 285 requests including two warm-ups. The allocation lasted 533 seconds. The hardware serving Qwen inference was not reported.

The 3B generation includes the responses, timing and nested traces. Scoring includes the stored judgments and replay. The 3B index lists private files by digest. No protected inputs are needed in Git.

## Stages 0 to 2 on the locked test set

Folder `s2_answer_stages/records/`. 114 test questions per arm (94 answerable, 20 gap). `study-design-test/` holds the registered test design: 14 arms, 11 paired comparisons, and the reservation record of each generation, score and comparison.

| Arm | Split | Answering run (here) | Judge run with raw judgments | Score run (P5 v2, reported) |
|---|---|---|---|---|
| Qwen4-35B-A3B · stage 0, no sources | test | `cc-d23f8e348150-test-open_s0` | `eval-score-20261214T054908Z-50a55a44ea` | `eval-score-20261214T123529Z-e08bb278ac` |
| Qwen4-35B-A3B · stage 1, text RAG | test | `cc-d23f8e348150-test-open_s1` | `eval-score-20261214T053954Z-52690ff295` | `eval-score-20261214T123529Z-5a02c31cd3` |
| Qwen4-35B-A3B · stage 2, multimodal RAG | test | `cc-d23f8e348150-test-open_s2` | `eval-score-20261214T053954Z-9f7e967c25` | `eval-score-20261214T123529Z-0c5e3dd644` |
| GPT-6.3 Astra (high) · stage 0, no sources | test | `cc-d23f8e348150-test-astra_s0` | `eval-score-20261214T054918Z-40b620d390` | `eval-score-20261214T123530Z-b7f84afc00` |
| GPT-6.3 Astra (high) · stage 1, text RAG | test | `cc-d23f8e348150-test-astra_s1` | `eval-score-20261214T054824Z-ebceff0e6a` | `eval-score-20261214T123530Z-64762a737a` |
| GPT-6.3 Astra (high) · stage 2, multimodal RAG | test | `cc-d23f8e348150-test-astra_s2` | `eval-score-20261214T054843Z-1e517b095d` | `eval-score-20261214T123530Z-6406a413b3` |

## Research agent with and without images on the locked test set

Folder `s3_agent_loop/records/`.

| Arm | Split | Answering run (here) | Judge run with raw judgments | Score run (P5 v2, reported) |
|---|---|---|---|---|
| Qwen4-35B-A3B · stage 3, research agent | test | `cc-d23f8e348150-test-open_s3` | `eval-score-20261214T054026Z-6e717f24b4` | `eval-score-20261214T123529Z-4a1b836ac8` |
| Qwen4-35B-A3B · stage 3 without images | test | `cc-d23f8e348150-test-open_no_image` | `eval-score-20261214T053954Z-39872e6d2e` | `eval-score-20261214T123530Z-f53d9e4126` |
| GPT-6.3 Astra (high) · stage 3, research agent | test | `cc-d23f8e348150-test-astra_s3` | `eval-score-20261214T054721Z-2e20c61487` | `eval-score-20261214T123530Z-c2147c90b0` |
| GPT-6.3 Astra (high) · stage 3 without images | test | `cc-d23f8e348150-test-astra_no_image` | `eval-score-20261214T054731Z-dfafdbf807` | `eval-score-20261214T123531Z-d5dd285768` |

## Files

Each answering run folder holds:

| File | Content |
|---|---|
| `manifest.json` | Input trace of the run: stage, model file and revision, budget, seed, digests of the question file, corpus, frozen search, prompts and skills, harness versions, counts, runtime |
| `responses.jsonl` | Result trace, one line per question: status, parsed claims with cited pages, raw model output, tool and search counts, latency |
| `traces/<question_id>.jsonl` | Full event trace per question: the prompt as sent, every tool call with arguments, every observation (search hits, page text, delivered images by digest), budget events, the final answer |

Historical score IDs refer to the study archive. The Step 3B baseline is retained in `step3/s5_runtime/records/`. The current Step 5 covers only the repeated test.

The rewrite arms (without and with skill) start from the stage 3 answers of the same model. They are in `step4/s2_skill_comparison/records/`.

## Protected content

The answering runs contain guideline page text (in observations) and, on the test split, the locked test questions. They are kept locally and are excluded from Git by the generated `records/.gitignore`. `records/INDEX.tsv` lists every file with role, size, SHA-256 and its path in the study archive. Do not publish the local files without rights clearance.

## What is not in this folder

| Item | Why | Where |
|---|---|---|
| `work/` folders of the runs (page images and crops delivered to the model, sandbox files) | Protected images, size (about 0.5 GB per agent run) | study archive, same run folder |
| The development matrix of 14 arms (`cc-d23f8e348150-dev-*`) | Not part of the reported results: only the model screen (dev) and the locked test run are reported under P5 v2 | study archive `runs/` |
| The P6 refinement runs (`*-refine-*`) | Development work that was not completed | study archive `runs/` |
