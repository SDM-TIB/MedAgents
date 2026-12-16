# S2 · Answer stages

Each stage adds one component on the same frozen search. All stages share one command line, one output format and one budget.

| Module | Stage | Input to the model | Tools |
|---|---|---|---|
| `s0_closed.py` | 0 · no sources | question only | none |
| `s1_text_rag.py` | 1 · text RAG | one search with the question, OCR text of the top 10 pages | none |
| `s2_mm_rag.py` | 2 · multimodal RAG | as stage 1 plus the page images of the top 3 pages | none |
| `s3_agent.py` | 3 · research agent | question; the model searches and reads on its own | `search_corpus`, `read_page`, `bash` |
| `render.py` | rewrite for Step 4 | the frozen claims and cited pages of a finished stage 3 run | `bash` (to load a skill) |

- `prompts.py`: the verbatim prompts. `s0()`, `s1()`, `s2()`, `s3()` build the stage prompts from the shared blocks `READER`, `SOURCED_RULES`, `CLOSED_RULES` and `OUTPUT_FORMAT`; `parse_final()` and `strict_final()` read the answer (`status` answered or insufficient, claims with cited `page_id`s). Byte-identical to the study.
- `budget.yaml`: wall clock 900 s per question, 12 searches, top 10 pages per search, 10 text pages and 3 page images for stages 1 and 2, images at most 2000 px. No cap on model turns.
- `study_design.py`: the registered experiment. `matrix()` defines the arms and the paired comparisons: the screen (3 arms) and, for the selected open model and for Astra, stages 0–3, stage 3 without images, and the rewrite without and with skills (14 arms); comparisons S1−S0, S2−S1, S3−S2, with−without images, with−without skill per model, and Astra−selected on stage 3 (11). `register`, `admit` and `reserve` pin the design before generation and allow each arm exactly once; `scoring_plan` seals the original response files for the historical P5 analysis.

Stage 3 with `--images off` is the counter-check: the same agent, no page image reaches the model.

## Study records

The stored study runs of this experiment are in `records/`. See [`../RECORDS.md`](../RECORDS.md) for what each file holds.
