### Development model screen: systems and runs

Each arm with the generator, harness and stage recorded by its answering run, and the run folders that hold its raw results.

| System | Generator | Harness | Stage | Images | Skills | Judge | Answering run | Score run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | qwen4 | qwen_agent | s3 | true | off | gemma-openrouter | cc-d23f8e348150-screen-qwen4 | eval-score-20261214T123528Z-1b8bdd1d27 |
| Inkling 2 Mini | inkling2 | codex_sdk | s3 | true | off | gemma-openrouter | cc-d23f8e348150-screen-inkling2 | eval-score-20261214T123529Z-d1e3e946ab |
| LFM3-VL-2B | lfm3 | pi | s3 | true | off | gemma-openrouter | cc-d23f8e348150-screen-lfm3 | eval-score-20261214T123529Z-243e0d8724 |

- Development set. These questions were used for selection, so the results are exploratory.
- Automated judgments. Independent human calibration is pending. Not for clinical use.
- P5 v2 scoring: correctness checks reference criteria on answerable questions and genuine abstention on gaps (without evidence_pass, strict or the faulty factual-error flag).
