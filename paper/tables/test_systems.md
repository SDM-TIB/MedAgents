### Locked test: systems and runs

Each arm with the generator, harness and stage recorded by its answering run, and the run folders that hold its raw results.

| System | Generator | Harness | Stage | Images | Skills | Judge | Answering run | Score run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B / S0 closed book | qwen4 | qwen_agent | s0 | true | off | gemma-openrouter | cc-d23f8e348150-test-open_s0 | eval-score-20261214T123529Z-e08bb278ac |
| Qwen4-35B-A3B / S1 text | qwen4 | qwen_agent | s1 | true | off | gemma-openrouter | cc-d23f8e348150-test-open_s1 | eval-score-20261214T123529Z-5a02c31cd3 |
| Qwen4-35B-A3B / S2 text and image | qwen4 | qwen_agent | s2 | true | off | gemma-openrouter | cc-d23f8e348150-test-open_s2 | eval-score-20261214T123529Z-0c5e3dd644 |
| Qwen4-35B-A3B / S3 agent | qwen4 | qwen_agent | s3 | true | off | gemma-openrouter | cc-d23f8e348150-test-open_s3 | eval-score-20261214T123529Z-4a1b836ac8 |
| Qwen4-35B-A3B / S3 agent without images | qwen4 | qwen_agent | s3 | false | off | gemma-openrouter | cc-d23f8e348150-test-open_no_image | eval-score-20261214T123530Z-f53d9e4126 |
| Qwen4-35B-A3B / Rewrite without skill | qwen4 | qwen_agent | render | true | off | gemma-openrouter | cc-d23f8e348150-test-open_without | eval-score-20261214T123530Z-31fac118ec |
| Qwen4-35B-A3B / Rewrite with skill | qwen4 | qwen_agent | render | true | auto | gemma-openrouter | cc-d23f8e348150-test-open_with | eval-score-20261214T123530Z-4c1752e8cc |
| Astra High / S0 closed book | astra | codex_cli | s0 | true | off | gemma-openrouter | cc-d23f8e348150-test-astra_s0 | eval-score-20261214T123530Z-b7f84afc00 |
| Astra High / S1 text | astra | codex_cli | s1 | true | off | gemma-openrouter | cc-d23f8e348150-test-astra_s1 | eval-score-20261214T123530Z-64762a737a |
| Astra High / S2 text and image | astra | codex_cli | s2 | true | off | gemma-openrouter | cc-d23f8e348150-test-astra_s2 | eval-score-20261214T123530Z-6406a413b3 |
| Astra High / S3 agent | astra | codex_cli | s3 | true | off | gemma-openrouter | cc-d23f8e348150-test-astra_s3 | eval-score-20261214T123530Z-c2147c90b0 |
| Astra High / S3 agent without images | astra | codex_cli | s3 | false | off | gemma-openrouter | cc-d23f8e348150-test-astra_no_image | eval-score-20261214T123531Z-d5dd285768 |
| Astra High / Rewrite without skill | astra | codex_cli | render | true | off | gemma-openrouter | cc-d23f8e348150-test-astra_without | eval-score-20261214T123531Z-7f0914ff10 |
| Astra High / Rewrite with skill | astra | codex_cli | render | true | auto | gemma-openrouter | cc-d23f8e348150-test-astra_with | eval-score-20261214T123531Z-634c0e2c44 |

- Locked test set, one registered run per arm. No system was selected or tuned on these questions.
- Automated judgments. Independent human calibration is pending. Not for clinical use.
- P5 v2 scoring: correctness checks reference criteria on answerable questions and genuine abstention on gaps (without evidence_pass, strict or the faulty factual-error flag).
- Qwen4-35B-A3B / S0 closed book: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / S1 text: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / S2 text and image: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / S3 agent: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / S3 agent without images: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / Rewrite without skill: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / Rewrite with skill: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / S0 closed book: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / S1 text: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / S2 text and image: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / S3 agent: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / S3 agent without images: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / Rewrite without skill: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / Rewrite with skill: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / S1 minus S0: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / S2 minus S1: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / S3 minus S2: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / S3 with minus without images: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Qwen4-35B-A3B / Rewrite with minus without skill: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / S1 minus S0: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / S2 minus S1: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / S3 minus S2: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / S3 with minus without images: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High / Rewrite with minus without skill: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
- Astra High minus selected S3: 3 further recorded test run(s) are not reported (Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md); Superseded intermediate P5-v2 offline rescore run recorded before clean verified build).
