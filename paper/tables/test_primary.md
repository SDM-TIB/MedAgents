### Locked test: answer correctness

Correctness per question: all required reference criteria met on an answerable question, or a genuine abstention on a gap question. Aborts, format failures and missing answers stay in the denominator.

| System | Questions | Families | Correct (%) | 95% CI | Correct (count) | Answerable only (%) | 95% CI (answerable) | Correct abstentions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B / S0 closed book | 114 | 9 | 57.9 | [48.7, 70.6]§ | 66 | 57.4 | [43.8, 70.0]§ | 12/20 (60.0%) |
| Qwen4-35B-A3B / S1 text | 114 | 9 | 94.7 | [89.1, 100.0]§ | 108 | 93.6 | [85.7, 97.7]§ | 20/20 (100.0%) |
| Qwen4-35B-A3B / S2 text and image | 114 | 9 | 99.1 | [98.6, 100.0]§ | 113 | 98.9 | [98.5, 100.0]§ | 20/20 (100.0%) |
| Qwen4-35B-A3B / S3 agent | 114 | 9 | 92.1 | [89.1, 97.4]§ | 105 | 91.5 | [86.7, 98.1]§ | 19/20 (95.0%) |
| Qwen4-35B-A3B / S3 agent without images | 114 | 9 | 92.1 | [81.0, 97.1]§ | 105 | 90.4 | [73.7, 94.7]§ | 20/20 (100.0%) |
| Qwen4-35B-A3B / Rewrite without skill | 114 | 9 | 88.6 | [85.4, 96.4]§ | 101 | 87.2 | [83.7, 95.7]§ | 19/20 (95.0%) |
| Qwen4-35B-A3B / Rewrite with skill | 114 | 9 | 88.6 | [84.2, 97.4]§ | 101 | 87.2 | [83.1, 98.1]§ | 19/20 (95.0%) |
| Astra High / S0 closed book | 114 | 9 | 76.3 | [38.7, 91.3]§ | 87 | 90.4 | [72.2, 94.9]§ | 2/20 (10.0%) |
| Astra High / S1 text | 114 | 9 | 95.6 | [91.2, 100.0]§ | 109 | 94.7 | [88.5, 98.1]§ | 20/20 (100.0%) |
| Astra High / S2 text and image | 114 | 9 | 99.1 | [98.6, 100.0]§ | 113 | 98.9 | [98.5, 100.0]§ | 20/20 (100.0%) |
| Astra High / S3 agent | 114 | 9 | 99.1 | [94.1, 100.0]§ | 113 | 98.9 | [90.9, 100.0]§ | 20/20 (100.0%) |
| Astra High / S3 agent without images | 114 | 9 | 95.6 | [91.2, 100.0]§ | 109 | 94.7 | [88.5, 98.1]§ | 20/20 (100.0%) |
| Astra High / Rewrite without skill | 114 | 9 | 99.1 | [94.1, 100.0]§ | 113 | 98.9 | [90.9, 100.0]§ | 20/20 (100.0%) |
| Astra High / Rewrite with skill | 114 | 9 | 99.1 | [94.1, 100.0]§ | 113 | 98.9 | [90.9, 100.0]§ | 20/20 (100.0%) |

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
- Intervals are 95% percentile intervals from 10,000 resamples of whole document families (seed 20261213).
- § Descriptive interval only: fewer than 20 document families or a degenerate bootstrap.
