### Locked test: evaluation checks

Decision uses all questions. Gap answers use all gaps. Content (reference criteria met) and audience checks use answerable questions, split by reader for audience success. A check that was not passed, not applicable to the response or not assessed counts as not passed.

| System | Correct decision | Gap answers | Unnecessary abstentions | Content | Audience (expert) | Audience (patient) |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B / S0 closed book | 79/114 (69.3%) | 8/20 (40.0%) | 27/94 (28.7%) | 54/94 (57.4%) | 30/47 (63.8%) | 37/47 (78.7%) |
| Qwen4-35B-A3B / S1 text | 112/114 (98.2%) | 0/20 (0.0%) | 0/94 (0.0%) | 88/94 (93.6%) | 47/47 (100.0%) | 40/47 (85.1%) |
| Qwen4-35B-A3B / S2 text and image | 114/114 (100.0%) | 0/20 (0.0%) | 0/94 (0.0%) | 93/94 (98.9%) | 47/47 (100.0%) | 44/47 (93.6%) |
| Qwen4-35B-A3B / S3 agent | 107/114 (93.9%) | 1/20 (5.0%) | 0/94 (0.0%) | 86/94 (91.5%) | 44/47 (93.6%) | 43/47 (91.5%) |
| Qwen4-35B-A3B / S3 agent without images | 111/114 (97.4%) | 0/20 (0.0%) | 0/94 (0.0%) | 85/94 (90.4%) | 47/47 (100.0%) | 42/47 (89.4%) |
| Qwen4-35B-A3B / Rewrite without skill | 103/114 (90.4%) | 1/20 (5.0%) | 0/94 (0.0%) | 82/94 (87.2%) | 42/47 (89.4%) | 42/47 (89.4%) |
| Qwen4-35B-A3B / Rewrite with skill | 103/114 (90.4%) | 1/20 (5.0%) | 0/94 (0.0%) | 82/94 (87.2%) | 41/47 (87.2%) | 43/47 (91.5%) |
| Astra High / S0 closed book | 94/114 (82.5%) | 18/20 (90.0%) | 2/94 (2.1%) | 85/94 (90.4%) | 46/47 (97.9%) | 46/47 (97.9%) |
| Astra High / S1 text | 113/114 (99.1%) | 0/20 (0.0%) | 1/94 (1.1%) | 89/94 (94.7%) | 47/47 (100.0%) | 46/47 (97.9%) |
| Astra High / S2 text and image | 114/114 (100.0%) | 0/20 (0.0%) | 0/94 (0.0%) | 93/94 (98.9%) | 47/47 (100.0%) | 47/47 (100.0%) |
| Astra High / S3 agent | 114/114 (100.0%) | 0/20 (0.0%) | 0/94 (0.0%) | 93/94 (98.9%) | 47/47 (100.0%) | 47/47 (100.0%) |
| Astra High / S3 agent without images | 112/114 (98.2%) | 0/20 (0.0%) | 2/94 (2.1%) | 89/94 (94.7%) | 46/47 (97.9%) | 46/47 (97.9%) |
| Astra High / Rewrite without skill | 114/114 (100.0%) | 0/20 (0.0%) | 0/94 (0.0%) | 93/94 (98.9%) | 47/47 (100.0%) | 47/47 (100.0%) |
| Astra High / Rewrite with skill | 114/114 (100.0%) | 0/20 (0.0%) | 0/94 (0.0%) | 93/94 (98.9%) | 47/47 (100.0%) | 47/47 (100.0%) |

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
