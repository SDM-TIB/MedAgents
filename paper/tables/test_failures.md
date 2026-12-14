### Locked test: failures and latency

Questions that ended without a usable answer, by cause. All of them remain in every denominator. Latency is the observed time per question of the answering system.

| System | Aborts | Format | Other errors | Missing or duplicate | Protocol or identity | Invalid abstention | Questions with judge errors | Unattributable rows | Median latency (s) | 95th percentile (s) | Timed questions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B / S0 closed book | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 21.2 | 59.6 | 114 |
| Qwen4-35B-A3B / S1 text | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 10.2 | 21.6 | 114 |
| Qwen4-35B-A3B / S2 text and image | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10.3 | 20.0 | 114 |
| Qwen4-35B-A3B / S3 agent | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 58.2 | 214.6 | 114 |
| Qwen4-35B-A3B / S3 agent without images | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 58.8 | 200.1 | 114 |
| Qwen4-35B-A3B / Rewrite without skill | 0 | 1 | 9 | 0 | 0 | 0 | 0 | 0 | 7.0 | 13.4 | 114 |
| Qwen4-35B-A3B / Rewrite with skill | 0 | 1 | 9 | 0 | 0 | 0 | 0 | 0 | 6.8 | 17.0 | 114 |
| Astra High / S0 closed book | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14.9 | 38.3 | 114 |
| Astra High / S1 text | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10.3 | 32.4 | 114 |
| Astra High / S2 text and image | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11.9 | 32.9 | 114 |
| Astra High / S3 agent | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 44.8 | 110.3 | 114 |
| Astra High / S3 agent without images | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 41.9 | 107.2 | 114 |
| Astra High / Rewrite without skill | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7.6 | 36.9 | 114 |
| Astra High / Rewrite with skill | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 16.1 | 43.3 | 114 |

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
