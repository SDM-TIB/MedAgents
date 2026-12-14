### Locked test: paired differences

Candidate minus baseline in answer correctness, in percentage points, matched per question. Improved and worsened count the questions whose outcome changed.

| Comparison | Baseline | Candidate | Questions | Families | Δ correct (pp) | 95% CI | Improved | Worsened | Δ answerable (pp) | 95% CI (answerable) | Δ gaps (pp) | 95% CI (gaps) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B / S1 minus S0 | Qwen4-35B-A3B / S0 closed book | Qwen4-35B-A3B / S1 text | 114 | 9 | +36.8 | [+21.1, +46.1]§ | 45 | 3 | +36.2 | [+22.7, +47.6]§ | +40.0 | [+20.0, +50.0]§ |
| Qwen4-35B-A3B / S2 minus S1 | Qwen4-35B-A3B / S1 text | Qwen4-35B-A3B / S2 text and image | 114 | 9 | +4.4 | [0.0, +10.9]§ | 5 | 0 | +5.3 | [+1.9, +14.3]§ | 0.0 | [0.0, 0.0]§ |
| Qwen4-35B-A3B / S3 minus S2 | Qwen4-35B-A3B / S2 text and image | Qwen4-35B-A3B / S3 agent | 114 | 9 | -7.0 | [-10.0, -2.6]§ | 1 | 9 | -7.4 | [-12.8, -1.9]§ | -5.0 | [-9.4, 0.0]§ |
| Qwen4-35B-A3B / S3 with minus without images | Qwen4-35B-A3B / S3 agent without images | Qwen4-35B-A3B / S3 agent | 114 | 9 | 0.0 | [-3.3, +11.9]§ | 7 | 7 | +1.1 | [-2.8, +16.7]§ | -5.0 | [-9.4, 0.0]§ |
| Qwen4-35B-A3B / Rewrite with minus without skill | Qwen4-35B-A3B / Rewrite without skill | Qwen4-35B-A3B / Rewrite with skill | 114 | 9 | 0.0 | [-1.4, +3.3]§ | 1 | 1 | 0.0 | [-1.5, +6.5]§ | 0.0 | [0.0, 0.0]§ |
| Astra High / S1 minus S0 | Astra High / S0 closed book | Astra High / S1 text | 114 | 9 | +19.3 | [+3.4, +57.1]§ | 24 | 2 | +4.3 | [+0.5, +18.4]§ | +90.0 | [+75.0, +100.0]§ |
| Astra High / S2 minus S1 | Astra High / S1 text | Astra High / S2 text and image | 114 | 9 | +3.5 | [0.0, +8.8]§ | 4 | 0 | +4.3 | [+1.9, +11.5]§ | 0.0 | [0.0, 0.0]§ |
| Astra High / S3 minus S2 | Astra High / S2 text and image | Astra High / S3 agent | 114 | 9 | 0.0 | [-5.9, +1.3]§ | 1 | 1 | 0.0 | [-9.1, +1.4]§ | 0.0 | [0.0, 0.0]§ |
| Astra High / S3 with minus without images | Astra High / S3 agent without images | Astra High / S3 agent | 114 | 9 | +3.5 | [0.0, +5.4]§ | 4 | 0 | +4.3 | [0.0, +6.2]§ | 0.0 | [0.0, 0.0]§ |
| Astra High / Rewrite with minus without skill | Astra High / Rewrite without skill | Astra High / Rewrite with skill | 114 | 9 | 0.0 | [0.0, 0.0]§ | 0 | 0 | 0.0 | [0.0, 0.0]§ | 0.0 | [0.0, 0.0]§ |
| Astra High minus selected S3 | Qwen4-35B-A3B / S3 agent | Astra High / S3 agent | 114 | 9 | +7.0 | [0.0, +9.2]§ | 8 | 0 | +7.4 | [0.0, +9.8]§ | +5.0 | [0.0, +9.4]§ |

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
