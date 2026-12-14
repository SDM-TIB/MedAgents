### Development model screen: evaluation checks

Decision uses all questions. Gap answers use all gaps. Content (reference criteria met) and audience checks use answerable questions, split by reader for audience success. A check that was not passed, not applicable to the response or not assessed counts as not passed.

| System | Correct decision | Gap answers | Unnecessary abstentions | Content | Audience (expert) | Audience (patient) |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | 98/102 (96.1%) | 0/20 (0.0%) | 0/82 (0.0%) | 75/82 (91.5%) | 39/41 (95.1%) | 37/41 (90.2%) |
| Inkling 2 Mini | 86/102 (84.3%) | 0/20 (0.0%) | 0/82 (0.0%) | 75/82 (91.5%) | 38/41 (92.7%) | 29/41 (70.7%) |
| LFM3-VL-2B | 66/102 (64.7%) | 8/20 (40.0%) | 9/82 (11.0%) | 24/82 (29.3%) | 23/41 (56.1%) | 18/41 (43.9%) |

- Development set. These questions were used for selection, so the results are exploratory.
- Automated judgments. Independent human calibration is pending. Not for clinical use.
- P5 v2 scoring: correctness checks reference criteria on answerable questions and genuine abstention on gaps (without evidence_pass, strict or the faulty factual-error flag).
