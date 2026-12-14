### Development model screen: answer correctness

Correctness per question: all required reference criteria met on an answerable question, or a genuine abstention on a gap question. Aborts, format failures and missing answers stay in the denominator.

| System | Questions | Families | Correct (%) | 95% CI | Correct (count) | Answerable only (%) | 95% CI (answerable) | Correct abstentions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | 102 | 9 | 93.1 | [87.9, 97.1]§ | 95 | 91.5 | [84.3, 95.9]§ | 20/20 (100.0%) |
| Inkling 2 Mini | 102 | 9 | 82.4 | [71.7, 91.7]§ | 84 | 91.5 | [84.8, 100.0]§ | 9/20 (45.0%) |
| LFM3-VL-2B | 102 | 9 | 32.4 | [25.0, 38.3]§ | 33 | 29.3 | [19.6, 35.4]§ | 9/20 (45.0%) |

- Development set. These questions were used for selection, so the results are exploratory.
- Automated judgments. Independent human calibration is pending. Not for clinical use.
- P5 v2 scoring: correctness checks reference criteria on answerable questions and genuine abstention on gaps (without evidence_pass, strict or the faulty factual-error flag).
- Intervals are 95% percentile intervals from 10,000 resamples of whole document families (seed 20261213).
- § Descriptive interval only: fewer than 20 document families or a degenerate bootstrap.
