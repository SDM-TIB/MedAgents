### Development model screen: failures and latency

Questions that ended without a usable answer, by cause. All of them remain in every denominator. Latency is the observed time per question of the answering system.

| System | Aborts | Format | Other errors | Missing or duplicate | Protocol or identity | Invalid abstention | Questions with judge errors | Unattributable rows | Median latency (s) | 95th percentile (s) | Timed questions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 58.7 | 175.5 | 102 |
| Inkling 2 Mini | 0 | 4 | 0 | 0 | 12 | 0 | 0 | 0 | 54.3 | 208.3 | 102 |
| LFM3-VL-2B | 0 | 19 | 0 | 0 | 0 | 0 | 0 | 0 | 21.6 | 25.2 | 102 |

- Development set. These questions were used for selection, so the results are exploratory.
- Automated judgments. Independent human calibration is pending. Not for clinical use.
- P5 v2 scoring: correctness checks reference criteria on answerable questions and genuine abstention on gaps (without evidence_pass, strict or the faulty factual-error flag).
