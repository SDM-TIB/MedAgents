### Exploratory concept retrieval

UMLS concept matching and equal reciprocal rank fusion with the frozen search. No concept channel was eligible for selection or used to answer questions.

| Method | Targets | Questions | Families | Recall@1 (%) | Recall@3 (%) | Recall@10 (%) | All pages in top 10 (%) | MRR | Δ Recall@10 vs frozen (pp) | 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | all | 82 | 8 | 40.2 | 76.2 | 92.7 | 90.2 | 0.641 | 0.0 | [0.0, 0.0] |
| frozen | text | 78 | 8 | 39.7 | 77.6 | 93.6 | 91.0 | 0.647 | 0.0 | [0.0, 0.0] |
| frozen | figure | 16 | 5 | 50.0 | 87.5 | 93.8 | 93.8 | 0.686 | 0.0 | [0.0, 0.0] |
| umls | all | 82 | 8 | 5.5 | 19.5 | 37.8 | 35.4 | 0.174 | -54.9 | [-73.9, -43.5] |
| umls | text | 78 | 8 | 5.8 | 20.5 | 37.2 | 34.6 | 0.179 | -56.4 | [-73.9, -45.7] |
| umls | figure | 16 | 5 | 6.2 | 12.5 | 31.2 | 31.2 | 0.128 | -62.5 | [-100.0, -31.8] |
| frozen+umls | all | 82 | 8 | 17.7 | 48.2 | 65.2 | 62.2 | 0.391 | -27.4 | [-47.1, -18.9] |
| frozen+umls | text | 78 | 8 | 18.6 | 49.4 | 66.0 | 62.8 | 0.401 | -27.6 | [-47.1, -18.4] |
| frozen+umls | figure | 16 | 5 | 25.0 | 43.8 | 68.8 | 68.8 | 0.393 | -25.0 | [-41.7, -14.3] |

- Development questions only. Recall counts distinct required page images among the first ten distinct images. Intervals are 95% percentile intervals over document families and are conditional on development selection.
- Development set. These questions were used for selection, so the results are exploratory.
- Differences are descriptive. All eligible misses count.
