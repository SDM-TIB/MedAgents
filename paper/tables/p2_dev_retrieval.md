### Retrieval on development questions

All isolated channels and the prespecified fusions, measured without an answer model. The difference compares Recall@10 on all targets with the best single channel.

| Method | Role | Questions | Families | Recall@1 (%) | Recall@3 (%) | Recall@10 (%) | MRR | All pages in top 10 (%) | Recall@10 text/table (%) | Recall@10 figure (%) | Δ Recall@10 (pp) | 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25_caption |  | 82 | 8 | 8.5 | 11.0 | 13.4 | 0.101 | 12.2 | 12.8 | 62.5 | -79.3 | [-85.7, -66.7] |
| bm25_chunk |  | 82 | 8 | 20.1 | 52.4 | 70.7 | 0.413 | 69.5 | 71.8 | 56.2 | -22.0 | [-45.2, -12.1] |
| bm25_context |  | 82 | 8 | 24.4 | 59.8 | 74.4 | 0.452 | 73.2 | 75.6 | 68.8 | -18.3 | [-40.0, -9.9] |
| bm25_en_caption |  | 82 | 8 | 8.5 | 11.0 | 12.2 | 0.103 | 11.0 | 11.5 | 56.2 | -80.5 | [-86.4, -70.5] |
| bm25_en_chunk |  | 82 | 8 | 21.3 | 52.4 | 71.3 | 0.431 | 69.5 | 72.4 | 56.2 | -21.3 | [-40.5, -11.5] |
| bm25_en_page |  | 82 | 8 | 28.0 | 53.7 | 68.3 | 0.459 | 65.9 | 69.2 | 56.2 | -24.4 | [-40.3, -12.5] |
| bm25_page |  | 82 | 8 | 24.4 | 52.4 | 68.3 | 0.421 | 67.1 | 69.2 | 56.2 | -24.4 | [-45.0, -12.9] |
| dense_caption |  | 82 | 8 | 11.0 | 13.4 | 14.6 | 0.130 | 13.4 | 12.8 | 68.8 | -78.0 | [-85.4, -68.2] |
| dense_chunk |  | 82 | 8 | 22.6 | 53.0 | 81.7 | 0.463 | 78.0 | 83.3 | 81.2 | -11.0 | [-18.8, -6.4] |
| dense_context |  | 82 | 8 | 20.7 | 53.0 | 75.0 | 0.425 | 69.5 | 76.3 | 68.8 | -17.7 | [-32.7, -8.8] |
| dense_crop |  | 82 | 8 | 13.4 | 18.3 | 20.7 | 0.166 | 19.5 | 16.7 | 100.0 | -72.0 | [-81.8, -57.7] |
| dense_image |  | 82 | 8 | 26.8 | 54.9 | 79.3 | 0.472 | 78.0 | 80.8 | 81.2 | -13.4 | [-21.4, -6.2] |
| dense_page |  | 82 | 8 | 25.0 | 50.0 | 77.4 | 0.450 | 72.0 | 78.8 | 75.0 | -15.2 | [-25.8, -5.2] |
| late_caption |  | 82 | 8 | 13.4 | 15.2 | 17.1 | 0.151 | 15.9 | 14.1 | 81.2 | -75.6 | [-83.8, -64.5] |
| late_chunk |  | 82 | 8 | 38.4 | 79.3 | 89.6 | 0.644 | 85.4 | 91.7 | 87.5 | -3.0 | [-9.6, +1.6] |
| late_context |  | 82 | 8 | 30.5 | 70.1 | 90.2 | 0.576 | 86.6 | 92.3 | 87.5 | -2.4 | [-9.1, +2.6] |
| late_crop |  | 82 | 8 | 13.4 | 18.3 | 20.1 | 0.162 | 19.5 | 16.0 | 100.0 | -72.6 | [-81.9, -58.3] |
| late_image | frozen search, best single channel | 82 | 8 | 40.2 | 76.2 | 92.7 | 0.641 | 90.2 | 93.6 | 93.8 | 0.0 | [0.0, 0.0] |
| late_page |  | 82 | 8 | 36.0 | 73.8 | 92.1 | 0.592 | 89.0 | 94.2 | 87.5 | -0.6 | [-5.4, +3.4] |
| rrf+bm25_context+dense_crop+late_page |  | 82 | 8 | 14.6 | 44.5 | 80.5 | 0.345 | 79.3 | 82.1 | 87.5 | -12.2 | [-28.3, -6.4] |
| rrf+bm25_context+late_page |  | 82 | 8 | 37.8 | 70.7 | 84.8 | 0.578 | 81.7 | 86.5 | 87.5 | -7.9 | [-21.4, -3.8] |
| rrf+dense_crop+late_page |  | 82 | 8 | 12.2 | 18.3 | 22.0 | 0.203 | 20.7 | 17.9 | 100.0 | -70.7 | [-81.1, -57.1] |

- Development questions only. Recall counts distinct required page images among the first ten distinct images. Intervals are 95% percentile intervals over document families and are conditional on development selection.
- Development set. These questions were used for selection, so the results are exploratory.
- The frozen search is the only one used by all answer stages.
