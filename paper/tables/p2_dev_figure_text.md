### Supplementary BM25 channel over figure lettering (development, descriptive)

A separate descriptive analysis. Lettering read from figure crops is searched with BM25 and compared with the frozen search (late_image). This channel is not part of the frozen search, was not used for selection and its text is never shown as evidence.

| Method | Targets | Questions | Families | Recall@10 (%) | All pages in top 10 (%) | MRR | Δ Recall@10 vs frozen (pp) | 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| editor | all | 82 | 8 | 3.7 | 3.7 | 0.028 | -89.0 | [-95.5, -75.0] |
| editor | text | 78 | 8 | 3.8 | 3.8 | 0.029 | -89.7 | [-98.0, -75.0] |
| editor | figure | 16 | 5 | 18.8 | 18.8 | 0.142 | -75.0 | [-92.9, -41.7] |
| lettering | all | 82 | 8 | 15.9 | 15.9 | 0.118 | -76.8 | [-84.7, -63.3] |
| lettering | text | 78 | 8 | 12.8 | 12.8 | 0.103 | -80.8 | [-88.9, -64.0] |
| lettering | figure | 16 | 5 | 81.2 | 81.2 | 0.602 | -12.5 | [-31.2, 0.0] |
| frozen+editor | all | 82 | 8 | 41.5 | 40.2 | 0.134 | -51.2 | [-65.7, -38.4] |
| frozen+editor | text | 78 | 8 | 42.3 | 41.0 | 0.137 | -51.3 | [-65.7, -37.0] |
| frozen+editor | figure | 16 | 5 | 56.2 | 56.2 | 0.320 | -37.5 | [-64.3, -20.0] |
| frozen+lettering | all | 82 | 8 | 28.7 | 26.8 | 0.226 | -64.0 | [-68.9, -54.2] |
| frozen+lettering | text | 78 | 8 | 25.0 | 23.1 | 0.209 | -68.6 | [-79.2, -54.2] |
| frozen+lettering | figure | 16 | 5 | 100.0 | 100.0 | 0.796 | +6.2 | [0.0, +13.6] |

- Development questions only. Recall counts distinct required page images among the first ten distinct images. Intervals are 95% percentile intervals over document families and are conditional on development selection.
- Development set. These questions were used for selection, so the results are exploratory.
- No tuning or promotion followed from these secondary results.
