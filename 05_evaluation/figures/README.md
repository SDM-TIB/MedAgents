# Figure data

The [interactive audit](../../demo/audit/audit.html) renders the published indicators locally. Open it directly in a browser. Use the [reproduction guide](../../docs/reproduce.md) to regenerate the inputs.

* The [case indicators](../../demo/audit/BRINK-3017.csv) and [class indicators](../../demo/audit/classes.csv) are recounted by the release command. Original closed-book responses are restricted.
* [Paired retrieval counts](../../demo/audit/counts.json) are compared automatically at ten cutoffs.
* [Weighting estimates](weighting.csv) and [citation heatmap cells](heatmap.csv) come from the archived citation identifiers. The order follows the family and seed sort in [weighting.py](../../demo/audit/weighting.py).
* [Test heatmaps](../../03_retrieval/test_evaluation/outputs/difficulty.svg) show Recall@10 and MRR by exploratory difficulty group. [PNG](../../03_retrieval/test_evaluation/outputs/difficulty.png) and [LaTeX](../../03_retrieval/test_evaluation/outputs/difficulty.tex) come from [the same generator](../../03_retrieval/test_evaluation/heatmaps.py).

Reproduction covers public data series. Rerunning the original screening and reconstructing the initial searches require restricted records.
