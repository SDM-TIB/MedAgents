# Retrieval

1. [Development comparison and index construction](search/README.md) uses the original development set. See [models](search/s1_search_models), [text](search/s2_text_search), [figures](search/s3_figure_search), [fusion](search/s4_combined_search), [concepts](search/s5_umls_concept_search) and [the frozen selection](search/s4_combined_search/FROZEN.yaml).
2. The [paired development audit](../demo/audit/pairs.py) covers six component methods and 41 answerable pairs, with 492 ranked lists. Top-ten lists cannot establish exact ranks beyond ten.
3. [Test replication](test_evaluation/README.md) compares twelve methods on a separate roster. [All 1,344 per-question rows](test_evaluation/outputs/per_question.csv) include 20 questions per method without a reference page. These rows have undefined retrieval metrics. The 92 answerable wordings yield 46 pairs across seven families.
4. [Scores](test_evaluation/outputs/scores.csv), [top ten](test_evaluation/outputs/top10.csv), [query vectors](test_evaluation/inputs/emb), [heatmaps](test_evaluation/outputs/difficulty.svg) and [spreadsheet](test_evaluation/outputs/retrieval.xlsx) are available offline.

Recalculate scores from archived rankings with the [offline entry point](../docs/reproduce.md). Corpus index manifests and query vectors do not grant rights to the underlying documents or model weights.
