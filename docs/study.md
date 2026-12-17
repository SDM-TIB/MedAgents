# Study sequence

The original P3 registration refers here for the study sequence. Use these entry points for the released implementation.

1. Prepare the [corpus and question set](../01_corpus_construction/README.md). Preserve the development and test split.
2. Build and verify the [search index](../03_retrieval/search/README.md). Freeze the development selection before generating answers.
3. Reproduce the [development screen](../04_cardiocite/harness/s1_model_selection/README.md) with the model configurations and common budget in [Step 3](../04_cardiocite/harness/README.md).
4. Use the [writing skills](../04_cardiocite/skills/README.md) and the frozen reader instruction for the [repeated test](../05_evaluation/correctness/README.md).

The original test design and the repeated evaluation use different rosters and reasoning effort. See [protocol amendments](../protocols/DEVIATIONS.md). Start with offline replay. Live generation requires the corresponding local assets, access permissions and compute budget.
