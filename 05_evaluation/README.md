# Evaluation

| Analysis | Input | Replay |
|---|---|---|
| Development retrieval | [Archived rankings](../03_retrieval/search/published/search-evaluate-20261214T030037Z-ec0caf13/responses.jsonl) | [Pairs and family intervals](../demo/audit/pairs.py) |
| Test retrieval | [Component rankings](../03_retrieval/test_evaluation/inputs) | [Fusion and scoring](../03_retrieval/test_evaluation/evaluate.py) |
| Test correctness | [Selected response fields and decisions](correctness/published) | [Paired scores](correctness/s3_correctness/replay.py), [method](correctness/README.md) |
| Citation coverage | [Input fingerprints](../demo/audit/inputs.json) | [Weighting](../demo/audit/weighting.py), [controls](../demo/audit/control.py), [intervals](../demo/audit/intervals.py) |
| Figures | [Numerical inputs and outputs](figures) | [Instructions](figures/README.md) |

The same 112 questions were answered by both systems. Twenty are intended evidence gaps. The original split had 114 wordings. The [audit](correctness/s1_inputs/audit.json) records the removed pair. See [errors](correctness/results/error_ids.json) and [paired statistics](correctness/results/comparison.json). These are archived technical judgments on a reused split. Page coverage, clinical validity and answer correctness measure different properties.

The [scoring support](study_support) preserves historical dependencies. Only correctness contributes to the final score. Use [the release commands](../docs/reproduce.md) for reproduction without provider accounts.
