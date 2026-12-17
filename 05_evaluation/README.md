# Evaluation

| Analysis | Input | Replay |
|---|---|---|
| Development retrieval | [Archived rankings](../03_retrieval/search/published/search-evaluate-20261214T030037Z-ec0caf13/responses.jsonl) | [Pairs and family intervals](../demo/audit/pairs.py) |
| Test retrieval | [Component rankings](../03_retrieval/test_evaluation/inputs) | [Fusion and scoring](../03_retrieval/test_evaluation/evaluate.py) |
| Test correctness | [Selected response fields and decisions](correctness/published) | [Paired scores](correctness/s3_correctness/replay.py), [method](correctness/README.md) |
| Citation coverage | [Input fingerprints](../demo/audit/inputs.json) | [Weighting](../demo/audit/weighting.py), [controls](../demo/audit/control.py), [intervals](../demo/audit/intervals.py) |
| Figures | [Numerical inputs and outputs](figures) | [Instructions](figures/README.md) |

Both systems answered the same 112 questions, including 20 evidence gaps. See the [evaluation method and limitations](correctness/README.md), [error cases](correctness/results/error_ids.json) and [paired statistics](correctness/results/comparison.json). Page coverage and answer correctness measure different properties. Neither establishes clinical validity.

The [scoring support](study_support) preserves historical dependencies. Only correctness contributes to the final score. Use [the release commands](../docs/reproduce.md) for reproduction without provider accounts.
