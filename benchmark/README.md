# CardioCite benchmark

[Excel workbook](CardioCite.xlsx?raw=true) · [Test questions](test.csv) · [Development questions](development.csv)

The test set contains 56 pairs. Each pair has one expert and one patient formulation. Use `seed_id` to match both formulations and `question_id` to join a question to its [model answers](../traces/). The development file contains 101 questions. Complexity labels apply to the test set.

| Source | Questions | Complex | Non-complex |
|---|---:|---:|---:|
| BRINK 1-hop | 6 | 4 | 2 |
| BRINK 2-hop | 56 | 36 | 20 |
| Two statements | 14 | 12 | 2 |
| Figure | 16 | 13 | 3 |
| Evidence gap | 20 | 16 | 4 |
| **Total** | **112** | **81** | **31** |

The 92 answerable questions have reference pages. The 20 evidence gaps expect abstention. The gold answer is the benchmark reference. A physician could disagree with it.

## Physician review

The physician assessed medical correctness separately for both formulations of each BRINK pair. The form contains 54 Yes, 3 No and 3 Cannot assess responses. Two fields were unmarked. The other 50 questions were outside this review. The workbook lists these decisions in the Physician review sheet.

## Complexity

Complexity is an exploratory proxy for the physician's selection. The physician assessed correctness and did not directly rate difficulty. The `label_source` column distinguishes three ways of assigning labels.

* **Physician selection** covers 31 expert formulations. The 20 included in the physician's selection are Complex. The other 11 are Non-complex.
* **Paired expert question** assigns the same label to the corresponding patient wording. Each wording retains its own medical correctness assessment.
* **Model majority** covers the remaining 50 questions. GPT-4.1 mini, Gemini 2.5 Flash Lite and Claude Haiku 5.5 independently used the 31 examples to predict selection. Two or three votes for selection yield Complex. The two formulations were evaluated separately.

In a leave-one-pair-out check, the majority recovered 17 of the 31 selections. Predicting selection for every example recovered 20. Use the labels for exploratory comparisons.
