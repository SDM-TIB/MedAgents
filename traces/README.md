# Final test responses

[Qwen4](qwen4.jsonl) · [Astra](astra.jsonl) · [Test questions and gold answers](../benchmark/test.csv)

Each file contains one JSON object per test question. Join by `question_id`. The `claims` list pairs answer text with cited page identifiers. A null text with a SHA-256 digest marks a passage withheld for source rights. The status field distinguishes answers, insufficient evidence and execution errors. These files contain only final response fields.
