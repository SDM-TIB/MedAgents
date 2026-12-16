# Study records

The release includes summary results, file inventories and selected run metadata. Each step guide identifies the relevant study runs. Restricted records are stored separately and require independent access permission.

| Step | Guide |
|---|---|
| 1 · Corpus and question set | [`step1/RECORDS.md`](step1/RECORDS.md) |
| 2 · Search in isolation | [`step2/RECORDS.md`](step2/RECORDS.md) |
| 3 · Model and agent | [`step3/RECORDS.md`](step3/RECORDS.md) |
| 4 · Answer skills | [`step4/RECORDS.md`](step4/RECORDS.md) |
| 5 · Final correctness | [`step5/RECORDS.md`](step5/RECORDS.md) |

## File inventories

Each `records/INDEX.tsv` identifies input, result and provenance files by relative path, byte count and SHA-256. The `kept_in` column distinguishes distributed files (`git`) from restricted files (`local`). The index is also a record of source paths in the original study layout.

The full corpus, original publications, model weights, workspaces, responses and tool traces are excluded from this archive. The [Step 5 records guide](step5/RECORDS.md) describes the restricted bundle of 224 traces and how to verify the complete replay.
