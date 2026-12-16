# Step 5 · Data and provenance

The [public question-level file](results/paired.jsonl) uses sequential family codes in first-occurrence order. It contains only answerability and paired correctness. Its row order follows the sealed roster. The aggregate comparison includes run identifiers and the descriptive interval.

Each records directory has a public INDEX.tsv with file digests. The files listed inside it are restricted. Transfer those directories separately under applicable permissions. Keep the same relative paths. No credentials are required for replay.

| Directory | Private material |
|---|---|
| s1_inputs/records | Original test.jsonl, source LOCK.sha256, test.filtered.jsonl and the generation plan |
| s2_generation/records/{qwen4,astra} | Start, manifest, timings, progress, responses, one unmodified JSONL trace per question and delivered PNGs deduplicated by SHA-256 within each arm |
| s3_correctness/records/{qwen4,astra} | Original scoring start and manifest, content calls filtered from raw.jsonl, correctness fields projected from scores.jsonl |

The immutable source manifests describe the original archive, including omitted files. Old trace paths identify original locations. Resolve delivered images locally as images/{sha256}.png. Every prompt event holds the full task with its initial page text. Workspaces, unrelated ratings, duplicate replay files and deployment logs are omitted.

The measured run used one RTX 6000D for shared retrieval for about 14 minutes. Estimated GPU cost was USD 0.30 before transfer. The observed API balance change during generation and historical evaluation combined was approximately USD 0.382. This estimate excludes separate CLI usage. Generation took 623.71 seconds for Qwen and 682.83 seconds for Astra, with four workers per arm. See the restricted manifests for per-run metadata.
