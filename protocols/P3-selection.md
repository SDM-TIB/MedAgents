# P3 development selection seal

Prospective selection addendum; this is a design, not a measurement. Before generation, freeze P2, P3, P4 and P5 with `protocols/P2.sha256`, `P3.sha256`, `P4.sha256` and `P5.sha256` in sha256sum format. Each must include its protocol. P3 must also cover this addendum, both screening modules, the budget, prompts and model YAML files except SELECTED. P4 must cover the two skill files, audience adapter and render stage; P5 must cover every file returned by `eval.core.program_files()`. Freeze the benchmark with `benchmark/LOCK.sha256` and search with `retrieval/FROZEN.yaml`. Commit the frozen code and protocols before generation. Generation, sealing and all P5 scores must use that same commit. Changed protocols require versioned deviations before a new study.

Generate one full S3 development run per candidate, images on, skills off, no question restriction, same search, corpus, budget, seed and prompts. Require the frozen search hash in each generation manifest. For transport differences, normalize only the local translation port of the P2 CLI or the private connection file inside a temporary retrieval socket directory. All other command arguments must match. The study controller fixes the private client and the global seed 20261213. Each must finish and record its response hash; configuration and invalid-input failures invalidate a screen. Ordinary model failures remain in the denominator. The manifest must record the actual arguments and the full locked development input. Astra is excluded.

Before starting any scoring, run:

```
python -m agent.models.screen_dev seal --response qwen4=runs/Q/responses.jsonl --response inkling2=runs/I/responses.jsonl --response lfm3=runs/L/responses.jsonl --output runs/SCREEN/screen.json
```

This reserves one screen per benchmark lock in `build/eval-seals/dev-screen/`. Preserve the reservation and screen together; do not delete or replace either to repeat selection. A local file reservation cannot establish that no unrecorded scoring or external copy existed: the operator must maintain an independent audit trail. The command requires every generation to finish before the seal second and every score to start in a later second, because P5 timestamps have second precision. Wait until the next UTC second between these steps. These timestamps are a safeguard, not proof of temporal order. A lost reservation requires a documented deviation, not an automatic reset.

Run the P5 evaluator separately on each sealed response file using the same initial judge provider and configuration. Completed score manifests and hashed score outputs are required. For each response path, an example invocation is:

```
python -m eval score --split dev --questions benchmark/dev.jsonl --pages corpus/pages.tsv --responses runs/Q/responses.jsonl --provider PROVIDER --max-calls LIMIT --live
```

For the registered screen use `--provider gemma-openrouter --fallback-provider gemma-vllm --max-calls 3000` on all three. The private operator guide for the full sequence is [study.md](../docs/study.md). This command makes remote requests; the operator must obtain the required separate authorization before executing it. Then run:

```
python -m agent.models.screen_dev select --screen runs/SCREEN/screen.json --score qwen4=runs/SQ --score inkling2=runs/SI --score lfm3=runs/SL
```

The P3 rule uses conservative `strict.estimate`, with all questions in the denominator, then technical failures and fixed candidate order for ties. Documented judge failures may remain: the upper sensitivity bound treats every currently failed question with any judge error as successful. This is intentionally conservative and may include errors irrelevant to strict success. `ranking_invariant` indicates whether the whole ordering persists across these bounds and the registered tie rule; it does not represent statistical confidence or expert validation. Report lower and upper bounds, judge errors and audience counts. This procedure never reads the test set. No clinical use follows from selection.
