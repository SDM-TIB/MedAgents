# CardioCite evaluation

[Protocol P5](../protocols/P5.md) defines the four checks and the denominators. [Protocol P4](../protocols/P4.md) defines the fixed-input writing experiment. [Independent review](clinician_form/README.md) covers clinical calibration, audience review and the approval gate. Automated judgments are provisional research measurements. Neither model agreement nor a successful software check establishes clinical safety.

## Offline checks

Run from the repository root in the locked Python environment. The evaluator uses the standard library and Pillow. Node is optional for the form syntax check.

```sh
python -m eval --help
python -m unittest discover -s eval/tests -v
```

The tests generate shapes under `runs/eval-test-*`, block external inference and leave the held-out split untouched. They include an authenticated loopback HTTP double, out-of-order completion, simultaneous rejection, controlled pauses, route pinning, paired permutations and byte-identical replay. Run `python -m eval.tests.stress` for a separate offline load test with 1,024 synthetic questions and 4,096 expected task completions. No human ratings are generated.

## Synthetic compatibility probe

With separate authorization, `python -m eval.probe --live --provider gemma-openrouter` sends one generated blue triangle in at most one inference request. The optional `--suite` runs four checks covering positive and contradictory visual claims, atomic decomposition and a strict versus inclusive threshold. These probes use no benchmark, guideline or participant data. They establish technical compatibility only.

To register an explicit contingency for the single check, allow up to three attempts including two possible rejections. For the suite, add `--suite` and replace the ceiling of three with six. A successful response ends that task immediately.

```sh
python -m eval.probe --live --provider gemma-openrouter \
  --fallback-provider gemma-vllm --max-calls 3
```

Only after a recorded rejection and a verified private deployment, continue that same probe using its interrupted run directory. Keep the private server token out of command arguments.

```sh
python -m eval.probe --live --resume runs/INTERRUPTED_PROBE --provider gemma-vllm
```

## Inputs

Use UTF-8 JSON Lines, one object per question or response. The examples below are illustrative and omit real digests. The CLI requires locked inputs from the project.

```json
{"question_id":"q1","family_id":"f1","audience":"expert","question":"What color is the triangle?","answerable":true,"reference":"Blue","criteria":["Identify blue"],"evidence":[{"page_id":"p1","box":[8,6,73,55],"image_sha256":"<64 lowercase hex characters>","image":"data/images/shape.webp"}]}
{"question_id":"q2","family_id":"f2","audience":"patient","question":"What color is the missing square?","answerable":false,"reference":null,"criteria":[],"evidence":[]}
```

```json
{"question_id":"q1","model":"qwen4","model_family":"alibaba-qwen","status":"answered","claims":[{"text":"The triangle is blue.","pages":["p1"]}],"elapsed_seconds":2.1}
{"question_id":"q2","model":"qwen4","status":"insufficient","claims":[]}
```

- Use `expert` or `patient`. An answerable question requires a nonempty reference, unique required criteria and one or more original-image evidence regions. Pixel rectangles are zero-based, half-open `[x0,y0,x1,y1]` from the top left. The locked `corpus/pages.tsv` supplies `page_id`, `doc_id`, `page_num`, `printed_page`, `image_sha256`, `image_relpath`, `width_px`, `height_px` and `source_sha256`. Paths are relative to the repository. The candidate supplies IDs only. The evaluator checks the original file bytes, image size and orientation, and records the image hash independently of the printed label and PDF index.
- An arm contains one registered generator from the Qwen, Inkling, LFM or GPT family. If present, `model_family`, `model_id` and `model_reported` must agree. Keep the upstream generation manifest, exact revision and raw traces locally. Unknown or self-judging model families stop the run. The answer is the ordered text of all claims. A separately supplied `answer` is checked in full against those claims, including any extra statements or hidden answer in an abstention.
- Use `status=error` with `error_type` for aborts, format errors and other failures. Missing questions, duplicates, malformed responses, unsupported citations and aborts stay in the denominator. The optional `parse_status` accepts `ok` or `ok_fence_stripped`. Unseen citations, evidence from another claim or a reference page the system failed to cite cannot establish success. Capture `pages_unseen` and `foreign_tool_calls` from the harness. A valid closed-book response can receive full content credit and zero evidence credit.
- For P4 use the same generator, source packet and reader in both renders. Require matching nonempty `claims_sha256` and `evidence_sha256` of the **inputs**. Keep `packet_sha256`, `source_run_id`, `model_revision`, `harness`, reader, language and image settings consistent when supplied. Assign `skill_arm=without`, `skill_selection=none`, `skill=null` to the baseline. Assign `skill_arm=with`, `skill_selection=model` and the observed `skill` or null to the candidate. Keep `skills_loaded` for ambiguity checks. Forced selection is ineligible. An ambiguous, missing or wrong choice never counts as correct.

## Scoring and comparisons

Get authorization for the material and chosen endpoint before enabling `--live`. Keep credentials out of arguments and artifacts. Select the same registered judge and any contingency for every arm and the writing comparison. Ordinary comparisons and replay are offline. Use the **score run directories** for comparisons.

| Provider | Required identity | Access |
| --- | --- | --- |
| `google` (CLI default) | Request and receive `gemini-3.6-flash` | `GEMINI_API_KEY` |
| `openrouter` | Request and receive `google/gemini-3.6-flash` through a Google upstream | `OPENROUTER_API_KEY` |
| `gemma-openrouter` | `google/gemma-4-26b-a4b-it`, catalog revision `google/gemma-4-26b-a4b-it-20260403`, CoreWeave BF16 only | `OPENROUTER_API_KEY` |
| `gemma-vllm` | Private server with the revision-specific alias in [gemma.json](gemma.json) | Temporary `CARDIOCITE_JUDGE_API_KEY` and numeric `CARDIOCITE_JUDGE_PORT` in the process environment |

The Google and OpenRouter keys can also be supplied through the private parent `.env`. The local route uses only `http://127.0.0.1:PORT/v1/chat/completions`, defaults to port 8000, bypasses proxies and blocks redirects. Use the private launcher and a new process-only token for each server lifetime. The launcher checks the nine files in [the checkpoint registry](../infra/gemma/checkpoint.json) against the [pinned Gemma snapshot](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52). Scoring verifies that the registry, target revision, requested alias and returned alias agree. The served name is `gemma-4-26b-a4b-it-4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. Retain the launcher verification and deployment logs with the run. The model name alone cannot attest the loaded weights.

A hosted Gemma preflight checks the [public model catalog](https://openrouter.ai/api/v1/models) against the pinned model ID, canonical slug and Hugging Face repository before a live segment. OpenRouter cannot attest to the underlying Hugging Face file hashes. Its BF16 endpoint and the verified local deployment are distinct measurement conditions. The [Gemma recipe for vLLM](https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html) describes vision and structured output support. For each task every route preserves the same English instructions, explicit schema, input strings, image bytes, part order, sampling seed and output allowance. The local request disables thinking. The relay disables provider fallback and requires parameter support. A model or upstream mismatch halts further admission. Answer-level and judge-level errors remain separate. Always inspect the recorded completion status.

```sh
python -m eval score --split dev --questions benchmark/dev.jsonl \
  --responses runs/GENERATOR_RUN/responses.jsonl --pages corpus/pages.tsv \
  --provider gemma-openrouter --fallback-provider gemma-vllm --workers 4 --live --max-calls 500

python -m eval compare --baseline runs/BASELINE_SCORE --candidate runs/CANDIDATE_SCORE

python -m eval compare --baseline runs/WITHOUT_SCORE --candidate runs/WITH_SCORE \
  --skills --provider gemma-openrouter --workers 4 --live --max-calls 100

python -m eval replay --run runs/COMPLETED_SCORE_OR_COMPARISON
```

The example ceilings and worker counts are illustrative. Set a sufficient common ceiling before evaluation. Each answered answerable question uses one decomposition, one content audit, one audience audit and one visual audit per distinct nonempty set of known cited pages. A submitted explanation of an abstention receives one check. The preference judge uses one call per eligible pair. All physical inference attempts count across workers, retries and continuations. An exhausted ceiling cannot be increased by resuming. If the ceiling binds, the order in which workers obtain the remaining slots can affect which tasks lack judgments. Mark incomplete judgments explicitly. A successful synthetic request cannot establish sustained capacity. Check the authorized project's [Google limits](https://aistudio.google.com/docs/rate-limits) before selecting concurrency.

### Pausing and resuming

`--workers N` permits 1–32 concurrent questions and defaults to 1. Within each question, dependent checks run in sequence. The worker count does not affect the question order, side or image permutation, task definitions or logical run identity. Raw tasks are numbered in canonical question order after active workers finish. Completion time and transport outcomes can vary.

An explicit HTTP 429 or 5xx rejection temporarily suspends other admissions and permits one automatic retry after two seconds within the original ceiling. A repeated rejection or an HTTP 402 pauses the batch. SIGINT or SIGTERM requests a controlled pause during setup or evaluation. During final sealing, allow the completed segment to finish. Allow outstanding calls to finish, then wait for exit code 3 and the manifest. Each completed task is flushed to its question journal. A delivered negative or invalid judgment, a truncated completion or an uncertain network outcome is never resubmitted. These are retained as outcomes or missing assessments. A process kill or incomplete manifest requires investigation.

```sh
python -m eval resume --run runs/INTERRUPTED_SCORE_OR_COMPARISON --workers 2 --live
```

The default continuation uses the last route and worker count. It rechecks hashes and checkpoint content, retains prior judgments and attempt histories, and resumes only unsent or explicitly rejected tasks. Keep every predecessor directory and its one-time reservation. Each paused segment permits at most one successor. Completed responses from the answering system remain untouched.

To enable a development contingency, use `--provider gemma-openrouter --fallback-provider gemma-vllm` on both initial scores. A comparison inherits their registration. For a test use only the pinned plan. A route change requires explicit rejection in the source journal, its matching pause record and an explicit destination. An operator pause alone cannot authorize a switch.

```sh
python -m eval resume --run runs/INTERRUPTED_GEMMA_RELAY --provider gemma-vllm --live
```

The only permitted registrations are Gemini direct to Gemini relay, Gemini relay to Gemini direct, or Gemma relay to the verified local Gemma server. There is no automatic failover, reverse transfer within a run or switch between model families. The next segment shares the same call ceiling, benchmark, generation artifacts, protocol, code, seed and canonical assessment requests.

## Locked test

Freeze the named arm and comparison plan before generation. Once the authorized single generation pass completes, supply response-file SHA-256 digests without changing the registered design. A private plan such as `build/eval-test-plan.json` has the following shape.

```json
{
  "lock_sha256": "<digest of benchmark/LOCK.sha256>",
  "protocol_sha256": "<digest of protocols/P5.md>",
  "judge_provider": "gemma-openrouter",
  "judge_fallback": "gemma-vllm",
  "arms": {
    "open_without": "<digest of the first responses.jsonl>",
    "open_with": "<digest of the second responses.jsonl>"
  },
  "comparisons": {
    "open_skills": {"baseline":"open_without","candidate":"open_with","skills":true}
  }
}
```

The `judge_provider` field is mandatory. Omit `judge_fallback` or set it to null to disallow a change. The example preregisters a hosted-to-private contingency. Remove the development option `--fallback-provider` from the test command. The test plan supplies that value. Every registered score and preference comparison starts on the plan's initial route. Never add a contingency after a failure.

Replace the development arguments with `--split test --questions benchmark/test.jsonl` and add `--plan build/eval-test-plan.json --arm open_without` for the first score. Use the other registered ID for the second score. For the skill comparison add `--plan build/eval-test-plan.json --arm open_skills`. The comparison derives its split from both score manifests. An ordinary registered comparison uses `"skills":false` and no live options. The first reservation pins the full plan. The write-once records under `build/eval-seals/` protect against duplicate invocation in this workspace. They complement institutional access controls and the upstream generation lock. Preserve them with the private run archive.

## Reading the outputs

Each command creates a new owner-only `runs/eval-…/` directory. The manifest records commit, dirty state, evaluator and input hashes, configuration, seed, local hardware, timestamps, duration, observed judge versions, file hashes and abort type. Retain these files privately.

| Artifact | Contents |
| --- | --- |
| `scores.tsv` | One row per locked question. Binary fields use 0 or 1. An empty field indicates an inapplicable or unavailable check. |
| `scores.jsonl` | Full criterion, proposition, source-region, routing and error details, with indexes into the judge journal. |
| `partials/00000000.json` and following | Immutable per-question checkpoints. Task references are local to the question until final assembly. |
| `journals/00000000.jsonl` and following | Durable task records by question, including accepted work in incomplete questions. |
| `pause.json` | On a controlled interruption, the reason, attempt count, ceiling and rejected question and local task ordinals. |
| `raw.jsonl` | Private task records with global task number, question and local ordinals, canonical and wire digests, route, requested and returned model, attempt status, elapsed time and raw candidate JSON. No hidden reasoning or authentication headers. |
| `response_audit.jsonl` and `inspected_images.json` | Unattributable or duplicate rows and original-image identities. |
| `summary.json` | Primary strict success, answerable-only results, correct abstentions, error counts, audience breakdown, latency, coverage and family intervals. |
| `deltas.jsonl` and optional `preferences.jsonl` | Matched differences and restricted randomized side assignments with blinded ratings. |

The `logical_run_id` remains fixed across continuation segments. `judge_assignments` reports each assessment's route and status, and `judge_group` identifies the observed route, `mixed` or `no_judge`. The latter includes deterministic decisions requiring no calls. `judge_registration` records the initial route, contingency and any switch with the preceding interruption digest. `route_sensitivity` reports route-specific strict success or paired differences, plus estimates excluding fallback-exposed questions. `preference_route_sensitivity` does the same for rated answerable pairs. The full primary denominator remains unchanged. Outages can select different question subsets, so route contrasts are descriptive.

A zero strict result may be a generation failure, an unsupported answer or a missing measurement. Consult `decision_reason`, `judge_errors` and `complete_judgments` before interpretation. Incomplete audits preclude a positive factual noninferiority claim. The P4 margin is five percentage points. The lower bound of the paired 95% family interval must exceed −0.05 in both audiences, each with at least 20 families and informative variation. This is a research criterion only. The [separate P4 semantic audit](../docs/skills.md) directly checks meaning preservation in both directions. Preference and original-image support cannot substitute for it.

Human validation remains pending in automated summaries. Subsequent independent reviews produce separate records. Results, text, page images, raw judgments and allocation keys must remain private unless specifically cleared for release.
