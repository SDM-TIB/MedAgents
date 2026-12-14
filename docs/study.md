# Registered study operations

The controller follows the [screening rule](../protocols/P3-selection.md), [generation matrix](../protocols/P3.md), [writing protocol](../protocols/P4.md) and [evaluation protocol](../protocols/P5.md). Rebuilding tables from archived replies is separate from making new model requests. Start with [reproduction levels](reproduction.md).

## Offline check

Use Python 3.12 in the project environment. Install the dependencies with `make setup-tests`. All commands below run in the repository root. In each shell, run the following first.

```sh
umask 077
source .venv/bin/activate
make check-study
```

The check hashes the software and runs a fictional example through every stage, including the reservations, selection, writing pairs and evaluation replay. It requires no benchmark questions, GPU, external credential or remote API. Each private design lives in `build/study/<benchmark-lock-digest>/<phase>/design.json`. Its sibling files record the reservation, score, comparison and replay of each arm. The design contains digests and relative paths. Model replies and private inputs belong in their original run directories.

## Before live work

Keep the explicit custodian check `make check-step1` separate from `make check-offline`. It reads both locked question files and the verification ledger. See the [record of early integrity reads](../protocols/DEVIATIONS.md) for the completed study.

Obtain the study approvals, rights and compute allocations for each route. Install the [native harnesses](../agent/harness/README.md) with `bash agent/harness/setup.sh --locked`. The frontier arm uses the installed CLI and its existing login, with high reasoning effort. Only the two hosted open models use the generator relay. The private LFM3 service has no CPU inference fallback. Its controller checks image and tool support before passing a question. Independent GPU leases are finite and each controller releases its own lease. Confirm every release through the provider inventory in addition to the local receipt.

Complete [retrieval](../retrieval/README.md), commit the two freeze files, and keep the private search index available. A complete frozen run also permits `python -m infra.figure_search` to recreate a supplementary dev comparison on existing page rankings. No supplementary ranking is eligible for selection. Verify the [judge](../eval/README.md) on synthetic inputs. Use an unmodified clean checkout throughout each phase. Record the commit and any authorized departure in the experiment log.

## Admission and deadlines

The session controller checks for a clean tree and a matching registration before starting a search worker. Two neutral English probe queries measure search latency before any arm is reserved. The optional probe budget is a scheduling heuristic. It compares the slower request duration times the number of question slots with the requested allowance. If this check fails, choose fewer simultaneous slots while all arms are still unused. Probe hits are unrelated to the study questions and are never scored.

The commands below illustrate batching. Adapt it to measured search throughput, service limits, available memory and the remaining lease time. More slots can increase waiting time on the serialized backend. A deadline includes transfer, setup and warmup. The wall-clock limit of 900 seconds per question is an upper bound, not a throughput estimate. The examples cannot guarantee that every request could run until its individual timeout. With long requests, use smaller groups with enough slots per arm. If a parent loses its private search worker it checks its own generation receipt after child exit and finishes release of an interrupted generator lease. Monitor the provider inventory as well.

## Independent checks during indexing

The following commands use only the development inputs for the reference and a fictional fixture for the route probe. The BM25 reference shares the registered tokenizer and input checks. It independently computes document scores, the best occurrence per image, ranks and recall. It never writes a freeze. Compare all top-ten scores, item identities, relevant ranks, stratum metrics and ranking sizes against the complete P2 evaluation. The primary ranking includes the neural channels and registered fusion decision.

```sh
python -m infra.lexical_check compute --index build/search-prepare-ID --workers 4
python -m infra.lexical_check verify --reference runs/search-lexical-check-ID --primary runs/search-evaluate-ID
```

The optional live probe starts concurrent native requests. It uses fictional search and page tools. Each route gets the same tasks. It records timings, failures and tool delivery, including malformed answers. Its exit status is nonzero even for an isolated output-format error. Inspect the summary before committing scarce study attempts. A successful probe gives no guarantee of future quota availability. The private LFM3 endpoint has its own integration probe during deployment.

```sh
python -m infra.route_probe --live --slots 4 astra qwen4 inkling2
```

## Confirm development rankings

Run the following checks after the P2 evaluation. The first accepts a prepared lexical reference as shown above. The second partitions the stored raw CUDA scores independently by unit and reconstructs image ties and complete reciprocal rank fusions. For mixed fusions it uses the independent lexical calculation. The last recalculates the reported statistics and selection from the per-question records. These checks do not repeat any inference. The raw GPU similarities remain measurements.

```sh
python -m infra.lexical_check verify --reference runs/search-lexical-check-ID --primary runs/search-evaluate-ID
python -m infra.p2_full_check --index build/search-prepare-ID --run runs/search-evaluate-ID
python infra/p2_statistics_check.py runs/search-evaluate-ID --dev benchmark/dev.jsonl
```

## Supplemental concept channel on development questions only

The [concept comparison](../protocols/umls-dev.md) is exploratory and has no path into generation or selection. It requires the complete private v1 package in its original location, permission for the licensed resources and a separate interpreter with the packaged tokenizer version 0.23.3. Replace LINK_PYTHON below with that interpreter. The numerical replay also imports NumPy and PyTorch in this environment. It executes no local model.

```sh
sha256sum --quiet --check protocols/umls-dev.sha256
python -m infra.concept_queries --index build/search-prepare-ID --link-python LINK_PYTHON
```

For an approved live query batch, add `--live` to the last command once. A finite CUDA lease processes the numbered questions and the new surface forms using anonymous vectors. Concept resolution uses the vocabulary on the study host. Check the release receipt and inventory. Use the resulting directory for both commands below. The second requires a completed P2 freeze. It verifies the full baseline replay against the original top ten and target ranks before reporting a difference. Never ship this private package or any question-level output.

```sh
python -m infra.concept_replay --queries runs/ID-concept-queries-ID --index build/search-prepare-ID --link-python LINK_PYTHON
python -m infra.concept_search --queries runs/ID-concept-queries-ID
```

## 1. Select the open model on development questions

**Known limitation.** The recorded selection ran under P5 v1. Since the P5 v2 rescore the evaluator writes v2 score rows without the `strict` field, while `agent/screen_dev.py`, pinned in `protocols/P3.sha256`, still selects on `strict`. A new study run therefore stops at this step with `Invalid score rows`. Repairing it requires a versioned P3 deviation. The published results are unaffected: the independent checks reproduce all recomputable cells of the paper tables from the recorded runs.

These commands start live work. Use the same checkout through selection. The example runs the three independent generators concurrently. Adjust concurrency for available memory and service throughput, keeping per-question budgets fixed. The GPU controller owns the lifetime of the private search.

```sh
python -m infra.study_design screen
python -m infra.study_session run screen qwen4 inkling2 lfm3 --jobs 4 --seconds 21600 --lfm-seconds 20000 --probe-budget 60
```

Seal after the UTC second in which all generations finished. Begin scoring in a later second than the seal. The controller checks both boundaries. The three score commands may run in separate processes.

```sh
python -m infra.study_eval seal-screen
python -m infra.study_eval score screen qwen4 --workers 6
python -m infra.study_eval score screen inkling2 --workers 6
python -m infra.study_eval score screen lfm3 --workers 6
python -m infra.study_eval select
```

Review and commit only the new `agent/models/SELECTED.yaml` and the administrative log update before registering the next phase. The shared screening reservation, model digest, original generation and original score are required for development. The open S3 run is never repeated on these questions.

## 2. Run the full development matrix

These examples use short-lived search sessions only for the arms with retrieval. Separate these into smaller batches when memory is limited. The order of IDs within a batch does not impose dependencies. Launch writing jobs only after the corresponding S3 generation has been verified.

```sh
python -m infra.study_design dev
python -m infra.study_run dev open_s0 astra_s0 --jobs 4
python -m infra.study_session run dev open_s1 open_s2 astra_s1 astra_s2 --jobs 3 --probe-budget 60
python -m infra.study_session run dev astra_s3 astra_no_image --jobs 6 --probe-budget 60
python -m infra.study_session run dev open_no_image --jobs 6 --probe-budget 60
python -m infra.study_run dev open_without open_with astra_without astra_with --jobs 4
```

The following shell function gives each registered artifact one verified score and each pair one comparison. When using parallel processes for independent arms, run the corresponding individual commands only. Each successful measurement must also replay from recorded bytes. Writing comparisons perform live preference judgments. All other contrasts use the existing scores.

```sh
evaluate_matrix() {
  phase="$1"
  for role in open astra; do
    for stage in s0 s1 s2 s3 no_image without with; do
      arm="${role}_${stage}"
      if [ "$phase/$arm" = dev/open_s3 ]; then continue; fi
      python -m infra.study_eval score "$phase" "$arm" --workers 6 || return 1
    done
    for contrast in step1 step2 step3 images skills; do
      python -m infra.study_eval compare "$phase" "${role}_${contrast}" --workers 6 || return 1
    done
  done
  python -m infra.study_eval compare "$phase" frontier_s3 || return 1
  python -m infra.study_eval close "$phase"
}
evaluate_matrix dev
```

The closure checks every generation, journal, replay and receipt. It includes upstream failures in the denominator. Preserve the resulting development state unchanged for test registration.

## 3. Conduct the single registered test

Before running this section, confirm the authorization, complete development closure, fixed endpoints and available resources for all arms. The first command uses only the test digest in the benchmark lock. Generation takes an exclusive reservation for the specific arm before reading questions. The scoring plan adds all fourteen response digests to the existing design. P5 separately reserves each score and each comparison. Preserve failed attempts.

```sh
python -m infra.study_design test
python -m infra.study_run test open_s0 astra_s0 --jobs 4
python -m infra.study_session run test open_s1 open_s2 astra_s1 astra_s2 --jobs 3 --probe-budget 60
python -m infra.study_session run test astra_s3 astra_no_image --jobs 6 --probe-budget 60
python -m infra.study_session run test open_s3 open_no_image --jobs 6 --probe-budget 60
python -m infra.study_run test open_without open_with astra_without astra_with --jobs 4
python -m infra.study_design seal-test
evaluate_matrix test
```

## Interruptions and recovery

For parallel test scoring, admit the first score by itself. Wait until the first arm reservation exists and `build/eval-seals/<benchmark-lock-digest>/plan.sha256` parses as the expected JSON string equal to the SHA-256 digest of `evaluation.json`. The current writer creates the shared pin before writing its contents. Concurrent first readers can observe an empty pin. The sequential example above avoids this race.

The study start marker, the evaluator reservation and a recorded assessment are distinct. A controller failure while reading the initial shared pin can leave only the start marker. Preserve it and the exception log. Before any recovery, verify the first failing instruction, original command, trusted checkout, plan and absence of an arm reservation, score run and provider request. If these conditions hold, the saved evaluator arguments can acquire the first reservation normally. Rejoin using the completed-run verifier below. Never remove an existing reservation, infer a failed request from an absent receipt or use this procedure to repeat a measurement.

A started generation cannot be repeated by this controller. Preserve its workspace, receipts and traces even after a failure. A transport outage before admission leaves the affected arm unreserved. A started evaluation with an explicit, recorded rejection may be continued through [the P5 procedure](../eval/README.md) with its remaining original allowance. Use only a route registered before measurement. A missing judgment is retained and is never rerun to change an outcome.

```sh
python -m eval resume --run runs/INTERRUPTED --live --workers 3
python -m infra.study_eval score PHASE ARM --completed runs/CONTINUATION
```

For a writing comparison replace `score PHASE ARM` with `compare PHASE COMPARISON`. The continuation is checked against the original plan before offline replay. To reconstruct the report, follow [the paper guide](../paper/README.md). Clinical calibration requires separate [institutional and reviewer clearance](physician-review.md).

## Reuse and privately archive a frozen index

The two CUDA jobs create different representations. Dense stores one vector per unit. Late interaction stores token vectors and offsets. The workers send each completed shard back to the study host. Verified shards survive interrupted leases. The final working index lives at the relative `index` named by `retrieval/FROZEN.yaml`. The live worker receives only the frozen channels and their checked corpus arrays. It embeds each neural query at request time. It never re-embeds the page collection during answer generation. A purely lexical selection requires no GPU for search.

After the P2 freeze, create an independent, owner-only copy on the host. This procedure does not acquire a worker or call a model. The first command prints a private run directory. Supply that exact directory in the subsequent commands.

```sh
umask 077
python -m infra.index_archive create
python -m infra.index_archive rehearse runs/SNAPSHOT
```

The snapshot retains the prepared units, four completed indices, development query vectors, shards, rankings and manifests. The verifier checks the freeze, existing file contracts and source and destination digests. A rehearsal copies into new temporary storage, rechecks that copy and removes the temporary tree. To recover a **missing** working index, use `python -m infra.index_archive restore runs/SNAPSHOT`. This refuses an existing path. It needs the matching freeze and software. Full study use still needs the original private study files, the corpus database and the audit trail.

The archive is independent of working files on the same host. It cannot cover a loss of the host or disk. Do not put this directory in a Git export, public bucket, demo or publication.

## Audit page delivery without new model calls

After all search arms in a phase have finished, run the matching command. The audit reads the registered generation manifests, their verified response files and the associated traces. It never opens a benchmark question file. Only the development check reads the P2 development query export and its archived ranking. The result belongs in the private run directory.

```sh
python -m infra.delivery_audit screen
python -m infra.delivery_audit dev
python -m infra.delivery_audit test
```

For each fixed retrieval condition, the audit checks the number of successful searches, the ordered pages and, in S2, the source digests of the prompt images. It reports differences in order separately from changes in membership and failed delivery. An additional diagnostic groups repeated live query strings by digest. Variable tool choices in S3 are expected. Audit results cannot replace a failed attempt or influence selection.

For a local full-page check before model admission, run `.venv/bin/python -m infra.pixel_audit --workers 4`. It reads the locked development references, P1 placement catalogue and corpus database. Each P3 whole-page PNG must reproduce the P5 loader's original RGB pixel array and match the original image, document and page lineage. Private temporary PNGs are removed after comparison. This audit covers the local input boundary only. It cannot verify a remote model's internal image resizing or perception.

For a second computation of the primary development statistics, run `.venv/bin/python infra/p2_statistics_check.py runs/search-evaluate-ID --dev benchmark/dev.jsonl`. This offline program reads the saved per-question results and verifies the aggregate rows, paired family bootstrap, shortlist and decision rule. Its report states which evidence ranks and fusion scores depend on information outside the visible top ten. Check transfer integrity separately.
## Check the archived measurements

After test closure, run `python -m infra.study_timing` from the private checkout. This checks that the saved starts, reservations and replays agree with the sealed design and were recorded in the required order, including each rewrite after its source. It reads only metadata. This check is specific to the edition with one execution and one replay per task. The local timestamps provide an audit trail without an independent time authority.

These commands are offline. Run them in the private checkout at the repository root. Read each run name from `paper/spec.json` or the execution receipts. Never create another reservation to replace a missing verdict. The numeric checks use Python's standard library. The level check also parses the private score rows, without displaying the answer text.

```sh
LOCK=$(sha256sum benchmark/LOCK.sha256 | cut -d' ' -f1)
python -m infra.supplement_check --figure runs/FIGURE_RUN --concept runs/CONCEPT_RUN
for phase in screen dev test
do
    python -B infra/p5_statistics_check.py phase "build/study/$LOCK/$phase" --json-rows
done
python -B infra/p5_level_check.py runs/SCORE_RUN
python -B infra/citation_check.py runs/DEV_CITATION_RUN --minimum-families 20 --expect-questions 82
python -B infra/citation_check.py runs/TEST_CITATION_RUN --minimum-families 20 --expect-questions 94
python -B -m infra.citation_sources runs/DEV_CITATION_RUN
python -B -m infra.citation_sources runs/TEST_CITATION_RUN
```

The citation check accepts `--expect-manifest-sha256` for the independent digest from the reporting specification. It starts with the indicator rows. It cannot infer whether an omitted claim had a citation. The level check starts with the model's verdicts and verifies their combination. Both checks can validate arithmetic despite an unreliable model.

The phase receipts name the original sealed P5 v1 score runs; the statistics check reads them under P5 v1 and the P5 v2 rescores under `protocols/P5-v2.md`, detected from the `scores.tsv` columns. The level check restates P5 v2 only and rejects P5 v1 rows. Take its `SCORE_RUN` from the `panels` of `paper/provenance.json`.

The optional source check above works back from each recorded indicator to the locked references and the saved traces. It recomputes exposure from successful searches and explicit page reads. It compares all seven indicators, including the distinction between page identifiers and duplicate images. The checker shares the P5 status classifier and records a private receipt with counts only. A matching trace shows which page identifiers the harness exposed. It cannot establish that the model inspected a page or interpreted it correctly.

To repeat a private audit in a new run directory, use the following commands. The first requires complete generations and checks native launch settings. The second matches the factual field, criteria and reasons to the raw verdicts. The last requires the original secondary plan and a closed phase. It uses reference material in the evidence table for test and the development file for dev. It never sends that material to a service.

```sh
python -m infra.launch_audit test
python -m paper.content_audit test
python -m paper.citation_audit test --plan runs/CITATION_DESIGN
```

Use the original `plan` entry in the diagnostic specification. The plan was fixed after a development observation and before test generation. Run the first two commands with `screen` or `dev` for the other phases. The page comparison applies only to `dev` and `test`. Exact agreement uses catalog page identifiers. The image-level check can accept a different occurrence of an identical rendering. Nine paired intervals per split are descriptive and unadjusted.

## Replay the nonclinical controls

The first two panels check the original factual field and an experimental instruction on fictional colors and schedules. The instruction changed together with the label format in the second panel. The separate table fixture uses the unmodified `score.evaluate` function, explicit displayed answers, live atomization during original collection, anonymous page delivery and two required facts. It bypasses the benchmark loader. It does not evaluate any generator. Each of the following commands uses the archived replies with no remote request.

```sh
python -m infra.factual_probe --replay runs/CONTROL
python -m infra.factual_labels --replay runs/LABELS
python -m infra.p5_controls check --plan runs/FIXTURE_DESIGN --replay runs/FIXTURE_MEASUREMENT
```

The `factual_probe` and `factual_labels` replays apply only to P5 v1 records: they are frozen historical pilots built around the `no_factual_error` flag that P5 v2 removed (`protocols/P5-v2.md`).

The table panel has eight records and eight repeated conditions on two artificial pages. Its local reservation covers the fixture version. A separate clone does not share the marker. Preserve all run directories, including failed attempts. Do not retry an interrupted panel. The call limit includes two extra attempts for recorded rejections. Compare exact criterion and claim labels alongside the binary decision. An uncertain label, missing observation, unreadable image or unassigned claim cannot earn credit for a correct rejection. A center hit can come from an oversized box. Inspect counts for coverage of other rows and columns. These are checks of failure modes, with no inference about the frequency of clinical errors.
