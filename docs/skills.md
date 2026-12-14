# Writing for clinicians and patients

CardioCite uses two English [Agent Skills](https://agentskills.io/specification). Each package contains a standalone `SKILL.md` with a matching directory name, YAML name and description, and Markdown instructions. The requested answer language remains independent of the instruction language.

| Intended reader | Package | Writing task |
| --- | --- | --- |
| `expert` | [writing-for-experts](../agent/.agents/skills/writing-for-experts/SKILL.md) | State the decision precisely, retain the comparator and relevant patient group, keep thresholds, grades, exceptions and footnotes with the right claim. |
| `patient` | [writing-for-patients](../agent/.agents/skills/writing-for-patients/SKILL.md) | Use clear everyday equivalents, keep uncertainty and conditions visible, mention warning signs and clinician contact only when the original claim includes them. |

Both packages preserve the decision, claim count, claim order and ordered page IDs. The full answer consists of the rewritten claim texts. This constraint makes it possible to review each rewrite against its source. If a valid plain-language equivalent is unavailable, the writer keeps the exact term. A research result may still contain errors and has no clinical authorization.

## Design evidence

Slide 16 specifies the audiences and paired experiment. A private collection of physician questions informed the handling of concise and expanded vignettes, time course, pertinent negatives, alternatives and explicit requests for recommendation strength. These are design cues. The collection supplies neither approved answers nor an estimate of audience preference. Its wording, examples and identifying details are absent from the packages, fixtures and prompts. Running the packages requires no access to the private file.

## Native comparison

Use the [P4 protocol](../protocols/P4.md) and [P5 evaluation](../protocols/P5.md). The common [render stage](../agent/stages/render.py) reuses the same finished, image-enabled, skills-off S3 source for both arms. Running retrieval again or comparing two independent S3 loops would confound writing with evidence selection.

For an authorized development run, invoke `python -m agent.stages.render` twice per generator. Pass the same `--model`, `--benchmark benchmark/dev.jsonl`, `--source` pointing to the S3 responses, `--corpus`, `--images on`, `--budget` and `--seed 20261213`. Use a unique `--run-id` for each arm. Supply the language per question. A global `--language` is suitable only for a monolingual fallback. These invocations use the configured model endpoint and are separate from the offline checks below.

| Harness mode | Package exposure | Interpretation |
| --- | --- | --- |
| `--skills off` | No CardioCite writing package | Control |
| `--skills auto` | Both names, descriptions and readable files | Agent-chosen candidate |
| `--skills oracle` | Matching package requested explicitly | Diagnostic only |

[Host discovery and staging](../agent/harness/skills.py) copy package directories into the per-question workspace. The [loop](../agent/harness/loop.py) uses the common prompt and lets the agent read the file through the shared sandbox. Inotify records file access during tool calls. The actual choice is stored separately from the arm. Startup discovery, reference to a skill in prose, and the expected label cannot establish activation. Zero or multiple distinct reads yield no unique choice. Preserve the full read list and check the trace for failed or partial reads. A reader can access a file without using its advice.

Run P5 scoring on each arm, followed by `python -m eval compare --skills` with the **score run directories** as baseline and candidate. Live judging requires the separate authorization, call limit and other options in P5. Keep the claim/evidence digests, anonymous A/B allocation and per-claim semantic audit available for review. Never expose the allocation key, expected skill, generator ID, reference or an unredacted trace to a preference judge.

## What was checked locally

The [offline probe](../agent/.agents/skills/check_compatibility.py) uses fresh, network-isolated Linux workspaces and no credentials. It verifies the two names and descriptions in the enabled fixture and their absence in the control. It also checks that a sandboxed file read yields the exact package bytes and can be attributed to that package. Runtime versions below identify the tested installation.

| Project route | Offline check | Limit |
| --- | --- | --- |
| Qwen4-35B-A3B · Qwen-Agent 0.0.34 | Capture the adapter catalogue in the SDK system message before inference. | The host supplies the catalogue. This does not test model selection. |
| Inkling 2 Mini · Codex SDK 0.177.4 | Run the project SDK bridge against a local capture executable, checking prompt bytes, working directory and an image argument. Check discovery by the configured CLI separately. | The generator executable is replaced for the transport check. The bundled CLI is an additional probe. |
| LFM3-VL · Pi 1.10.0 | Load the staged directory through the trusted project resource loader. | Project trust and loader configuration affect discovery. |
| GPT-6.3 Astra · Codex CLI 0.177.3 | Query the local `skills/list` interface in each workspace without starting a model turn. | Built-in system skills may still be present. The control excludes the two project packages. |

The SDK and direct CLI configurations both point to `/usr/bin/codex`. The two model routes are separate from the number of distinct runtimes. Discovery does not establish support for a particular model endpoint, actual routing accuracy, text quality, factual preservation, human preference or noninferiority.

## Reproduce the offline checks

Validate each package with the [reference validator](https://github.com/agentskills/agentskills/tree/83021e2be457a9b6679148719c1f6074f0ad975e/skills-ref) using `skills-ref validate <package-directory>`. Both packages passed at the linked revision. Use the repository Python environment and, for the compatibility probe, the installed harness environments in `build/harness-env` or `CARDIOCITE_HARNESS_ENV`. The probe also requires Linux, bubblewrap with user namespaces, inotify, Node, the two installed CLI binaries and the sandbox Python environment. Run from the repository root. The temporary root below is unique and the probe refuses an existing output directory.

```bash
check_dir=$(mktemp -d build/skills-check-XXXXXXXX)
.venv/bin/python -m pytest -q -p no:cacheprovider --basetemp "$check_dir/tests" agent/.agents/skills/test_audience.py
PYTHONPATH=. .venv/bin/python agent/.agents/skills/check_compatibility.py "$check_dir/probe"
.venv/bin/ruff check --no-cache agent/.agents/skills
```

The [synthetic tests](../agent/.agents/skills/test_audience.py) include a native render with a fixed local response, wrong and missing choices, altered page mappings, claim additions, changed obligations, unsupported advice, blind judgment shape and P5 pairing. One regression test deliberately changes the eligible group while leaving literal checks unchanged. This demonstrates why all claims need independent review.

## Adapter contract

[The adapter](../agent/.agents/skills/audience_adapter.py) is a host utility beside the two packages. Installing an individual package does not require the Python utility. From repository Python code, `agent.harness.loop.load_audience_adapter()` loads it.

1. `freeze(...)` takes `question_id`, `question`, `audience`, `language`, `status`, ordered `claims`, ordered `evidence` and corresponding `images` as bytes. Each claim has exactly `text` and `pages`. Each evidence record contains `page_id` and `image_sha256`, with optional `text`, `boxes` and `delivered_sha256`. Group regions under one page. Boxes use the original image's pixel coordinates. The caller must check original files and image bounds before freezing. The adapter verifies the delivered bytes against the delivery digest, defaulting to the original digest for unchanged images.
2. `packet.provenance()` returns SHA-256 digests of the input claims, evidence and complete packet. Canonical serialization uses UTF-8, sorted object keys, compact JSON separators and unchanged array order. The packet digest alone cannot prove that the correct images reached the model. Check the actual attachment trace and model configuration too.
3. The native harness uses `render_request(packet, "without").prompt` as the common instruction for both arms. It stages the assigned files separately. The optional portable diagnostic uses `selection_prompt(packet)` and passes a raw model selection such as `{"skill":"writing-for-experts"}` or `{"skill":null}` to `render_request(packet, "with", selection=...)`. Only that body is injected. Never combine native file selection with body injection in one run.
4. `parse_render(packet, raw)` accepts one JSON object with `status` and `claims`. An abstention is exactly `{"status":"insufficient","claims":[]}`. The host may first strip a single surrounding JSON fence and must record it. Structural failures remain errors. No automatic repair is performed.
5. `review_flags(packet, result)` provides limited English and German lexical checks. For the separate P4 meaning audit, pair each completed native rewrite with its S3 source by question ID and call `review_records(source_row, render_row, judge=bounded_judge)`. The helper checks the source run, generator, input claim digest, raw output and recorded claim alignment before disclosing anonymous text pairs. For an in-memory packet, use `semantic_review(packet, raw, model=generator_name, judge=bounded_judge)`. It accepts the P5 judge interface or a replay and returns both entailment judgments per local claim ID. Record missing judgments and review failures separately. This audit is an explicit additional call by the study driver. Ordinary parsing and P5 preference scoring alone do not perform it.
