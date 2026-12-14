# Paper tables and provenance

This package turns verified run artifacts into the tables of the paper. It works offline, calls no model and never parses a benchmark question file. The evaluator's integrity check only hashes the locked inputs. A number reaches a table only through this path, so every printed cell can be followed back to its run, its questions and the cited page regions.

The package measures nothing itself. It formats what [P2](../protocols/P2.md) and [P5](../protocols/P5.md) runs recorded, and it refuses to format results that are incomplete, altered or mixed.

## Commands

Run from the repository root in the locked environment.

```sh
python -m paper build --spec paper/spec.json --out build/paper/v1
python -m paper check --out build/paper/v1 --spec paper/spec.json
python -m paper trace --out build/paper/v1 --table test_primary --row open_with --column "Strict success (%)"
python -m pytest -q -p no:cacheprovider paper/tests
```

| Command | What it does |
| --- | --- |
| `build` | Verifies every run named in the spec, then writes the tables, the evidence chain and `provenance.json` into a new folder. An existing folder is never replaced. A stopped build leaves nothing behind. |
| `build --draft` | Relaxes the soft guards below for a working copy. Every table then carries a `DRAFT` watermark, and `provenance.json` lists each relaxed guard. |
| `check` | Compares the written files with the digests in `provenance.json`. A copy may omit formats or the evidence chain, but every table must be present and every present file must match. With `--spec` it also rebuilds from the runs and requires identical results. |
| `trace` | Prints the exact value, source file and questions behind one cell. With `--question ID` it prints that question's claims, page regions, image digests and documents. |

Exit code 0 means success. Exit code 2 means a guard stopped the command. The message names the guard in square brackets.

## The spec

The spec is a small JSON file that names runs. It contains identifiers only, no results. See [spec.example.json](spec.example.json).

| Key | Meaning |
| --- | --- |
| `retrieval` | Include the P2 development table from `retrieval/FROZEN.yaml` and `retrieval/dev_results.tsv`. Use `{}` for the primary table alone. |
| `retrieval.figure_text_run` | Optional run folder of the separately reported BM25 figure-text channel. |
| `panels[]` | One group of arms scored on the same split under the same judge. Each panel yields its own set of tables. |
| `panels[].split` | `dev` or `test`. The split is checked against every run and printed in every caption. |
| `panels[].plan` | Required on `test`, forbidden on `dev`. The pinned administrative plan of the single registered test. |
| `panels[].arms[]` | `id`, printed `label` and the score run folder under `runs/`. On `test` the `id` is the registered arm ID. |
| `panels[].comparisons[]` | `id`, printed `label` and the comparison run folder. Both compared runs must be arms of the same panel. |
| `panels[].disclosed_attempts` | Maps any further test run of a registered arm to the reason it is not reported. |

Unknown keys are rejected, so a misspelled key cannot drop a table.

## Outputs

| File | Contents |
| --- | --- |
| `tables/<id>.tsv`, `.md`, `.tex` | The same table in three formats, with identical cell text, caption and footnotes. |
| `provenance.json` | For every cell: printed text, exact recorded value, source file and pointer, run, and the selector of its per-question rows. Also the runs with commit, seed, protocol and file digests, the plan digest, the builder's code digests and the digest of every output. |
| `evidence_chain.tsv` | One line per judged atom and located region: run, question, claim, atom, verdict, page, pixel box, image digest, document and source digest. Identifiers and digests only. |

The study edition also contains `diagnostics.json`. Its manifest pins, synthetic controls, delivery checks and page overlap counts accompany the aggregate tables. The content judge failed basic controls. Strict and content scores describe the automated pipeline only. Do not rank factual quality from them. The check rejects a missing diagnostic file when one is registered.

For the [software export](../docs/study-release.md) copy `provenance.json`, `diagnostics.json`, `evidence_chain.tsv` and the `.tsv`, `.md` and `.tex` tables to `paper/`. In the P5 v2 edition `evidence_chain.tsv` holds only its header, because the rescore removed the atom-level evidence verdicts.

Tables per panel: `<panel>_systems`, `<panel>_primary`, `<panel>_checks`, `<panel>_failures`, and with comparisons `<panel>_paired` and `<panel>_skills`. Retrieval tables: `p2_dev_retrieval` and `p2_dev_figure_text`.

Percentages have one decimal. Differences are in percentage points with a sign. Exact values stay in `provenance.json`. `†` marks an incomplete measurement and `§` a descriptive interval. Each table prints the matching footnote by itself.

## Guards

A hard guard always stops the build. A soft guard stops it unless `--draft` is given.

| Guard | Kind | Stops when |
| --- | --- | --- |
| `run-integrity` | hard | A run was aborted, an output differs from its manifest, or an input or the evaluator changed since the run. This is the evaluator's own `checked_run`. |
| `aggregate-mismatch` | hard | A summary does not follow from its per-question rows when recomputed with the evaluator's statistics. |
| `wrong-split`, `unexpected-plan` | hard | A development run enters a test table or the reverse. |
| `invalid-plan`, `plan-mismatch` | hard | The test plan is invalid, or a run was scored under another plan or on other responses. |
| `unregistered-arm`, `unregistered-comparison` | hard | A test result is not the registered arm or comparison it is printed as. |
| `comparison-outside-panel`, `unpaired-arms` | hard | A comparison uses runs that the panel does not report, or the arms do not pair. |
| `mixed-questions`, `mixed-lock`, `mixed-protocol`, `mixed-seed`, `mixed-judge`, `mixed-n` | hard | Arms of one table differ in questions, benchmark lock, protocol, seed, judge or denominators. |
| `missing-freeze`, `freeze-integrity`, `invalid-p2-table` | hard | The frozen search is absent or its two published files disagree. |
| `figure-text-unbound`, `figure-text-reference`, `figure-text-merged`, `figure-text-not-dev` | hard | The figure-text run is not tied to the frozen search, repeats a primary channel or touches the test split. |
| `unsafe-output` | hard | An output would fail the content screen of `make check-release`. |
| `output-exists`, `invalid-spec`, `missing-run` | hard | The output folder exists, or the spec is malformed or names an absent run. |
| `unreported-registered-result` | soft | The plan registers an arm or comparison that the spec leaves out. |
| `undisclosed-test-attempt` | soft | A further test run exists for a registered arm and the spec does not disclose it. |
| `mixed-commits`, `dirty-tree`, `dirty-builder` | soft | Runs come from different commits or an uncommitted tree, or the tables are built from one. |
| `generation-incomplete`, `search-mismatch` | soft | An answering run did not complete or used a search other than the frozen one. |
| `unreadable-run-header` | soft | A run folder has no readable start record, so further attempts cannot be ruled out. |

Missing judge results do not stop a build, because P5 keeps them in the denominator as failures. They are disclosed instead: the affected cells carry `†` and the table prints the footnote.

## Contract for the figure-text run

[The figure lettering protocol](../protocols/figure-ocr.md) allows one descriptive development analysis next to the frozen search. The paper reports it in its own table and never in `p2_dev_retrieval`. The run must have this shape:

1. A folder `runs/search-<phase>-…` written by `retrieval.records.run`, completed and with intact output digests.
2. A file `scores.tsv` with the columns of `retrieval/dev_results.tsv`. One row per method and stratum.
3. The digest of `retrieval/FROZEN.yaml` somewhere in `inputs_sha256` of the manifest.
4. `reference` equal to the frozen method in every row. A row for the frozen search itself is welcome.
5. Method names that differ from all primary channels and fusions.

## Limits

The tables inherit every limit of the runs. Judgments are automated and human calibration is pending. With fewer than 20 document families all intervals are descriptive. A verified table shows that the numbers follow from the recorded artifacts. It does not show that a system is correct or safe for clinical use.

The tests use invented outcomes under a temporary root. They establish software behavior only.

## Rebuild from registered receipts

When using the controller in [the study guide](../docs/study.md), omit manual run selection. The following commands accept the **name** of the separate figure-text diagnostic run without its directory prefix. Each command creates a new file and refuses to replace an earlier edition. Run in a clean, authorized checkout.

```sh
umask 077
python -m paper.register retrieval --figure-text-run "$FIGURE_RUN" --out build/search-spec.json
python -m paper build --spec build/search-spec.json --out build/paper/search
python -m paper.register screen --figure-text-run "$FIGURE_RUN" --out build/screen-spec.json
python -m paper build --spec build/screen-spec.json --out build/paper/screen
python -m paper.register dev --out build/development-spec.json
python -m paper build --spec build/development-spec.json --out build/paper/development --draft
python -m paper.register test --figure-text-run "$FIGURE_RUN" --concept-run "$CONCEPT_RUN" --audit-runs build/audit-runs.json --out build/primary-spec.json
python -m paper build --spec build/primary-spec.json --out build/paper/primary
python -m paper check --spec build/primary-spec.json --out build/paper/primary
```

The two intermediate specifications can be built as soon as the corresponding phase has finished. The development matrix reuses the originally selected S3 score from the preceding commit. Its working tables disclose the different commits. Keep those tables separate from the primary analysis. The primary specification combines the search results, all three screening candidates and the closed test matrix. It requires the complete test receipt and a matching design for all fourteen arms and eleven comparisons. Archive the exact specification under `paper/spec.json` with its approved tables and provenance only after a strict build.

For the archived edition use the shipped `paper/spec.json` directly. For a new registration, `build/audit-runs.json` maps each key in [diagnostics.SOURCES](diagnostics.py) to a run directory name without the `runs/` prefix. Recover this mapping locally from an existing specification with the following command.

```sh
python -c 'import json, pathlib; p = pathlib.Path("paper/spec.json"); d = json.loads(p.read_text())["diagnostics"]; json.dump({k:v["run"] for k,v in d.items()}, pathlib.Path("build/audit-runs.json").open("x"), indent=2)'
```

Set `CONCEPT_RUN` to the directory name under `concept_dev.run` in [edition.json](edition.json). The development concept tables report coverage and all three search conditions on each target subset. The primary table contains no concept channel. Only the aggregate coverage table stops at the source cell. For the other search tables, a custodian can trace one question to its ranked image identifiers.

## Private presentation

The private copy needs the original plan, its local illustrations and the preparation summaries in [edition.json](edition.json). The latter records digests and identifiers, never questions or reviewer text. The command checks the source, recreates the tables from their runs and verifies the denominators. Only then does it insert German result slides into a **new** file. Both the plan and all assets remain untouched. Use an ISO date for the reporting cutoff.

```sh
python -m paper.deck --as-of "$REPORT_DATE" --out ../praesentation/praesentation-ergebnisse.html \
  --tables build/paper/primary --spec build/primary-spec.json
```

Without both table arguments the copy contains only preparation results. The E and P keys jump to results and plan. Arrow keys move one slide, G toggles the overview. The file uses local illustrations with separate rights. Do not copy it to a public release.

### Local results export

Use a fresh private destination. Set the date to the date of the measurements. The technical report includes the 15 registered P2 contrasts and, when available, the figure-text diagnostic. Only the complete verified primary build can supply the main results. For a secondary development matrix the only permitted difference is reuse of the original selected S3 score from the earlier screening commit. Omit both development options to exclude this supplement.

```sh
python -m paper.report --as-of 2026-12-14 --tables build/paper/primary --spec build/primary-spec.json --dev-tables build/paper/development --dev-spec build/development-spec.json --out build/report/v1 --pdf
```

Omit `--pdf` to create only the LaTeX sources and checksum manifest. PDF mode requires a local TeX installation with acmart, Libertine, newtx and Inconsolata. The build disables shell escape, checks the output and limits the manuscript to four pages, including references. Author details, public access, ethics clearance and human calibration remain separate decisions.
