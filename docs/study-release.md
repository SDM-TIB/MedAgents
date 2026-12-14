# Export the complete study

`infra/study_release.py` assembles the public files of the complete study into a new local directory. It reads the committed snapshot, works offline and starts no model. It never uploads or publishes anything. Publication remains a separate, human decision under the [rights procedure](RIGHTS.md).

The export does not replace the [release check](release-check.md). It runs that check unchanged on the staged files and keeps nothing unless it passes.

## Run

Run from the repository root of the trusted checkout with the locked environment.

```sh
python -m infra.study_release --list
python -m infra.study_release
python -m infra.release_guard --candidate build/release/study-COMMIT/CardioCite-Study
```

| Command | What it does |
| --- | --- |
| `--list` | Prints one decision per committed path: `ship`, the reason it is withheld, or `undecided`. It also names required files that the commit lacks. It reads path names only and opens no file. |
| no option | Builds the export of `HEAD` in `build/release/study-COMMIT`, where `COMMIT` is the first twelve characters of the commit ID. |
| `--out DIR` | Builds into another new directory. It must lie below `build/`. |

Exit status 0 means the export was written, or that `--list` found a decision for every path. Status 2 means the export stopped and wrote nothing. `--list` returns 1 when a path is undecided or a required file is absent. An existing directory is never replaced.

## Before you start

1. Commit everything that belongs to the release. The export reads Git objects of `HEAD`. Untracked, ignored and uncommitted files cannot enter it.
2. Keep the checkout at that commit. Every exported file must have the same bytes in the working copy, so the checker that runs is the checker that ships.
3. Complete the study. The files in the next section are mandatory.

## Required files

The export stops when one of these files is absent from the commit.

| Group | Files |
| --- | --- |
| Locks | `benchmark/LOCK.sha256` and the checksum lists `P1`, `P1-compare`, `P1-design`, `P1-figures`, `P1-merge`, `P1-native`, `P2`, `P3`, `P4`, `P5`, `captions`, `figure-ocr` and `umls-dev` under `protocols/` |
| Development decisions | `retrieval/FROZEN.yaml`, `retrieval/dev_results.tsv`, `agent/models/SELECTED.yaml` |
| Study pipeline | `infra/study_design.py`, `infra/study_run.py`, `infra/study_eval.py` |
| Paper tables | `paper/provenance.json` with a `verified` status. An edition with controls also requires matching `paper/diagnostics.json`, `paper/spec.json` and all pinned table modules. |
| Project files | `README.md`, `LICENSE`, `LICENSE-DATA`, `Makefile`, `pyproject.toml`, `uv.lock` |
| Rights and checks | `docs/sources.tsv`, `docs/RIGHTS.md`, `docs/release-check.md`, `docs/reproduction.md`, this guide, `infra/release_guard.py`, `infra/study_release.py` |

The release check adds its own requirements, such as the four model files, both judge definitions and the catalog.

## The positive list

Every committed path needs exactly one decision. A path with no decision stops the export. The lists are constants in `infra/study_release.py`.

| Accepted | Rule |
| --- | --- |
| Python modules and `README.md` files | Below `agent`, `benchmark`, `corpus`, `demo`, `eval`, `infra`, `paper`, `retrieval` or `tests`, in visible directories |
| Prose | `docs/*.md` and `protocols/*.md` |
| Checksum lists | `protocols/*.sha256` |
| Published tables | `paper/tables/*.tsv` and `paper/tables/*.md` |
| Audience skills | The two `SKILL.md` files and the Python modules in `agent/.agents/skills/` |
| Every other file | Named individually in `SHIPPED_BY_NAME`. This covers configuration, prompts, requirements, the catalog, the open example and the two development decisions. |

A new data or configuration file therefore needs a visible, reviewed line before it can ship.

| Withheld | Reason |
| --- | --- |
| `benchmark/dev.jsonl`, `test.jsonl`, `evidence.tsv`, `verification.tsv` | Clearance pending. The data notice withholds them. |
| `evaluation/` | Upstream BRINK material outside the study software |
| `Experiment-Log.md` | Working log. Release needs an individual review. |
| `paper/evidence_chain.tsv` | Holds benchmark identifiers. Separate rights decision. |
| `paper/tables/*.tex` | Belongs to the manuscript. The release check accepts no `.tex` file. |

A withheld path wins over the positive list. Its blob is never read. A positive-list file that shares the Git object of a benchmark payload is refused before any file is opened.

## What the export checks

The steps run in this order. The first failure stops the export.

1. Every committed path has a decision, and all required files are present.
2. Each selected entry is a regular file with a publishable path. Links and submodules are refused.
3. The working copy holds the same bytes as the commit for every selected file.
4. Every exported checksum list holds inside the export. Only the four lines for the withheld benchmark payloads stay unverified.
5. The files are staged with a `manifest.sha256` that lists each of them.
6. The unchanged release check passes on the staged directory in full scope, with no pending lock and no finding.
7. The published tables match `paper/provenance.json`, and their status is `verified`. Draft tables do not ship.
8. The archive is written from the checked files and read back.

## Output

| File | Contents |
| --- | --- |
| `CardioCite-Study/` | The exported files and `manifest.sha256` |
| `CardioCite-Study.zip` | The same files with sorted names, a fixed timestamp and no compression |
| `archive.sha256` | Digest of the archive |
| `checks.json` | Commit, file count, both digests, the number of withheld paths per reason, the table report and the report of the release check |

The same commit always yields the same bytes. The executable bit of a script is preserved. Nothing else of the file mode is.

## Verify an export

```sh
sha256sum --check archive.sha256
cd CardioCite-Study
sha256sum --quiet --check manifest.sha256
sha256sum --quiet --check --ignore-missing benchmark/LOCK.sha256
```

Run the release check from a trusted checkout. Obtain the manifest digest through a separate trusted channel before relying on the origin of an export.

To exercise the software in the unpacked folder, follow the [installation requirements](../README.md#verify-the-checkout-offline). With a populated uv cache, the following commands work without network access, Git history, study credentials or private inputs.

```sh
UV_OFFLINE=1 make setup-tests
.venv/bin/python -m paper check --out paper
make check-study check-paper check-offline
sha256sum --quiet --check manifest.sha256
```

The sandbox environment and test outputs are local additions. Keep the original ZIP intact for distribution review.

The benchmark lock names the four withheld files. A plain `sha256sum --check` reports them as missing, and so does `make check-step1`. Verifying those bytes belongs to the authorized private procedure.

## Limits

A successful export is an integrity result. It shows that the files come from one commit, match their locks and pass the pattern checks. It grants no right to distribute anything and replaces no review. The pattern checks are heuristics, as the [release check](release-check.md) explains. Inspect the directory and obtain the required clearances before any publication.

The export cannot rerun the study. Reproduction levels B and C in the [reproduction guide](reproduction.md) need private run folders and source files that are never part of it.

Change a decision only through a reviewed edit of the lists, following the [rights procedure](RIGHTS.md). Do not weaken a check to make an export pass. Record protocol changes in [DEVIATIONS.md](../protocols/DEVIATIONS.md).

## Tests

```sh
python -m pytest -q tests/test_study_release.py
```

The tests build a fabricated repository in a temporary directory. They open no study file.
