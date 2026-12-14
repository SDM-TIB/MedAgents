# Check a public release

Run the checker from the trusted project checkout with the locked Python environment active. It works offline and writes its report to standard output. It does not open the private source collection, run inference, modify a lock, or publish anything.

## Choose the payload

| Command | What it checks |
| --- | --- |
| `make check-release` | Full study, both the Git index and the current copies of tracked paths |
| `python -m infra.release_guard --inspect` | The same two snapshots during development |
| `python -m infra.release_guard --candidate "$EXPORT"` | A separate directory containing the public study files |
| `python -m infra.release_guard --scope corpus --candidate "$EXPORT"` | A separate corpus pipeline export with its own file manifest |

The default command reads staged blobs directly from Git, including forced additions. Restoring a clean working copy cannot hide a staged change. Review unstaged and untracked files before assembling the final export. The Git check covers the current index and tracked files only. It cannot certify old commits, other refs, remote objects or a subsequent archive. Check the actual export as a separate step. A candidate directory must contain only the intended deliverables, including any dotfiles. Keep the Git directory outside it.

## Interpret the report

Require exit status zero **and** `passed` equal to `true` for the intended scope. Each snapshot reports file counts, pending locks and blocked findings. A missing required lock blocks release. In development, `--inspect` tolerates missing locks alone and always reports `passed` as `false`. Invalid locks, unreadable files and content findings still produce a nonzero exit status. An incomplete scan is a failure.

The report omits matching text, machine paths and exception details. For each category, `path_ids` gives up to three examples using the first twelve hexadecimal characters of SHA-256 over the UTF-8 repository-relative path, with forward slashes and no newline. To compare a known path locally, use `printf %s README.md | sha256sum`. Review suspected matches privately. Work from a copy assembled with an approved file list. Preserve original evidence and prior locks. Follow the [rights review](RIGHTS.md) and record protocol changes in [DEVIATIONS.md](../protocols/DEVIATIONS.md).

## Corpus pipeline export

Use a fresh directory populated from the reviewed pipeline file list. The accepted layout covers the root readme, licenses, citation, Makefile, requirements, the corpus schema and catalog, pipeline scripts and prompts, model metadata and synthetic test modules. Historical directories, study runs, the benchmark and binary assets are outside this scope.

Include `manifest.sha256` at the root in UTF-8 sha256sum format. Each file except the manifest needs one lowercase SHA-256, two spaces and its relative path. The checker rejects omissions, extra entries, duplicate names, path traversal and changed bytes. An export must contain at least one payload file. This check covers the supplied code and metadata. A corpus-only pass makes no claim about completion of the study, benchmark, model selection or evaluation. Verify the manifest digest through a separate trusted channel before relying on its origin.

## Full study

- The [source inventory](sources.tsv) must match its trusted checksum. Both scopes compare nonempty files with the inventory of blocked input digests. Empty package initializers share the digest of empty transcripts and carry no source text.
- The [data notice](../LICENSE-DATA) currently withholds the four benchmark payloads pending individual review. The checker rejects them by path before opening them. The public benchmark lock must retain all four hashes, separate development and holdout digests, the catalog and P1 references. It also lets the checker detect exact renamed copies. Verifying withheld bytes belongs to the authorized private procedure. The public check cannot establish their contents.
- The five protocol checksum files must include their respective protocols. All public references are verified against the same snapshot. The checker also checks the catalog, search implementation, screening, model definitions, writing skills and evaluation files against the relevant locks. It validates the development search freeze, result table, selected model and public input digests. Hashes of private artifacts can only be checked for format.
- Generator names, families and model identifiers must agree. Both judge routes must be identifiable and independent of all generators under the family aliases in the evaluation code. Runtime model identity still needs verification in the study records.
- The only permitted binary is the exact open example image at its registered path. The two example assets, pinned [rights register](OA-rights.tsv), data notice and [credit file](OA-demo.md) must accompany one another.

Both scopes reject linked or unreadable files, private storage paths, unexpected file types and known source fingerprints. The scanner also looks for credentials, local paths, private response or trace fields, embedded files and complete source passages in common text wrappers. These pattern checks are heuristics. Edited excerpts, transformed images, obfuscated credentials and other encodings can evade detection. Synthetic examples may trigger a finding. Review all candidate content and obtain the required clearances independently. A passing result supplies an integrity check only.

Run the offline checks on synthetic fixtures with `python -m pytest -q tests/test_release_guard.py`.

### Review of the worker bootstrap

The P1 launcher contains a fixed path inside a fresh GPU container. The shell command installs the disposable public SSH key created at run time. It contains no host user location or key material. The checker recognizes that remote directory only for the reviewed path `infra/vast.py` at SHA-256 `39d1ea12b70d3c57acbef40383fe527fb56475b123369d5af46017f199c94117`. All ordinary checks for credentials, protected material and binaries remain active on the original bytes. A renamed or changed script is subject to the normal path rule. Keep the P1, P3 and P5 hashes intact.
