# Access, verification and redistribution

CardioCite separates three decisions. An operator needs authorization to obtain a particular file, authorization for the intended processing and a separate basis for any redistribution. The registry tracks the project's distribution decision. A successful integrity check establishes only that the supplied bytes match.

## Current decisions

| Component | Current project decision | Scope and evidence |
|---|---|---|
| Project software | Apache-2.0 | [Code license](../LICENSE). Keep applicable notices and check dependency terms separately. |
| Source inventory | Reviewable metadata | [sources.tsv](sources.tsv) records an opaque identifier, byte count, SHA-256 and distribution decision per asset. It contains no retrieval addresses. |
| Supplied source files | Blocked for distribution | All 5,848 input files, including the 204 original PDFs, are withheld. A per-file redistribution basis has not been established for this collection. |
| Catalog and reconstructed works | Separate metadata review. Reconstructed content blocked | The 230 catalog records identify works. Each [document](../corpus/documents.tsv) maps to a source PDF through `source_sha256`. Splitting, deduplication and shared-page regions confer no additional distribution permission. |
| Presentation page images | Published with approval, no license | The six guideline page images under `paper/presentation/img/` (ESC Guidelines for heart failure 2021, supplement, 2023 Focused Update and patient guide, © European Society of Cardiology) were approved for publication by Prof. Vidal (recorded 14 December 2026). Download stamps in the page margins were removed from three images. The release check accepts only the exact bytes pinned in `infra/release_guard.py`. The approval does not extend to the source PDFs or other pages. |
| Open example | Item-specific CC BY 4.0 | [OA-rights.tsv](OA-rights.tsv) identifies the two permitted assets by relative path and hash. The [example documentation](OA-demo.md) supplies attribution, modifications and the publisher's rights statement. The example is outside the research collection. |
| Questions, answers and evidence annotations | Published, no license yet | Publication of `benchmark/dev.jsonl`, `test.jsonl`, `evidence.tsv`, `verification.tsv`, `brink_medical_review_map.tsv`, `paper/evidence_chain.tsv` and the tables under `paper/tables/` was approved by Prof. Vidal (recorded 14 December 2026). The files and their digests are listed in `benchmark/LOCK.sha256` and the release manifest. No license has been chosen. No blanket CC BY grant applies. |
| OCR, page crops, derived indexes, embeddings, model outputs and tool traces | Private by default | Reassess source, model and provider terms and inspect for reconstructable source material or identifiers before any proposed release. |
| Expert forms and judgments | Private pending approvals | Obtain the appropriate ethics, privacy and consent decisions before recruitment or sharing. Separate reviewer identities from judgments and retain only approved fields. |

“Blocked” is a conservative repository decision when evidence is missing. It does not determine the legal status of an individual work or limit independent permissions. A DOI, an accessible web page and possession of a copy are insufficient evidence for the project to distribute that work. The [data notice](../LICENSE-DATA) identifies the exceptions. The [Apache license](https://www.apache.org/licenses/LICENSE-2.0) and [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/legalcode.en) apply only within their respective scopes.

## Recover the exact private inputs

Use a trusted checkout on Linux with Python 3.12 or later. These commands start in the repository root. They use the standard library. The source verifier never rents hardware or invokes a model.

1. Check the signed-off software version and its inventory. The code pins the SHA-256 of the entire inventory. For independent assurance, obtain the release digest from a trusted source separate from the checkout. The local pin alone cannot authenticate a modified copy of both files.
2. Obtain lawful access to the exact source editions. Use the catalog's DOI, issuing body, title, year, page boundaries and hash where available. Contact the responsible publisher, library or institutional data custodian for authorization. Do not send credentials, source files or private links in a public issue.
3. Obtain the original WebP and supplied OCR bundle separately from an authorized custodian or an authorized local backup. A new rendering can differ byte-for-byte even if it looks identical. A new OCR run is a separate experiment. Possession of the PDFs alone cannot reproduce the locked inputs.
4. Verify a complete local tree or recover a fresh copy. The parent of the destination must exist. Use a private location outside the tracked tree, or a fresh ignored `data/` in an empty checkout. Keep the existing immutable input untouched. Use a read-only mount for processing when available.

```sh
python3 -m corpus.pipeline.sources check
python3 -m corpus.pipeline.sources verify --root "$SOURCE_ROOT"
python3 -m corpus.pipeline.sources restore --local "$SOURCE_ROOT" --dest "$NEW_PRIVATE_ROOT"
python3 -m corpus.pipeline.sources verify --root "$NEW_PRIVATE_ROOT"
```

`check` requires only the public catalog and inventory. `verify` reads all supplied files, including both OCR indexes, and rejects missing, additional, altered or linked members. An explicitly selected root symlink is resolved once. The normal layout has `original-pdfs/`, `images/` and `ocr/` immediately below that root. The command checks PDF hashes, every occurrence's WebP bytes, original Markdown bytes, the private manifest, both OCR indexes and ancillary files. The ancillary viewer, script and diagram files are copied as non-executable data. Do not open or run them as part of verification.

### Recovery from individually supplied locations

A private UTF-8 TSV can replace any subset of local files. It must be a regular file owned by the operator with mode 0600 or stricter. Use two columns separated by a literal tab. The following lines illustrate the format with an intentionally unusable domain.

```tsv
asset_id	location
ocr:manifest	backup/INPUT_MANIFEST.json
ocr:index	https://archive.example.invalid/authorized/pages.jsonl
```

Keys are exact values from [sources.tsv](sources.tsv). Use an absolute local path, a path relative to the map's directory, or a directly authorized HTTPS URL. The map can remain entirely private. Do not commit it, put credentials on the command line or use public URL shorteners. Use a protected local copy when authentication requires special headers, redirects or an institutional proxy.

```sh
chmod 600 "$PRIVATE_MAP"
python3 -m corpus.pipeline.sources restore --local "$SOURCE_ROOT" --map "$PRIVATE_MAP" --dest "$NEW_PRIVATE_ROOT"
```

The map overrides the named entries. Missing keys use the authorized local tree. Omit `--local` only if every asset is explicitly mapped. Verification never guesses a location or attempts to repair a mismatch by finding another edition.

Only the map enables network access. The client uses HTTPS GET with certificate and hostname checks, validates the resolved addresses, connects to a validated global unicast address and rejects redirects, partial responses and content recoding. It sends no project credentials, cookies or uploaded files. The operator should check the origin before use. Each transfer checks the exact byte count and hash. The verified private OCR manifest determines the allowed per-page transcript directories.

Recovery creates a new 0700 directory and 0600 files. It never replaces an existing directory and removes its own partial output on handled failure. An interrupted copy may retain an `.incomplete` marker. Accept a recovered tree only after a successful full verification. If the bytes change, obtain the exact authorized snapshot or register a new version with a new inventory and repeat dependent checks. Do not weaken the existing lock.

## Release procedure

For each candidate file, record its identifier and digest, rightsholder, original source, applicable license or permission, covered region, excluded third-party material, required credit, modifications, reviewer role, decision date and evidence location. Keep contracts, correspondence and identifiers private. Have the responsible maintainer and rights reviewer check the evidence and obtain supervisory clearance. Record unresolved items as blocked.

A future [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) release may cover specifically cleared original contributions. Confirm all necessary rights before applying the license, list the exact files and hashes, give credit and state changes. Never extend the example's license to unrelated material. Require a separate decision for model weights, graph inputs, supplied transcripts and reconstructed works.

Build any publication from a positive list of approved assets. Recheck hashes and citations and inspect source excerpts, tool outputs, diagrams, hidden fields, URLs, absolute paths and identifiers. Keep the source tree, build products, raw logs, access maps and adjudication key out of the archive. A public trace may include cleared event types and opaque references after review. If a concern is reported, suspend the disputed item, preserve the private evidence, notify the responsible reviewer and issue a versioned correction or withdrawal.
