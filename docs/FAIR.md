# CardioCite resource and maintenance plan

CardioCite is a research resource for evidence-grounded questions over cardiology documents. A public inventory supports identification and integrity checks while the complete input collection requires separate authorization. The project follows the [FAIR principles](https://doi.org/10.1038/sdata.2016.18), including the possibility of [authorized access](https://www.gofair.foundation/fair-principles). This plan documents the intended deposit process. No public deposit, persistent release identifier or independent clinical validation is claimed here.

## What the counts mean

| Unit | Count | Identifier or linkage |
|---|---:|---|
| Physical source PDFs | 204 | SHA-256 of the original file |
| Original page occurrences | 2,780 | Source digest followed by `_pNNNN`, with one-based PDF position |
| Distinct WebP byte strings | 2,392 | SHA-256 of the supplied image file |
| Candidate segments | 342 | Source digest and inclusive page range in [segments.csv](../corpus/segments.csv) |
| Target documents | 230 | `doc_id` in [documents.tsv](../corpus/documents.tsv) |
| Catalog page rows | 2,415 | `page_id` in [pages.tsv](../corpus/pages.tsv) |
| Document families | 40 | `family_id` in [families.tsv](../corpus/families.tsv) |

The units answer different questions. Source PDFs are the files an authorized operator needs. Document records identify works after segmentation and duplicate handling. Page rows refer to occurrences within those works. Four sidebar records append `#insert` to the source reference because a single physical page also belongs to the main work. The underlying WebP file has no suffix of this kind. Identical images can have several occurrences. Counting only distinct image hashes would lose provenance.

## Find and identify

The [input registry](sources.tsv) covers 5,848 files and 822,644,209 bytes. Each UTF-8 TSV record contains `asset_id`, decimal `bytes`, lowercase hexadecimal `sha256` and `redistribution`. Keys identify occurrences independently of content hashes, so repeated bytes and empty files remain traceable.

| Key prefix | Count | Item |
|---|---:|---|
| `pdf:` | 204 | Original PDF keyed by its own hash |
| `webp:` | 2,780 | Original page image keyed by source occurrence |
| `transcript:` | 2,780 | Supplied Markdown transcript, including 14 empty files |
| `ocr:` | 3 | Input manifest and two distinct full-page indexes |
| `svg:` | 77 | Supplied diagram sidecars |
| `aux:` | 4 | Viewer and utility files preserved as opaque bytes |

The plain and gzip-compressed OCR indexes cover the same page identifiers with different schemas. Neither replaces the other. The registry checksum is `eac8da0ddb0bf15588f1701143000ac03db29fee85504096644450518a35a524`. An asset hash establishes byte equality. It says nothing about transcription quality, medical correctness or permission to redistribute.

## Access and reuse

From the repository root, `python3 -m corpus.pipeline.sources check` checks the inventory and links between source files, page occurrences, catalog records and families. It works without the private source collection. The [open example](OA-demo.md) provides a separate offline demonstration with [file-level attribution](OA-rights.tsv). It has no role in the benchmark.

The [rights and recovery guide](RIGHTS.md) describes authorized acquisition and byte-exact verification. The full pipeline requires the protected inputs. A user with the original PDFs alone can inspect the identifiers and source boundaries but cannot reconstruct the exact supplied images or transcripts from hashes. Restricted access is not a guarantee of availability. If access lapses, retain the metadata, version and reason for unavailability.

Every `check`, `verify` and `restore` produces a new private `runs/sources-*/` directory. A successful run contains `start.json`, `checks.json` and `manifest.json`. These record the operation, code revision when available, input and output hashes, environment, counts, elapsed time and failure status. Seed and model are null for these deterministic byte operations. Source locations and temporary authorization URLs are excluded. The [offline tests](../corpus/tests/test_sources.py) use fabricated payloads and simulated HTTPS responses. Run them with `python3 -m pytest -q corpus/tests/test_sources.py`.

## Interoperate

Use [schema.sql](../corpus/schema.sql) to interpret the catalog and [split_dedup.py](../corpus/pipeline/split_dedup.py) to rebuild the document view. The catalog TSV files have headers. The segment file uses quoted CSV. Retain identifiers as strings, including leading zeroes, and treat blank optional metadata as unknown. Do not substitute publication year, printed page number, PDF position or OCR offsets for one another. Keep the original page coordinate system and image size with any bounding box. Store model or OCR revisions with derived records.

The original supplied transcripts and the regenerated three-OCR reconciliation are separate layers. Record each derived object's input hashes, transformation, parameters and model revision. Preserve family assignments when splitting and evaluating questions. A byte match cannot rule out semantic duplication or exposure across document versions.

## Maintain and deposit

- **At each release**, the corpus maintainer verifies the inventory and family assignments on a fresh checkout. An authorized second operator repeats the private recovery and records discrepancies. The software maintainer checks the environment lock, tests, demonstration and regenerated table provenance. The rights reviewer checks the public file list and attribution. Record any uncompleted checks in the release notes.
- **For versioning**, retain immutable manifests and a changelog. A source change requires a new input digest and a new inventory version. Trace affected mappings, question evidence, frozen splits, indexes and scores before comparing versions. Mark superseded results explicitly. Preserve old identifiers and crosswalks wherever lawful.
- **For deposit**, prepare an approved archive, checksums, machine-readable metadata, creator and institution information, dates, licenses per component, access procedure, software requirements, limitations and relationships to the paper and code revision. A maintainer can [reserve a DOI with Zenodo](https://help.zenodo.org/docs/deposit/create-new-upload/) after authorization. Link the final deposited version from the citation record and paper. Verify the archive independently before announcing availability. Never deposit the private working tree.
- **At least annually and after reports of errors**, the designated maintainer should check the landing page, access route, licenses, dependencies and example. Use the repository issue tracker for non-sensitive corrections. Direct access requests and rights concerns to the host institution's designated private channel. Before deposit, identify a responsible role, working contact channel and successor. If maintenance ends, leave a notice explaining the final supported version and any unavailable components.

The [code license](../LICENSE) and [data notice](../LICENSE-DATA) apply separately. No study data receive a blanket open license through this plan.
