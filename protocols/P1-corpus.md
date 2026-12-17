# Protocol P1: Corpus Reconstruction, Deduplication, and Conservative Family Assignment (230 Unique WebP Sequences)

- **Protocol ID:** `P1-sequences`
- **Version:** `1.0.0`
- **Status:** Executed and verified (`runs/sequences-20261213T204059Z-5a48029e6b16`)
- **Scope:** Standalone deterministic reconstruction of the 230 unique WebP-sequence PDF catalog from immutable local inputs (`data/`) and the public numeric segment boundary plan (`corpus/segments.csv`), producing the four-table relational database (`corpus/schema.sql`, with `page_ocr` intentionally empty), complete 2,780-occurrence lineage, shared-page primary/secondary cross-references, and conservative anti-leakage document families.

---

## 1. Immutable Inputs and Public Segment Plan

Reconstruction runs fully offline using only the immutable local inventory and tracked public metadata files:

- **Pre-check:** `python3 check_inputs.py` -> `Images + OCR + manifest OK 2780 PDFs 204 missing 0`
- **Immutable local inputs (read-only under `data/`, excluded from Git):**
  - `data/original-pdfs/` — 204 cardiology PDFs, each verified byte-for-byte against its 64-character SHA-256 filename.
  - `data/images/` — 2,780 page WebP images (`<source_sha256>_p<NNNN>.webp`) representing 2,392 distinct WebP SHA-256 digests and 2,391 distinct 1100 px rendered RGB digests.
  - `data/ocr/pages.jsonl` (`sha256: 0397b1acc9174305d7c1e9e7cf2dd48fa25d1bf229ef710054c695719fd07a79`) — optional read-only input used only for DOI extraction and patient-portal detection.
- **Public tracked inputs (under `corpus/`):**
  - `corpus/schema.sql` (`sha256: ba64fcb586725d612d6d1ed6b1b334c725362d9a26790c1e31f2ddfafc1e29c6`) — four-table SQLite schema (`families`, `documents`, `pages`, `page_ocr`).
  - `corpus/segments.csv` (`sha256: dd9a1e6dbdf7e5575f6c292fbadc1c6b926ff43444e77fe06276571d1132a5c5`) — public numeric segment boundary plan defining all 342 candidate segments (`source_sha256`, 1-based `page_start`..`page_end`, `segment_role`, `ends_shared`, 1100 px sidebar region coordinates for shared-page inserts, and non-protected bibliographic metadata). Contains zero PDFs, page images, or body OCR text.

---

## 2. Empirical Reconstruction (204 Source PDFs -> 230 Unique WebP Sequences)

All 342 candidate segments in `corpus/segments.csv` are validated against the 204 source PDFs:
- The 338 non-insert segments form an exact, gapless, non-overlapping partition of all 2,780 source page occurrences.
- The 4 sidebar `insert` segments each reference a single shared end page (`ends_shared = 1`) with an explicit 1100 px bounding box.

For every segment, the ordered WebP sequence digest is computed directly from `data/images/` as `SHA-256(concat(raw_bytes(webp_sha256_i)))`. Grouping the 342 segments empirically by exact ordered WebP sequence yields **230 distinct canonical PDFs** with no forced count and no invented sources:

| Category | Count | Pages | Basis | Details |
|---|---:|---:|---|---|
| Unmodified standalone original PDFs | 193 | 2,219 | Measurement | Copied byte-identically (`doc_id == source_sha256`); standalone originals always win tiebreak over compilation slices. |
| Deterministically split publisher/booklet segments | 32 | 187 | Measurement | 4 JACC errata splits (`58f8499` pp. 1–130 & 131–132; `f31eeb9` pp. 1–5 & 6–7) + 28 AHA Discharge Packet units (`0a5b07262fb6`, 48 pp. total). |
| Deterministically split WebP-distinct compilation slice | 1 | 5 | Measurement | `30472531b3` pp. 6–10 (*Implanting an ICD*) shares exact 1100 px RGB pixels with `f4bfee74bb` pp. 1–5, differing only in lossy WebP bytes on page 4 (`c508c1bde03f...` vs `963d0a49a210...`). Both are preserved as distinct WebP sequences inside the same family (`patient-myrhythmdevice`). |
| Deterministically split shared-page sidebar inserts | 4 | 4 | Measurement | Single-page slices for the 4 German DGK *Der Kardiologe* `Fachnachrichten` sidebars (`01be9f0` p20, `14674ef` p10, `41d6515` p13, `c84279c` p16), paired with explicit 1100 px region coordinates. |
| **Total canonical catalog** | **230** | **2,415** | **Measurement** | **193 unmodified + 37 deterministic splits.** |

### Exact Composition and Page Accounting

- **By schema `doc_role`:** `178` `main`, `45` `part` (`41` standard parts + `4` shared-page sidebar inserts), `2` `correction`, `5` `frame` (*Journal of Cardiac Failure* Vol. 16 No. 6 editorial pages).
- **By `type`:** `147` `patient`, `33` `statement`, `30` `guideline`, `13` `article`, `7` `other`.
- **By `lang`:** `164` `en`, `66` `de`.
- **Source-occurrence accounting (2,780 occurrences):**
  - `2,219` `canonical_unmodified` + `192` `canonical_split` + `369` `exact_webp_duplicate` (from the 112 exact-WebP compilation slices) = **`2,780` rows** in `page_lineage.tsv`.
- **Canonical page accounting (2,415 rows in `pages`):**
  - Covers **2,392 / 2,392 (100%)** unique source WebP SHA-256 digests directly in `pages` and `id_lookup.json`.
  - Covers **2,391 / 2,391 (100%)** unique 1100 px rendered RGB digests directly in `pages`.
  - The 23 repeated page rows beyond the 2,392 unique WebP images consist of: `12` identical blank OUP watermark pages (`c64833b8bc` pp. 18–30), `2` blank spacer pages (`0a5b07262fb6`), `1` shared German footer page (`001e8c5a` p2 and `34b7c180` p2), `4` identical WebP pages shared between `f4bfee7` pp. 1,2,3,5 and `3047253` pp. 6,7,8,10, and `4` shared end pages of the DGK sidebar inserts.

---

## 3. Shared-Page Primary and Secondary Reference Policy

Four German DGK reprints carry a *Der Kardiologe* `Fachnachrichten` sidebar column on the same physical last page as the main paper (`01be9f0` p20, `14674ef` p10, `41d6515` p13, `c84279c` p16):

- **Primary assignment:** In `page_lineage.tsv`, `page_lineage.jsonl`, and `id_lookup.json`, each of the 4 source page occurrences resolves primarily to the **main work** (`canonical_unmodified`).
- **Additional references:** The corresponding 1-page sidebar insert PDF page (`<insert_doc_id>_p0001`) is recorded in `page_lineage.tsv` (`additional_canonical_page_ids`), `id_lookup.json` (`additional_page_ids`), `shared_page_references.json`, and `insert_regions.json` (with exact 1100 px pixel bounding boxes).
- **Strict schema compatibility (`corpus/schema.sql`):**
  - `documents.doc_role` maps `segment_role = 'insert'` to `'part'` (preserving the schema enum `main | part | correction | frame`), and sets `doi = NULL` so bibliography/cited DOIs printed on the shared page are never misattributed to the sidebar blurb.
  - `pages.source_page_id` keeps `<source_sha256>_p<NNNN>` on the primary main-work page and uses `<source_sha256>_p<NNNN>#insert` on the secondary insert page, satisfying `UNIQUE` and `length > 66` while retaining exact `source_sha256`, `source_page_num`, `image_sha256`, and `rendered_sha256`.

---

## 4. Deterministic PDF Splitting and Render-Fidelity Safeguard

- **Canonical tiebreak:** Unmodified standalone original PDFs always take precedence over compilation slices, followed by non-insert segments, then lexicographical `(source_sha256, page_start)`.
- **Deterministic split serialization:** All 37 split PDFs are created via PyMuPDF `doc.select(range(start_1 - 1, end_1))` with cleared timestamps (`creationDate = ""`, `modDate = ""`), fixed producer tag (`CardioCite-P1-split_dedup-1.0.0`), and `tobytes(garbage=4, deflate=True, clean=False, no_new_id=True)`.
- **Measured verification:**
  - Double-execution byte-identity check: **0 / 37** mismatches (`split_pdf_determinism_verified = true`).
  - Pixel-exact 1100 px RGB comparison across all 196 pages of all 37 split PDFs against their immutable source PDFs: **0 / 196** mismatches (`split_pdf_render_fidelity_verified = true`).
- **Printed page labels (measurement vs. heuristic):**
  - `pdf_label_distinct` (`1,222` pages) and `pdf_label` (`192` pages): directly read from PDF `/PageLabels` (measurement).
  - `monotonic_margin` (`536` pages): conservative heuristic accepted only on documents with ≥ 4 pages where a constant non-zero arithmetic offset appears in the top/bottom 12% margin on ≥ 50% of pages (≥ 3 pages), emitted only where verified on the page (`66f14f76..._p0022` -> `"3620"`).
  - `none` (`465` pages): stored as `NULL` rather than inferred.

---

## 5. Conservative Anti-Leakage Family Assignment

Document families (`families`) are formed as connected components over the 230 canonical documents combining four provenance layers:

1. **`image_hash`** (measurement): Shared exact WebP SHA-256 across canonical documents (links `001e8c5a` <-> `34b7c180`, `f4bfee7` <-> `3047253:6-10`, and each DGK main paper <-> its shared-page sidebar insert).
2. **`rendered_pixel`** (measurement): Shared exact 1100 px RGB pixel hash across canonical documents.
3. **`split_origin`** (measurement): Documents split from the same source PDF (links JACC main <-> correction, all 28 AHA Discharge Packet units, and each DGK main <-> insert).
4. **`manual_curated`** (conservative bibliographic and patient-portal grouping): 13 curated clinical guideline/statement series (`esc-hf`, `hfsa-2010-jcf`, `va-scd-guidelines`, `aha-acc-hf`, `dgk-mri-cied`, `cied-monitoring`, `icd-shocks`, `cied-deactivation-eol`, `covid-hf`, `sports-altitude-exercise`, `cardiac-rehab-eapc`, `depression-psychosocial-hf`, `influenza-cvd-aha`) plus 5 patient-education portal families (`patient-heartfailurematters`, `patient-cardiosmart`, `patient-myrhythmdevice`, `patient-aha`, `patient-herzmedizin`).

**Result:** **40 conservative families** (`19` multi-document families covering `209` documents + `21` standalone singleton families). Zero cross-family `image_hash`, `rendered_pixel`, or `split_origin` leaks (`0`, `0`, `0`).

---

## 6. Schema, Output Layout, and Release Boundary

- **Public tracked files (`corpus/`):** `schema.sql`, `segments.csv`, `pipeline/split_dedup.py` (metadata, numeric segment boundaries, and SHA-256 digests only; zero protected PDFs, images, or body OCR).
- **Local derived build outputs (`build/corpus/`, gitignored):**
  - `families.tsv` (`40` rows), `documents.tsv` (`230` rows), `pages.tsv` (`2,415` rows)
  - `corpus.sqlite` — exact four tables from `corpus/schema.sql` (`PRAGMA foreign_keys = ON`, `PRAGMA integrity_check = ok`, `PRAGMA foreign_key_check = empty`, `page_ocr = 0`)
  - `pdfs/<doc_id>.pdf` — 230 deterministic PDFs
  - `page_lineage.tsv` / `page_lineage.jsonl` — all 2,780 source occurrences with primary main-work assignment and `additional_canonical_page_ids`
  - `id_lookup.json`, `insert_regions.json`, `shared_page_references.json`, `manifest.json`
- **Immutable run log (`runs/sequences-20261213T204059Z-5a48029e6b16/`, gitignored):** `manifest.json`, `checks.json`, `family_edges.jsonl`, `summary.json`.

---

## 7. Verification Invariants and Explicit Caveats

All 19 automated invariants in `runs/sequences-20261213T204059Z-5a48029e6b16/checks.json` passed (`all_checks_passed = true`).

### Explicit Caveats

1. **Journal editorial frames (`5` PDFs, `7` pages):** *Journal of Cardiac Failure* Vol. 16 No. 6 editorial framing pages are retained with `doc_role = 'frame'` and `type = 'other'` for lossless accounting; downstream analyses may filter `doc_role != 'frame'` when appropriate.
2. **Exact rendered-pixel pair differing only in WebP compression (`1` pair, `5` pages):** `30472531b3` pp. 6–10 and `f4bfee74bb` pp. 1–5 are both retained to preserve all 230 unique WebP sequences and all 2,392 source WebP hashes; both sit in `patient-myrhythmdevice` to prevent train/dev/test leakage.
3. **Shared-page sidebar inserts (`4` PDFs, `4` pages):** Each 1-page insert PDF carries the full shared physical page so 1100 px pixel fidelity holds identically; the sidebar crop is specified by `region_box_px` in `corpus/segments.csv`, `insert_regions.json`, and `shared_page_references.json`, and each insert shares its parent document's family.
4. **Nullable publication years (`90 / 230` documents):** Undated web-exported patient materials have `year = NULL` rather than estimated years.
5. **Conservative family curation:** Manual grouping prevents known revision, issue, template, and portal leakage, but is not exhaustive against unlinked cross-language paraphrases; any later family merge must be recorded as a versioned deviation.

---

## 8. Entry Point and Reproducible Run Record

- **Pre-check:** `python3 check_inputs.py` (against the immutable `data/` inventory)
- **Standalone execution:** `.venv/bin/python corpus/pipeline/split_dedup.py` (or `uv run corpus/pipeline/split_dedup.py`; pass `--tracked-tsv-dir corpus` if mirroring tracked TSVs)
- **Verified run directory:** `runs/sequences-20261213T204059Z-5a48029e6b16/`
  - **Git commit:** `51589c5071ba121f12d04edee68010e1c84a6f15`
  - **Runtime:** `72.835 s` on 8-core `x86_64` Linux (Python `3.12.16`, PyMuPDF `2.2` / MuPDF `1.28.6`, Pillow `13.0.0`, SQLite `3.54.1`)
  - **PDF bundle manifest SHA-256:** `5a48029e6b16a1a707b9229275a496fc5a5c2b7b793347d22bd038b4f7b12567`
  - **Input & output SHA-256 checksums:**
    - `corpus/schema.sql`: `ba64fcb586725d612d6d1ed6b1b334c725362d9a26790c1e31f2ddfafc1e29c6`
    - `corpus/segments.csv`: `dd9a1e6dbdf7e5575f6c292fbadc1c6b926ff43444e77fe06276571d1132a5c5`
    - `corpus/pipeline/split_dedup.py`: `e08454a327fa3f8e21f0d7eeddab68b3d251374ba9b5af39caec68406419bde3`
    - `build/corpus/families.tsv`: `a02c6d5d3361ea58873f38d69afdcef2aea0d3f3a0340deffb0cdf642ca065c1`
    - `build/corpus/documents.tsv`: `01ef2d682d23282b5d974b1b7e2bfa48f319646ec9de902fae641552be8a0713`
    - `build/corpus/pages.tsv`: `6dc56c89731e9a7a64f409b432c570b5c57d8c4a5ed3972410b221b2e603e28e`
    - `build/corpus/corpus.sqlite`: `f86fe7e3c6fe24fd6a64122e026b3e7b16421772c91208397d81ea47cc8f090d`
    - `build/corpus/page_lineage.tsv`: `a5035f097a4936cdf36cbdc64517dc94d1525315c346a05978b07c30eff5b2c8`
    - `build/corpus/id_lookup.json`: `76ca3ab1661219d9186edfb1b32e96ab9d2c9f0b1e134e4cb4e3c458c467ab9f`
    - `build/corpus/shared_page_references.json`: `7d046a1b5cf75c970da5fd4e923919d0602f50228294c74c8e66e9df1ff8838c`
    - `build/corpus/insert_regions.json`: `2065de3d5bfc4d4d4af88b0e22d12959102210ec536e061680382999a66d3f57`
