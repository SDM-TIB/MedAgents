# S2 · Document Families Against Data Leakage

Groups the 230 unique PDFs into **40 conservative document families** (19 multi-document families covering 209 works + 21 singletons) across four provenance layers (`image_hash`, `rendered_pixel`, `split_origin`, and curated clinical editions/translations).

## Structure

- **`assign_families.py`** — High-level entry point that documents the four family layers and verifies zero cross-family leaks across `families.tsv`, `documents.tsv`, and `pages.tsv`.
- **`families.tsv`** — Complete family registry for all 230 works.

## Usage

```bash
python -m step1.s2_document_families.assign_families
```

## Study records

`records/` holds the family edges and checks of the study build. See [../RECORDS.md](../RECORDS.md).
