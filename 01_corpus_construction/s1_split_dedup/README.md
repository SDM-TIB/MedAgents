# S1 · Splitting and Deduplication

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../docs/reproduce.md).

Deterministically splits the 15 collection PDFs among the 204 input PDFs (`189 + 153 = 342` segments) and collapses `112` exact page-sequence duplicates to produce **230 unique PDFs** covering **2,392 distinct page images**.

## Structure

- **`split_dedup.py`** — High-level entry point for the S1 pipeline.
- **`lib/`** — Low-level helpers (`reconstruct.py`, `inputs.py`, `sources.py`).
- **`segments.csv`**, **`documents.tsv`**, **`pages.tsv`**, **`sources.tsv`** — Public catalog metadata and segment boundary plan.

## Usage

```bash
python -m step1.s1_split_dedup.split_dedup --check-only
python -m step1.s1_split_dedup.split_dedup --data-root data --out-dir build/corpus
```

## Study records

`records/` holds the stored catalogue build of the study (summary, checks, page lineage). See [../RECORDS.md](../RECORDS.md).
