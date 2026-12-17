"""Step 1 · S1 — Splitting and Deduplication (High-Level Entry Point).

Transforms the 204 source cardiology PDFs into 230 unique canonical PDFs covering
2,392 distinct page images, with full deterministic page-level lineage:

    204 source PDFs (189 standalone + 15 collection PDFs)
      -> 342 segments (189 standalone + 153 extracted via segments.csv)
      -> -112 exact duplicates (identical ordered WebP page-image digests)
      = 230 unique PDFs (2,415 catalog page rows, 2,392 unique page images)

All low-level PDF serialization, SHA-256 verification, and SQLite export helpers
live in `step1/s1_split_dedup/lib/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from step1.s1_split_dedup.lib import reconstruct, sources

HERE = Path(__file__).resolve().parent
SEGMENTS_PLAN = HERE / "segments.csv"
SOURCE_INVENTORY = HERE / "sources.tsv"
SCHEMA_SQL = HERE.parent / "s5_corpus_structure" / "schema.sql"


def run_split_and_dedup(
    *,
    data_root: Path,
    out_dir: Path,
    segments_csv: Path = SEGMENTS_PLAN,
    schema_sql: Path = SCHEMA_SQL,
) -> int:
    """Execute the deterministic four-stage S1 pipeline.

    1. Verify input integrity against the source inventory (`sources.tsv`).
    2. Partition the 204 source PDFs into 342 candidate segments using `segments.csv`.
    3. Compute the ordered WebP sequence digest per segment and collapse exact
       duplicates (standalone originals always win tiebreaks) -> 230 unique PDFs.
    4. Serialize deterministic split PDFs and write `documents.tsv`, `pages.tsv`,
       `families.tsv`, page lineage, and the initial `corpus.sqlite` skeleton.
    """
    argv = [
        "--data-root",
        str(data_root),
        "--segments",
        str(segments_csv),
        "--schema",
        str(schema_sql),
        "--out-dir",
        str(out_dir),
    ]
    return reconstruct.main(argv)


def verify_source_inventory() -> None:
    """Verify the public catalog and SHA-256 inventory without reading private PDFs."""
    sources.check()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="Local immutable inputs (original-pdfs/, images/)")
    parser.add_argument("--out-dir", type=Path, default=Path("build/corpus"), help="Destination for reconstructed catalog")
    parser.add_argument("--check-only", action="store_true", help="Verify public catalog and source inventory only")
    args = parser.parse_args()

    if args.check_only:
        verify_source_inventory()
        print("Catalog and source inventory verified.")
        return 0
    return run_split_and_dedup(data_root=args.data_root, out_dir=args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
