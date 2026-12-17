"""Step 1 · S2 — Document Families Against Data Leakage (High-Level Entry Point).

Groups the 230 unique PDFs into 40 conservative document families so related works
(main guideline, supplement, focused update, translation, patient version, errata,
and split slices) never cross the development/test split boundary.

All 230 PDFs remain searchable in the corpus; families only partition questions.

Connected components are built from four provenance layers:
  1. `image_hash`       — documents sharing any exact WebP page image digest
  2. `rendered_pixel`   — documents sharing any 1100 px rendered RGB page digest
  3. `split_origin`     — documents split from the same source collection PDF
  4. `clinical_family`  — curated guideline editions, updates, and translations
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from step1.s1_split_dedup.lib.reconstruct import CURATED_CLINICAL_FAMILIES

HERE = Path(__file__).resolve().parent
FAMILIES_TSV = HERE / "families.tsv"
DOCUMENTS_TSV = HERE.parent / "s1_split_dedup" / "documents.tsv"
PAGES_TSV = HERE.parent / "s1_split_dedup" / "pages.tsv"


def verify_family_isolation(
    families_tsv: Path = FAMILIES_TSV,
    documents_tsv: Path = DOCUMENTS_TSV,
    pages_tsv: Path = PAGES_TSV,
) -> dict:
    """Verify zero cross-family leaks across shared images, pixels, and split origins."""
    with families_tsv.open(encoding="utf-8") as f:
        families = list(csv.DictReader(f, delimiter="\t"))
    with documents_tsv.open(encoding="utf-8") as f:
        documents = list(csv.DictReader(f, delimiter="\t"))
    with pages_tsv.open(encoding="utf-8") as f:
        pages = list(csv.DictReader(f, delimiter="\t"))

    doc_to_family = {d["doc_id"]: d["family_id"] for d in documents}
    family_ids = {f["family_id"] for f in families}
    if not set(doc_to_family.values()) <= family_ids:
        raise ValueError("Document references an unknown family_id")

    # Check 1 & 2: Every unique image_sha256 and rendered_sha256 stays within one family.
    by_image: dict[str, set[str]] = defaultdict(set)
    by_pixel: dict[str, set[str]] = defaultdict(set)
    for page in pages:
        fam = doc_to_family[page["doc_id"]]
        by_image[page["image_sha256"]].add(fam)
        if page.get("rendered_sha256"):
            by_pixel[page["rendered_sha256"]].add(fam)

    # Check 3: Every split document shares its family with siblings from the same source PDF.
    by_source: dict[str, set[str]] = defaultdict(set)
    for doc in documents:
        by_source[doc["source_sha256"]].add(doc["family_id"])

    image_leaks = sum(1 for fams in by_image.values() if len(fams) > 1)
    pixel_leaks = sum(1 for fams in by_pixel.values() if len(fams) > 1)
    split_leaks = sum(1 for fams in by_source.values() if len(fams) > 1)
    if image_leaks or pixel_leaks or split_leaks:
        raise ValueError(
            f"Cross-family leak detected: image={image_leaks}, pixel={pixel_leaks}, split={split_leaks}"
        )

    sizes = Counter(doc_to_family.values())
    return {
        "families": len(families),
        "multi_doc_families": sum(1 for n in sizes.values() if n > 1),
        "singleton_families": sum(1 for n in sizes.values() if n == 1),
        "documents": len(documents),
        "curated_clinical_groups": len(CURATED_CLINICAL_FAMILIES),
        "cross_family_leaks": {"image_hash": 0, "rendered_pixel": 0, "split_origin": 0},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=Path, default=FAMILIES_TSV)
    parser.add_argument("--documents", type=Path, default=DOCUMENTS_TSV)
    parser.add_argument("--pages", type=Path, default=PAGES_TSV)
    args = parser.parse_args()

    summary = verify_family_isolation(args.families, args.documents, args.pages)
    print(
        f"Verified {summary['families']} families "
        f"({summary['multi_doc_families']} multi-doc, {summary['singleton_families']} singleton) "
        f"covering {summary['documents']} documents — 0 cross-family leaks."
    )


if __name__ == "__main__":
    main()
