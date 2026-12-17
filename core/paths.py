"""Repository locations of the shared catalog files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG_REL = {
    "segments.csv": "step1/s1_split_dedup/segments.csv",
    "documents.tsv": "step1/s1_split_dedup/documents.tsv",
    "pages.tsv": "step1/s1_split_dedup/pages.tsv",
    "families.tsv": "step1/s2_document_families/families.tsv",
    "schema.sql": "step1/s5_corpus_structure/schema.sql",
}
CATALOG = {name: ROOT / rel for name, rel in CATALOG_REL.items()}


def catalog(name: str) -> Path:
    """Return the path of a catalog file by its original file name."""
    return CATALOG[name]
