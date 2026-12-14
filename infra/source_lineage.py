"""Verify physical PDF pages, catalogue occurrences, duplicate pages and shared inserts.

Work only with the archived files. The check neither renders a new image nor
uses the builder's deduplication code. The projected page rectangles are checked
separately in infra.evidence_check.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

import pymupdf
from PIL import Image

from retrieval.records import digest, read, require

MANIFEST = "build/corpus/manifest.json"
LINEAGE = "build/corpus/page_lineage.tsv"
SOURCES = "docs/sources.tsv"
DOCUMENTS = "corpus/documents.tsv"
PAGES = "corpus/pages.tsv"
INPUTS = (MANIFEST, LINEAGE, SOURCES, DOCUMENTS, PAGES)
DIGEST = re.compile("[0-9a-f]{64}")


def tsv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def indexed(rows, key: str) -> dict:
    items = {}
    for row in rows:
        value = row[key]
        require(value and value not in items, f"Empty or repeated {key}")
        items[value] = row
    require(items, f"Empty input for {key}")
    return items


def check_file(path: Path, entry: dict) -> None:
    require(
        path.is_file() and path.stat().st_size == int(entry["bytes"]) and digest(path) == entry["sha256"],
        "A required file differs from its inventory",
    )


def page_id(owner: str, position: int) -> str:
    return f"{owner}_p{position:04d}"


def physical_sources(root: Path) -> tuple[dict, dict]:
    """Derive the expected occurrence set from PDF lengths, including removed copies."""
    assets = indexed(tsv(root / SOURCES), "asset_id")
    lengths, images = {}, {}
    for key, entry in assets.items():
        if not key.startswith("pdf:"):
            continue
        sha = key.removeprefix("pdf:")
        require(DIGEST.fullmatch(sha) and sha == entry["sha256"], "Invalid PDF identifier")
        path = root / "data/original-pdfs" / f"{sha}.pdf"
        check_file(path, entry)
        with pymupdf.open(path) as pdf:
            require(pdf.is_pdf and len(pdf) > 0, "Invalid source PDF")
            lengths[sha] = len(pdf)
        for n in range(1, lengths[sha] + 1):
            pid = page_id(sha, n)
            image = root / "data/images" / f"{pid}.webp"
            asset = assets.get(f"webp:{pid}")
            require(asset, "Unregistered original page image")
            check_file(image, asset)
            with Image.open(image) as webp:
                require(webp.format == "WEBP" and webp.n_frames == 1, "Expected a single WebP image")
                images[pid] = (asset["sha256"], webp.size)
    require(lengths and images, "No physical inputs")
    require(
        {k.removeprefix("webp:") for k in assets if k.startswith("webp:")} == images.keys(),
        "The registered WebP inventory differs from the original PDF positions",
    )
    return lengths, images


def verify_documents(root: Path, lengths: dict, images: dict) -> tuple[dict, dict]:
    """Keep the one-based work position separate from the position in its original PDF."""
    docs = indexed(tsv(root / DOCUMENTS), "doc_id")
    pages = indexed(tsv(root / PAGES), "page_id")
    count = 0
    for key, doc in docs.items():
        source = doc["source_sha256"]
        start, end = int(doc["source_page_start"]), int(doc["source_page_end"])
        require(source in lengths and 1 <= start <= end <= lengths[source], "Invalid PDF interval")
        require(
            DIGEST.fullmatch(key) and doc["pdf_relpath"] == f"pdfs/{key}.pdf", "Invalid work identifier"
        )
        path = root / "build/corpus" / doc["pdf_relpath"]
        require(digest(path) == key, "Changed work PDF")
        with pymupdf.open(path) as pdf:
            require(
                pdf.is_pdf and len(pdf) == end - start + 1 == int(doc["page_count"]), "Wrong work length"
            )
        for pos, original in enumerate(range(start, end + 1), 1):
            count += 1
            page = pages.get(page_id(key, pos))
            physical = page_id(source, original)
            require(
                page
                and page["doc_id"] == key
                and int(page["page_num"]) == pos
                and page["source_sha256"] == source
                and int(page["source_page_num"]) == original
                and page["source_page_id"] in {physical, physical + "#insert"},
                "Work position and source position disagree",
            )
            sha, size = images[physical]
            require(
                page["image_relpath"] == f"data/images/{physical}.webp"
                and page["image_sha256"] == sha
                and (int(page["width_px"]), int(page["height_px"])) == size,
                "Wrong image identity or dimensions",
            )
    require(count == len(pages), "Unassigned catalogue page")
    return docs, pages


def verify_occurrences(rows, images: dict, docs: dict, pages: dict) -> Counter:
    """Collapse aliases only after checking every original occurrence against its representative."""
    mapping = indexed(rows, "source_page_id")
    require(mapping.keys() == images.keys(), "Incomplete source occurrence mapping")
    aliases, assigned, counts = Counter(), Counter(), Counter()
    for physical, link in mapping.items():
        pid = link["canonical_page_id"]
        page = pages[pid]
        doc = docs[page["doc_id"]]
        original = physical == page["source_page_id"]
        require(
            physical == page_id(link["source_sha256"], int(link["source_page_num"]))
            and link["is_canonical_source"] == str(int(original))
            and link["source_image_sha256"] == images[physical][0] == link["canonical_image_sha256"]
            and link["canonical_image_sha256"] == page["image_sha256"]
            and link["rendered_sha256"] == page["rendered_sha256"]
            and link["canonical_doc_id"] == page["doc_id"]
            and link["canonical_page_num"] == page["page_num"]
            and link["family_id"] == doc["family_id"]
            and link["canonical_pdf_relpath"] == doc["pdf_relpath"]
            and link["canonical_image_relpath"] == page["image_relpath"],
            "Source mapping changed identity",
        )
        if original:
            assigned[pid] += 1
        else:
            aliases[pid] += 1
            counts["duplicate_occurrences"] += 1
        extra = link["additional_canonical_page_ids"]
        for other in extra.split(";") if extra else ():
            require(pages[other]["source_page_id"] == physical + "#insert", "Unrelated shared insert")
            assigned[other] += 1
            counts["shared_inserts"] += 1
    require(assigned == Counter(dict.fromkeys(pages, 1)), "Duplicate or missing page assignment")
    require(
        all(int(p["source_aliases_count"]) == aliases[k] for k, p in pages.items()), "Wrong alias count"
    )
    return counts


def verify(root: Path) -> tuple[dict, dict]:
    outputs = read(root / MANIFEST)["outputs"]
    for name in (DOCUMENTS, PAGES, LINEAGE):
        check_file(root / name, outputs[name])
    lengths, images = physical_sources(root)
    docs, pages = verify_documents(root, lengths, images)
    counts = verify_occurrences(tsv(root / LINEAGE), images, docs, pages)
    return pages, {
        "original_pdfs": len(lengths),
        "original_positions": len(images),
        "unique_webp_files": len({sha for sha, _ in images.values()}),
        "representative_pdfs": len({d["source_sha256"] for d in docs.values()}),
        "documents": len(docs),
        "catalogue_positions": len(pages),
        **counts,
    }
