"""Two identical source images, a one-page work and a separate insert on its page."""

import csv
import hashlib
import json

import pymupdf
import pytest
from PIL import Image

from infra import source_lineage as lineage


def pdf(folder, title, pages):
    with pymupdf.open() as document:
        for _ in range(pages):
            document.new_page(width=120, height=180)
        document.set_metadata({"title": title})
        data = document.tobytes(no_new_id=True)
    sha = hashlib.sha256(data).hexdigest()
    (folder / f"{sha}.pdf").write_bytes(data)
    return sha


def save(path, records):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0], delimiter="\t")
        writer.writeheader()
        writer.writerows(records)


def entry(path):
    return {"sha256": lineage.digest(path), "bytes": path.stat().st_size}


def bind(root):
    outputs = {k: entry(root / k) for k in (lineage.DOCUMENTS, lineage.PAGES, lineage.LINEAGE)}
    (root / lineage.MANIFEST).write_text(json.dumps({"outputs": outputs}))


@pytest.fixture
def inventory(tmp_path):
    root = tmp_path
    for folder in ("docs", "corpus", "build/corpus/pdfs", "data/images", "data/original-pdfs"):
        (root / folder).mkdir(parents=True)
    original = root / "data/original-pdfs"
    local = root / "build/corpus/pdfs"
    source = pdf(original, "Original", 2)
    main = pdf(local, "Work", 1)
    insert = pdf(local, "Inset", 1)
    first, second = (f"{source}_p{i:04d}" for i in (1, 2))
    assets = [{"asset_id": f"pdf:{source}", **entry(original / f"{source}.pdf")}]
    for identifier in (first, second):
        image = root / "data/images" / f"{identifier}.webp"
        Image.new("RGB", (101, 57), "white").save(image)
        assets.append({"asset_id": f"webp:{identifier}", **entry(image)})
    save(root / lineage.SOURCES, assets)
    image_hash = assets[1]["sha256"]
    image_path = f"data/images/{second}.webp"
    documents, pages = [], []
    for key in (main, insert):
        documents.append(
            {
                "doc_id": key,
                "pdf_relpath": f"pdfs/{key}.pdf",
                "page_count": 1,
                "source_sha256": source,
                "source_page_start": 2,
                "source_page_end": 2,
                "family_id": "family",
            }
        )
        pages.append(
            {
                "page_id": f"{key}_p0001",
                "doc_id": key,
                "page_num": 1,
                "printed_page": "S17",
                "source_sha256": source,
                "source_page_num": 2,
                "source_page_id": second if key == main else second + "#insert",
                "source_aliases_count": int(key == main),
                "rendered_sha256": "a" * 64,
                "image_relpath": image_path,
                "image_sha256": image_hash,
                "width_px": 101,
                "height_px": 57,
            }
        )
    save(root / lineage.DOCUMENTS, documents)
    save(root / lineage.PAGES, pages)
    save(
        root / lineage.LINEAGE,
        [
            {
                "source_page_id": pid,
                "source_page_num": pos,
                "source_sha256": source,
                "source_image_sha256": image_hash,
                "canonical_page_id": pages[0]["page_id"],
                "canonical_doc_id": main,
                "canonical_page_num": 1,
                "family_id": "family",
                "canonical_image_sha256": image_hash,
                "rendered_sha256": "a" * 64,
                "canonical_pdf_relpath": documents[0]["pdf_relpath"],
                "canonical_image_relpath": image_path,
                "is_canonical_source": int(pid == second),
                "additional_canonical_page_ids": pages[1]["page_id"] if pid == second else "",
            }
            for pos, pid in enumerate((first, second), start=1)
        ],
    )
    bind(root)
    return root


def test_distinct_work_and_original_positions(inventory):
    pages, counts = lineage.verify(inventory)
    assert counts == {
        "original_pdfs": 1,
        "original_positions": 2,
        "representative_pdfs": 1,
        "catalogue_positions": 2,
        "documents": 2,
        "unique_webp_files": 1,
        "duplicate_occurrences": 1,
        "shared_inserts": 1,
    }
    assert all(r["page_num"] == "1" and r["source_page_num"] == "2" for r in pages.values())


@pytest.mark.parametrize(
    "pattern",
    [
        "data/images/*p0001.webp",
        "data/images/*p0002.webp",
        "data/original-pdfs/*.pdf",
        "build/corpus/pdfs/*.pdf",
        lineage.LINEAGE,
        lineage.PAGES,
        lineage.DOCUMENTS,
    ],
)
def test_reject_modified_bytes(inventory, pattern):
    path = next(inventory.glob(pattern))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        lineage.verify(inventory)


@pytest.mark.parametrize(
    ("file", "i", "key", "value"),
    [
        (lineage.DOCUMENTS, 0, "pdf_relpath", "../other.pdf"),
        (lineage.DOCUMENTS, 0, "source_page_end", "3"),
        (lineage.PAGES, 0, "width_px", "102"),
        (lineage.PAGES, 0, "source_aliases_count", "0"),
        (lineage.PAGES, 0, "source_page_num", "1"),
        (lineage.PAGES, 0, "page_num", "2"),
        (lineage.PAGES, 1, "image_relpath", "untrusted.webp"),
        (lineage.PAGES, 1, "image_sha256", "f" * 64),
        (lineage.LINEAGE, 0, "family_id", "other"),
        (lineage.LINEAGE, 0, "is_canonical_source", "1"),
        (lineage.LINEAGE, 0, "source_page_num", "2"),
        (lineage.LINEAGE, 0, "canonical_page_num", "2"),
        (lineage.LINEAGE, 0, "source_image_sha256", "0" * 64),
        (lineage.LINEAGE, 1, "additional_canonical_page_ids", ""),
    ],
)
def test_invalid_links_even_after_manifest_update(inventory, file, i, key, value):
    records = list(lineage.tsv(inventory / file))
    records[i][key] = value
    save(inventory / file, records)
    bind(inventory)
    with pytest.raises(ValueError):
        lineage.verify(inventory)


@pytest.mark.parametrize("kind", ["extra-image", "unregistered", "repeated", "missing-alias"])
def test_require_exact_coverage(inventory, kind):
    path = inventory / (lineage.LINEAGE if kind == "missing-alias" else lineage.SOURCES)
    rows = list(lineage.tsv(path))
    if kind == "extra-image":
        rows.append({**rows[1], "asset_id": "webp:unused"})
    elif kind == "repeated":
        rows.append(rows[1])
    else:
        rows.pop(0 if kind == "missing-alias" else 1)
    save(path, rows)
    bind(inventory)
    with pytest.raises(ValueError):
        lineage.verify(inventory)
