"""Load a validated P1 snapshot before SQLite publication. No benchmark inputs."""

import csv
import re
from pathlib import Path

from .corpus import validate_page
from .records import CATALOG, ROOT, digest, protocol_inputs, read, require, verify

MANIFEST = "build/corpus/manifest.json"


def partial_inputs(root):
    source = protocol_inputs(root)
    source["files"][MANIFEST] = digest(root / MANIFEST)
    expected = read(root / MANIFEST)["outputs"]
    for name in CATALOG:
        require(source["files"][name] == expected["build/" + name]["sha256"], "P1 catalog mismatch")
    checks = ("materialize.py", "blocks.py", "otsl.py", "models.json")
    source["validation"] = {file: digest(ROOT / "corpus/pipeline" / file) for file in checks}
    return source


def _inspect(root, page):
    from corpus.pipeline import materialize

    require(materialize.ROOT == root, "Mismatched P1 validation root")
    return materialize.inspect(page, locked=False)


def _rows(root, name):
    with (root / "corpus" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _source_path(page):
    """Split PDF pages still point to the source occurrence's immutable WebP."""
    source = page["source_sha256"]
    number = int(page["source_page_num"])
    require(
        re.fullmatch(r"[a-f0-9]{64}", source)
        and 0 < number <= 9999
        and re.fullmatch(r"[a-f0-9]{64}_p[0-9]{4}", page["page_id"])
        and page["image_relpath"] == f"data/images/{source}_p{number:04d}.webp",
        "Invalid placement image name",
    )


def available_pages(root: Path):
    documents = _rows(root, "documents.tsv")
    by_doc = {d["doc_id"]: d for d in documents}
    require(by_doc and len(by_doc) == len(documents), "Repeated P1 document")
    entries = _rows(root, "pages.tsv")
    positions = {(p["doc_id"], int(p["page_num"])) for p in entries}
    expected = {(d["doc_id"], n) for d in documents for n in range(1, int(d["page_count"]) + 1)}
    require(
        len(entries) == len(positions) == len({p["page_id"] for p in entries}) and positions == expected,
        "Missing or duplicated P1 placement",
    )
    pages, families, completed, verified = {}, {}, {}, {}
    for page in sorted(entries, key=lambda p: (p["doc_id"], int(p["page_num"]))):
        sha = page["image_sha256"]
        require(re.fullmatch(r"[a-f0-9]{64}", sha), "Invalid catalog image digest")
        path = root / "build/page_ocr" / (sha + ".json")
        if not path.is_file():
            continue
        require(path.resolve() == path, "Indirect OCR record")
        doc = by_doc[page["doc_id"]]
        page.update(family_id=doc["family_id"], lang=doc["lang"], page_count=int(doc["page_count"]))
        for key in ("page_num", "width_px", "height_px"):
            page[key] = int(page[key])
        _source_path(page)
        if sha not in completed:
            owner = read(path)["run_id"]
            require(re.fullmatch(r"[a-zA-Z0-9._-]{8,100}", owner), "Invalid editor run identity")
            # The editor links the page first and publishes its digest immediately afterwards.
            marker = root / "runs" / owner / sha / "derived.json"
            if not marker.is_file():
                continue
            data, trace = _inspect(root, page)
            require(
                data["image_sha256"] == sha and trace["derived_sha256"] == digest(path),
                "Inconsistent OCR snapshot",
            )
            completed[sha] = data
            verified[str(path.relative_to(root))] = trace["derived_sha256"]
        record = completed[sha]
        page.update({key: record[key] for key in ("section_path", "content_md", "figures", "layout_json")})
        validate_page(root, page, families)
        pages[page["page_id"]] = page
    return pages, verified


def verify_snapshot(root, source, verified):
    require(partial_inputs(root) == source, "P1 catalog or preprocessing code changed")
    for name, checksum in verified.items():
        verify(root / name, checksum)
