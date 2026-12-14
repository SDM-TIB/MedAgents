"""Build and verify the unified P6 figure-text index (visual OCR + PDF fallback).

Combines two already-sealed corpus artifacts without making any model calls or
modifying ``build/corpus/corpus.sqlite``:
  1. Verified visual figure readings in ``build/figure-ocr-v1/edition``
     (confirmed non-uncertain regions only, ``retrieval_only = true``).
  2. Verified PDF selectable figure labels from ``P6-figures``.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from agent.harness import config
from eval.core import ROOT, read, require, rows, sha, write, write_rows
from infra.record import run
from infra.refine import figure_context, figure_labels, trace_audit as traces
from retrieval.corpus import pages_from_db
from retrieval.records import LOCK, digest, verify

METHOD = ROOT / "protocols/P6-figure-search.md"
EDITION = Path("build/figure-ocr-v1/edition")
FIGURE_BLOCK_HEADER = (
    "[Figure text — navigation aid only; verify arrows, branches, legends "
    "and associations on the page image]"
)


def _search_string(record: dict) -> str:
    """Reproduce corpus.pipeline.figure_ocr.search_string without importing pymupdf."""
    status = record.get("status")
    regions = record.get("regions")
    require(status in ("read", "partial", "no_text") and isinstance(regions, list), "Bad figure reading")
    parts = []
    for item in regions:
        require(isinstance(item, list) and len(item) == 6, "Bad figure region")
        _, _, _, _, text, uncertain = item
        if not uncertain:
            cleaned = str(text).strip()
            if cleaned:
                parts.append(cleaned)
    return "\n".join(parts)


def verify_edition(root: Path = ROOT, directory: Path = EDITION) -> Path:
    """Verify the sealed visual figure-OCR edition against the corpus DB and lock."""
    folder = (root / directory).resolve(strict=True)
    require(folder.parent == root / "runs", "Expected a sealed visual figure export under runs/")
    meta = read(folder / "manifest.json")
    require(
        meta["run_id"] == folder.name
        and meta["abort"] is None
        and meta["parameters"]["retrieval_only"] is True,
        "Unsealed visual figure edition",
    )
    for rel in (LOCK, "protocols/figure-ocr.sha256"):
        verify(root / rel, meta["inputs_sha256"][rel])
    db_hashes = [h for name, h in meta["inputs_sha256"].items() if name.endswith("/corpus.sqlite")]
    require(db_hashes == [digest(config.DEFAULT_CORPUS)], "Visual figure edition DB mismatch")
    for name in ("placements.jsonl", "readings.jsonl", "search.jsonl"):
        verify(folder / name, meta["outputs_sha256"][name])
    return folder


def _unique(records, key: str) -> dict:
    out = {}
    for rec in records:
        val = rec[key]
        require(val not in out, f"Duplicate figure record for {key}={val}")
        out[val] = rec
    return out


def merge_sources(pages: dict, placements: list[dict], readings: list[dict], strings: list[dict], pdf_rows: list[dict]) -> list[dict]:
    """Deterministically merge visual figure text with PDF selectable fallback per placement."""
    by_placement = _unique(placements, "id")
    by_crop = _unique(readings, "crop_sha256")
    by_string = _unique(strings, "id")
    pdf_by_key = {}
    for rec in pdf_rows:
        key = (rec["page_id"], rec["figure"])
        require(key not in pdf_by_key, f"Duplicate PDF label for {key}")
        pdf_by_key[key] = rec

    merged: list[dict] = []
    inspected_crops: set[str] = set()
    for pid in sorted(pages):
        page = pages[pid]
        for number, fig in enumerate(page["figures"], 1):
            placement_id = f"{pid}_f{number:03d}"
            box = fig["box"]
            image_sha = page["image_sha256"]
            crop_sha = fig["sha256"]
            expected_place = {
                "id": placement_id,
                "page_id": pid,
                "figure_on_page": number,
                "image_sha256": image_sha,
                "box_px": box,
                "crop_sha256": crop_sha,
            }
            require(by_placement.pop(placement_id, None) == expected_place, "Inconsistent visual placement")
            reading = by_crop.get(crop_sha)
            require(
                reading
                and reading["retrieval_only"] is True
                and reading["box_px"] == box
                and reading["image_sha256"] == image_sha,
                "Visual reading does not match crop",
            )
            inspected_crops.add(crop_sha)
            vis_text = _search_string(reading).strip()
            require(
                by_string.get(crop_sha) == ({"id": crop_sha, "text": vis_text} if vis_text else None),
                "Visual search string differs from confirmed regions",
            )

            pdf_rec = pdf_by_key.pop((pid, number), None)
            require(
                pdf_rec is not None
                and pdf_rec["image_sha256"] == image_sha
                and pdf_rec["box"] == box
                and pdf_rec["crop_status"] == fig["crop_status"],
                "PDF label placement mismatch",
            )
            pdf_text = pdf_rec["text"].strip()

            if vis_text:
                source = "visual_figure_ocr"
                text = vis_text
            elif pdf_text:
                source = "pdf_text"
                text = pdf_text
            else:
                source = "empty"
                text = ""

            merged.append(
                {
                    "page_id": pid,
                    "image_sha256": image_sha,
                    "figure": number,
                    "box": box,
                    "crop_status": fig["crop_status"],
                    "crop_sha256": crop_sha,
                    "visual_status": reading["status"],
                    "source": source,
                    "text": text,
                }
            )
    require(
        not by_placement and not pdf_by_key and inspected_crops == set(by_crop) and set(by_string) <= inspected_crops,
        "Unused figure records during merge",
    )
    return merged


def group_by_page(items: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in items:
        if row.get("text"):
            grouped[row["page_id"]].append(row)
    return dict(grouped)


def format_figure_block(entries: list[dict]) -> str:
    """Render all non-empty figures for one page as a clearly marked navigation-aid block."""
    if not entries:
        return ""
    lines = [FIGURE_BLOCK_HEADER]
    for row in entries:
        status = row.get("crop_status", "complete")
        src = row.get("source", "figure_text")
        lines.append(f"Figure {row['figure']} {row['box']} ({status}, {src}):\n{row['text']}")
    return "\n\n".join(lines)


def enriched_text(page_id: str, content_md: str, by_page: dict[str, list[dict]]) -> str:
    """Append verified figure text to normal page text so both are searched and read equally."""
    block = format_figure_block(by_page.get(page_id, []))
    if not block:
        return content_md
    base = content_md.rstrip()
    return f"{base}\n\n{block}" if base else block


def build_catalogue_bytes(corpus_path: Path, by_page: dict[str, list[dict]]) -> bytes:
    """Build local corpus.jsonl where every page includes both normal text and figure text."""
    uri = corpus_path.resolve().as_uri() + "?mode=ro"
    sql = """SELECT p.page_id, d.title, d.year, p.page_num, p.image_sha256, o.content_md
             FROM pages p JOIN documents d USING(doc_id) JOIN page_ocr o USING(page_id)
             ORDER BY p.page_id"""
    out = []
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(sql):
            pid = row["page_id"]
            entries = by_page.get(pid, [])
            for entry in entries:
                require(entry["image_sha256"] == row["image_sha256"], "Figure image digest mismatch")
            fig_block = format_figure_block(entries)
            rec = {
                "page_id": pid,
                "title": row["title"],
                "year": row["year"],
                "page_num": row["page_num"],
                "content_md": enriched_text(pid, row["content_md"], by_page),
                "figure_text": fig_block,
            }
            out.append((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    return b"".join(out)


def main() -> Path:
    edition = verify_edition(ROOT, EDITION)
    pdf_inputs = figure_context.inputs()
    pdf_labels_path = pdf_inputs[-1]
    pages = pages_from_db(ROOT)
    merged = merge_sources(
        pages,
        rows(edition / "placements.jsonl"),
        rows(edition / "readings.jsonl"),
        rows(edition / "search.jsonl"),
        rows(pdf_labels_path),
    )
    counts = Counter(r["source"] for r in merged)
    counts["placements"] = len(merged)
    counts["with_text"] = sum(bool(r["text"]) for r in merged)
    counts["distinct_pages_with_text"] = len({r["page_id"] for r in merged if r["text"]})
    counts["partial_boxes"] = sum(r["crop_status"] == "partial" for r in merged)

    inputs = [
        Path(__file__),
        METHOD,
        config.DEFAULT_CORPUS,
        edition / "manifest.json",
        edition / "placements.jsonl",
        edition / "readings.jsonl",
        edition / "search.jsonl",
        *pdf_inputs,
    ]
    params = {
        "scope": "corpus",
        "visual_edition": edition.name,
        "pdf_labels_run": figure_context.INDEX.name,
        "merge_rule": "visual_figure_ocr_first_then_pdf_text",
        "counts": dict(counts),
    }
    with run("refine-figure-index", inputs, params) as folder:
        write_rows(folder / "figures.jsonl", merged)
        write(folder / "counts.json", dict(counts))
        print(folder.name, dict(counts))
        return folder


def load_verified(folder: Path, expected_manifest_sha: str) -> tuple[list[Path], list[dict]]:
    manifest = folder / "manifest.json"
    require(sha(manifest) == expected_manifest_sha, "Wrong unified figure-text index")
    meta = read(manifest)
    require(
        meta["run_id"] == folder.name
        and not meta["abort"]
        and meta["parameters"]["scope"] == "corpus"
        and meta["inputs_sha256"]["build/corpus/corpus.sqlite"] == sha(config.DEFAULT_CORPUS),
        "Unsealed or mismatched unified figure-text index",
    )
    data_path = traces.checked(folder, meta, "figures.jsonl")
    return [Path(__file__), METHOD, manifest, data_path], rows(data_path)


if __name__ == "__main__":
    os.umask(0o077)
    main()
