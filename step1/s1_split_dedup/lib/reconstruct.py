#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "pymupdf>=1.24.0",
#   "pillow>=10.0.0",
# ]
# ///
"""CardioCite P1: Corpus Reconstruction, Deduplication, and Family Assignment.

Deterministically reconstructs the unique WebP-sequence PDF catalog directly
from immutable local inputs (`data/original-pdfs/`, `data/images/`, and
optionally `data/ocr/pages.jsonl`), the public numeric segment boundary plan
(`corpus/segments.csv`), and the four-table schema (`corpus/schema.sql`).

Local derived outputs (default under `build/corpus/`):
  - families.tsv
  - documents.tsv
  - pages.tsv
  - corpus.sqlite                (4-table schema from corpus/schema.sql; page_ocr empty)
  - pdfs/<doc_id>.pdf            (deterministic canonical PDFs)
  - page_lineage.tsv             (all 2,780 source occurrences -> primary + additional refs)
  - page_lineage.jsonl
  - id_lookup.json               (O(1) resolution by source/short/doc/image/render/sequence)
  - insert_regions.json          (shared-page sidebar insert regions & insert doc IDs)
  - shared_page_references.json  (primary main-work -> secondary insert cross-references)
  - manifest.json

Immutable run record (under `runs/sequences-<utc>-<shortsha>/`):
  - manifest.json
  - checks.json
  - family_edges.jsonl
  - summary.json
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pymupdf as fitz
from PIL import Image

# ---------------------------------------------------------------------------
# Constants and conservative anti-leakage family definitions
# ---------------------------------------------------------------------------

RENDER_WIDTH_PX = 1100
PIPELINE_VERSION = "1.0.0"
SPLIT_PDF_PRODUCER = f"CardioCite-P1-split_dedup-{PIPELINE_VERSION}"

# DOI extractor supporting balanced parentheses (e.g. Elsevier S1071-9164(10)00192-5)
DOI_RE = re.compile(
    r"\b(10\.\d{4,9}/(?:[^\s\"<>\],;()]+|\([^\s\"<>\],;()]+\))+)",
    re.IGNORECASE,
)

# Conservative anti-leakage clinical/bibliographic family definitions (source SHA prefixes).
CURATED_CLINICAL_FAMILIES: list[dict[str, Any]] = [
    {
        "family_id": "esc-hf",
        "label": "ESC Heart Failure Guidelines and Companion Editions",
        "prefixes": ["66f14f7", "6ed52cd", "44336e3", "325ce04"],
        "rationale": (
            "2021 ESC Heart Failure main guideline, 2021 online supplement, "
            "2023 focused update, and 2023 German patient guideline."
        ),
    },
    {
        "family_id": "hfsa-2010-jcf",
        "label": "HFSA 2010 Heart Failure Guideline and JCF Vol. 16 No. 6 Issue",
        "prefixes": [
            "2b6290b", "f849160", "3756890", "65dfa44", "1ca6b12", "e31d991",
            "3c21933", "882e1e9", "c9b622e", "03f999f", "5ec34ba", "4c8026d",
            "bf58f8d", "5eec0a2", "1fefba7", "f018fdf", "a15aaba", "af12372",
            "e7bd8a9",
            # Same JCF Vol. 16 No. 6 (2010) issue (verified in 842f77a TOC):
            "842f77a", "23abfb6", "5eae3e0", "5eee27e", "7aec4ec",
            "81f4d36", "1818e71", "b705560",
        ],
        "rationale": (
            "All 19 HFSA 2010 guideline sections/summaries plus 8 co-published editorial "
            "frame and article PDFs from Journal of Cardiac Failure Vol. 16 No. 6 (2010)."
        ),
    },
    {
        "family_id": "va-scd-guidelines",
        "label": "Ventricular Arrhythmias and Sudden Cardiac Death Guidelines",
        "prefixes": ["58f8499", "d1710bd", "cbed980"],
        "rationale": (
            "2017 AHA/ACC/HRS VA/SCD guideline (+ 2018 JACC correction), 2022 ESC VA/SCD "
            "guideline, and 2024 EHRA electrical storm consensus grouped conservatively."
        ),
    },
    {
        "family_id": "aha-acc-hf",
        "label": "AHA/ACC Heart Failure Guidelines and Decision Pathways",
        "prefixes": ["66b005a", "e808627", "8ff6258"],
        "rationale": (
            "2022 AHA/ACC/HFSA Heart Failure guideline, 2021 update to the 2017 ACC HF "
            "decision pathway, and 2021 AHA advanced HF referral guidance."
        ),
    },
    {
        "family_id": "dgk-mri-cied",
        "label": "DGK Cardiac MRI in CIED Patients (2017 and 2019 Update)",
        "prefixes": ["c84279c", "14674ef"],
        "rationale": (
            "Direct predecessor (2017) and updated revision (2019) of DGK recommendations "
            "on cardiac MRI in patients with pacemakers and ICDs (including shared-page sidebar inserts)."
        ),
    },
    {
        "family_id": "cied-monitoring",
        "label": "HRS/EHRA CIED Monitoring Consensus Statements (2008 and 2023)",
        "prefixes": ["e5f2007", "993d8cb"],
        "rationale": (
            "Direct predecessor (2008) and successor (2023) HRS/EHRA expert consensus "
            "statements on remote and practical CIED monitoring."
        ),
    },
    {
        "family_id": "icd-shocks",
        "label": "ICD Shocks and Device Management Consensus Statements",
        "prefixes": ["6342abf", "5e23f36"],
        "rationale": (
            "2010 ESC/EHRA ICD shocks consensus and 2016 EHRA/HFA joint device/arrhythmia "
            "consensus statement grouped conservatively."
        ),
    },
    {
        "family_id": "cied-deactivation-eol",
        "label": "CIED End-of-Life Deactivation and Responsible ICD Use",
        "prefixes": ["82e1217", "41d6515"],
        "rationale": (
            "2010 EHRA CIED deactivation consensus and 2017 DGK responsible ICD handling "
            "statement addressing overlapping end-of-life device decisions (including shared-page sidebar insert)."
        ),
    },
    {
        "family_id": "covid-hf",
        "label": "COVID-19 and Heart Failure / Cardiovascular Statements",
        "prefixes": ["01097b9", "c7b7800", "2a4e0a0"],
        "rationale": (
            "2020 CHFA/HFA and 2022 HFSA COVID-19 heart failure statements plus 2021 ACC "
            "COVID-19 cardiovascular health policy statement."
        ),
    },
    {
        "family_id": "sports-altitude-exercise",
        "label": "Sports Cardiology and Exercise at Altitude",
        "prefixes": ["d30b2e9", "adffd3f"],
        "rationale": (
            "2020 ESC sports cardiology guideline and 2021 AHA exercise at altitude "
            "statement grouped conservatively on shared exercise cardiology topics."
        ),
    },
    {
        "family_id": "cardiac-rehab-eapc",
        "label": "Cardiac Rehabilitation and Exercise Training in Heart Failure/CIED",
        "prefixes": ["0074e29", "c64833b", "3a3d836"],
        "rationale": (
            "Two 2021 EAPC comprehensive multicomponent cardiac rehabilitation consensus "
            "papers and the 2011 HFA exercise training in heart failure consensus."
        ),
    },
    {
        "family_id": "depression-psychosocial-hf",
        "label": "Depression and Psychosocial Factors in Heart Failure and Cardiology",
        "prefixes": ["eb71d02", "facb630", "40d5e5e"],
        "rationale": (
            "2018 DGK psychosocial cardiology update, 2020 ESC depression in HF review, "
            "and 2014 EJHF exercise/depression in HF study."
        ),
    },
    {
        "family_id": "influenza-cvd-aha",
        "label": "AHA/ACC Influenza Vaccination Secondary Prevention and Correction",
        "prefixes": ["f31eeb9"],
        "rationale": (
            "2006 AHA/ACC Influenza Vaccination Science Advisory and its appended JACC "
            "2006 published correction split into two canonical PDFs."
        ),
    },
]

PATIENT_PORTAL_META: dict[str, tuple[str, str]] = {
    "patient-heartfailurematters": (
        "Heart Failure Matters (HFA/ESC) Patient Portal (DE and EN)",
        "German and English patient education sheets from heartfailurematters.org grouped "
        "conservatively to prevent cross-language and shared-footer leakage.",
    ),
    "patient-myrhythmdevice": (
        "My Rhythm Device (EHRA) Patient Portal",
        "EHRA My Rhythm Device ICD/pacemaker patient education pages sharing portal layout "
        "and navigation templates (including exact rendered-pixel pair 3047253:0006..0010 and f4bfee7:0001..0005).",
    ),
    "patient-cardiosmart": (
        "CardioSmart (ACC) Patient Education Series",
        "American College of Cardiology CardioSmart heart failure and ICD patient handouts "
        "and decision aids.",
    ),
    "patient-aha": (
        "American Heart Association Patient Education Materials",
        "AHA heart.org / Get With The Guidelines patient materials including the 28 Discharge "
        "Packet sequence units, Healthier Living with Heart Failure, and topic sheets.",
    ),
    "patient-herzmedizin": (
        "herzmedizin.de (DGK) German Patient Portal",
        "German patient education articles from herzmedizin.de sharing portal layout and "
        "overlapping heart failure/arrhythmia coverage.",
    ),
}

# Verified Heart Failure Matters pages whose page-1 text lacks an explicit portal URL string
EXPLICIT_HFM_PREFIXES: set[str] = {
    "008a1b18ad",
    "0e47d4593e",
    "19f0a32da3",
    "59fc5c3dc2",
    "622d4be06a",
    "90092ff518",
    "a3754f98ea",
    "cfb1a60c41",
    "d2f60de7dd",
}


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_hash(width: int, height: int, rgb_bytes: bytes) -> str:
    if len(rgb_bytes) != 3 * width * height:
        raise ValueError(f"Unexpected RGB buffer size {len(rgb_bytes)} for {width}x{height}")
    h = hashlib.sha256(struct.pack(">II", width, height))
    h.update(rgb_bytes)
    return h.hexdigest()


def sequence_hash(hex_hashes: list[str]) -> str:
    return hashlib.sha256(b"".join(bytes.fromhex(x) for x in hex_hashes)).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter="\t",
            quoting=csv.QUOTE_MINIMAL,
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            clean = {k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames}
            writer.writerow(clean)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def git_head(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def deterministic_split_pdf_bytes(src_path: Path, start_1: int, end_1: int) -> bytes:
    """Extract 1-based inclusive page slice [start_1..end_1] into byte-deterministic PDF bytes.

    Uses PyMuPDF ``select()`` with ``clean=False`` and ``no_new_id=True`` so content streams
    render pixel-identically to the immutable source PDF without non-deterministic IDs.
    """
    with fitz.open(src_path) as dst:
        dst.select(list(range(start_1 - 1, end_1)))
        meta = dict(dst.metadata or {})
        meta["creationDate"] = ""
        meta["modDate"] = ""
        meta["producer"] = SPLIT_PDF_PRODUCER
        dst.set_metadata(meta)
        return dst.tobytes(garbage=4, deflate=True, clean=False, no_new_id=True)


def render_page_rgb_hash(page: fitz.Page, width_px: int = RENDER_WIDTH_PX) -> tuple[str, int, int]:
    zoom = float(width_px) / float(page.rect.width)
    pix = page.get_pixmap(
        matrix=fitz.Matrix(zoom, zoom),
        colorspace=fitz.csRGB,
        alpha=False,
        annots=True,
    )
    return pixel_hash(pix.width, pix.height, pix.samples), int(pix.width), int(pix.height)


def extract_doi(
    pdf: fitz.Document,
    start_1: int,
    end_1: int,
    ocr_by_pid: dict[str, dict[str, Any]],
    source_sha: str,
) -> str | None:
    """Extract canonical DOI from PDF metadata (only when unsplit) and first 2 pages of slice."""
    candidates: list[str] = []
    if start_1 == 1 and end_1 == len(pdf):
        for val in (pdf.metadata or {}).values():
            if val:
                candidates.extend(DOI_RE.findall(str(val)))
    for p in range(start_1, min(start_1 + 2, end_1 + 1)):
        candidates.extend(DOI_RE.findall(pdf[p - 1].get_text() or ""))
        pid = f"{source_sha}_p{p:04d}"
        if pid in ocr_by_pid:
            candidates.extend(DOI_RE.findall(ocr_by_pid[pid].get("text") or ""))
    if not candidates:
        return None
    cleaned = [
        c.rstrip(".,;:)") if c.count("(") < c.count(")") else c.rstrip(".,;:")
        for c in candidates
    ]
    cleaned = [c for c in cleaned if len(c) >= 10]
    if not cleaned:
        return None
    return Counter(cleaned).most_common(1)[0][0]


def extract_printed_pages(pdf: fitz.Document, start_1: int, end_1: int) -> dict[int, tuple[str | None, str]]:
    """Extract conservative printed page labels for 1-based source pages [start_1..end_1].

    Priority:
      1. Non-trivial PDF /PageLabels (differs from 1-based physical page index) -> 'pdf_label_distinct'
      2. Verified monotonic running-header/footer number (constant non-zero offset on >=3 pages
         and >=50% of slice, emitted only on pages where that exact number appears in top/bottom 12%)
         -> 'monotonic_margin'
      3. Explicit PDF /PageLabels equal to physical page index -> 'pdf_label'
      4. None -> 'none'
    """
    n = end_1 - start_1 + 1
    labels: dict[int, str] = {}
    for p in range(start_1, end_1 + 1):
        lbl = (pdf[p - 1].get_label() or "").strip()
        if lbl:
            labels[p] = lbl

    distinct_label_count = sum(1 for p, lbl in labels.items() if lbl != str(p))
    if distinct_label_count >= max(1, int(0.4 * n)):
        return {
            p: (labels.get(p), "pdf_label_distinct" if labels.get(p) else "none")
            for p in range(start_1, end_1 + 1)
        }

    margin_nums_by_page: dict[int, set[int]] = {}
    offset_votes: Counter[int] = Counter()
    if n >= 4:
        for p in range(start_1, end_1 + 1):
            pg = pdf[p - 1]
            h = float(pg.rect.height)
            found: set[int] = set()
            for blk in pg.get_text("blocks"):
                y0, y1, txt = float(blk[1]), float(blk[3]), str(blk[4])
                if y0 <= 0.12 * h or y1 >= 0.88 * h:
                    for token in re.findall(r"(?<!\d)(\d{1,5})(?!\d)", txt):
                        val = int(token)
                        if 1950 <= val <= 2030:
                            continue
                        found.add(val)
            margin_nums_by_page[p] = found
            local_idx = p - start_1 + 1
            for val in found:
                off = val - local_idx
                if off != 0 and val > 0:
                    offset_votes[off] += 1

    chosen_offset: int | None = None
    if offset_votes:
        best_off, best_cnt = offset_votes.most_common(1)[0]
        if best_cnt >= 3 and best_cnt >= int(0.5 * n):
            chosen_offset = best_off

    out: dict[int, tuple[str | None, str]] = {}
    for p in range(start_1, end_1 + 1):
        local_idx = p - start_1 + 1
        if chosen_offset is not None:
            expected = local_idx + chosen_offset
            if expected in margin_nums_by_page.get(p, set()):
                out[p] = (str(expected), "monotonic_margin")
                continue
        if p in labels:
            out[p] = (labels[p], "pdf_label")
        else:
            out[p] = (None, "none")
    return out


def detect_patient_portal(
    src_sha: str,
    start_1: int,
    end_1: int,
    seg_type: str,
    seg_lang: str,
    seg_issuer: str | None,
    pdf: fitz.Document,
    ocr_by_pid: dict[str, dict[str, Any]],
) -> str | None:
    """Classify a patient education document into a conservative portal family if applicable."""
    if seg_type != "patient":
        return None
    if src_sha.startswith("325ce04"):
        return None  # Formal 2023 ESC HF German Patient Guideline -> esc-hf family
    if src_sha[:10] in EXPLICIT_HFM_PREFIXES:
        return "patient-heartfailurematters"

    iss = (seg_issuer or "").lower()
    probe_end = min(start_1 + 5, end_1)
    ocr_txt = " ".join(
        (ocr_by_pid.get(f"{src_sha}_p{p:04d}", {}).get("text") or "")
        for p in range(start_1, probe_end + 1)
    ).lower()
    meta_txt = (
        " ".join(str(v) for v in (pdf.metadata or {}).values()).lower()
        if (start_1 == 1 and end_1 == len(pdf))
        else ""
    )
    pdf_txt = " ".join(
        (pdf[p - 1].get_text() or "") for p in range(start_1, min(start_1 + 3, end_1) + 1)
    ).lower()
    blob = f"{iss} {ocr_txt} {meta_txt} {pdf_txt}"

    if (
        "heartfailurematters" in blob
        or "heart failure association" in iss
        or (seg_lang == "de" and "european society of cardiology" in iss)
    ):
        return "patient-heartfailurematters"
    if (
        "myrhythmdevice" in blob
        or "my rhythm device" in blob
        or "european heart rhythm association" in iss
    ):
        return "patient-myrhythmdevice"
    if "cardiosmart" in blob or "american college of cardiology" in iss:
        return "patient-cardiosmart"
    if "herzmedizin.de" in blob or "herzmedizin" in iss:
        return "patient-herzmedizin"
    if (
        "heart.org" in blob
        or "american heart association" in blob
        or "healthy for good" in iss
    ):
        return "patient-aha"
    return None


def make_singleton_label(doc: dict[str, Any]) -> str:
    title = (doc.get("title") or "").strip()
    year = doc.get("year")
    if title:
        short_t = title if len(title) <= 88 else title[:85].rstrip() + "..."
        return f"{short_t} ({year})" if year and str(year) not in short_t else short_t
    return f"Standalone document {doc['doc_id'][:12]}"


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb

    def components(self) -> list[list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for x in self.parent:
            groups[self.find(x)].append(x)
        return [sorted(v) for v in sorted(groups.values(), key=lambda g: g[0])]


# ---------------------------------------------------------------------------
# Public CSV segment plan loader
# ---------------------------------------------------------------------------


def load_segment_plan(segments_csv: Path) -> list[dict[str, Any]]:
    """Load the public numeric/structural segment boundary plan from corpus/segments.csv."""
    with segments_csv.open("r", encoding="utf-8", newline="") as f:
        raw_rows = list(csv.DictReader(f))

    segments: list[dict[str, Any]] = []
    for r in raw_rows:
        src = r["source_sha256"].strip()
        if len(src) != 64:
            raise ValueError(f"Invalid source_sha256 in {segments_csv}: {src!r}")
        first = int(r["page_start"])
        last = int(r["page_end"])
        if first < 1 or last < first:
            raise ValueError(f"Invalid page range {first}..{last} for {src}")
        role = r["segment_role"].strip()
        if role not in ("main", "part", "correction", "frame", "insert"):
            raise ValueError(f"Invalid segment_role {role!r} for {src}")
        ends_shared = int(r["ends_shared"])
        if ends_shared not in (0, 1):
            raise ValueError(f"Invalid ends_shared {ends_shared!r} for {src}")

        rx0 = r["region_x0"].strip()
        region_box: list[int] | None = None
        if rx0:
            region_box = [
                int(rx0),
                int(r["region_y0"].strip()),
                int(r["region_x1"].strip()),
                int(r["region_y1"].strip()),
            ]
        elif role == "insert":
            raise ValueError(f"Insert segment {src}:{first} missing numeric region box")

        year_str = r["year"].strip()
        year_val = int(year_str) if year_str else None
        doc_type = r["type"].strip()
        if doc_type not in ("guideline", "statement", "patient", "article", "other"):
            raise ValueError(f"Invalid type {doc_type!r} for {src}")
        lang = r["lang"].strip()
        if lang not in ("de", "en", "mixed"):
            raise ValueError(f"Invalid lang {lang!r} for {src}")

        segments.append(
            {
                "source_sha256": src,
                "first": first,
                "last": last,
                "segment_role": role,
                "ends_shared": bool(ends_shared),
                "region_box_px": region_box,
                "type": doc_type,
                "lang": lang,
                "year": year_val,
                "issuer": r["issuer"].strip() or None,
                "title": r["title"].strip() or None,
            }
        )
    return segments


# ---------------------------------------------------------------------------
# Main reconstruction pipeline
# ---------------------------------------------------------------------------


def reconstruct_sequences(
    repo_root: Path,
    segments_csv: Path,
    output_dir: Path,
    tracked_tsv_dir: Path | None = None,
    verify_determinism: bool = True,
    write_run_log: bool = True,
) -> dict[str, Any]:
    t0 = time.monotonic()
    started_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    data_root = repo_root / "data"
    orig_pdf_dir = data_root / "original-pdfs"
    orig_img_dir = data_root / "images"
    orig_ocr_path = data_root / "ocr" / "pages.jsonl"
    schema_path = repo_root / "step1/s5_corpus_structure/schema.sql"

    input_paths_for_hash = [schema_path, segments_csv]
    ocr_by_pid: dict[str, dict[str, Any]] = {}
    if orig_ocr_path.exists():
        input_paths_for_hash.append(orig_ocr_path)
        ocr_by_pid = {r["id"]: r for r in read_jsonl(orig_ocr_path)}

    input_hashes: dict[str, str] = {
        str(p.relative_to(repo_root)) if p.is_relative_to(repo_root) else str(p): sha256_file(p)
        for p in input_paths_for_hash
    }

    segments = load_segment_plan(segments_csv)

    # ------------------------------------------------------------------
    # Step 1: Verify immutable source PDFs & compute page WebP digests,
    #         dimensions, and 1100 px rendered RGB pixel hashes
    # ------------------------------------------------------------------
    source_pdf_files = sorted(orig_pdf_dir.glob("*.pdf"))
    assert len(source_pdf_files) == 204, f"Expected 204 source PDFs, got {len(source_pdf_files)}"

    source_pages: dict[str, dict[str, Any]] = {}
    source_page_counts: dict[str, int] = {}

    for pdf_path in source_pdf_files:
        src_sha = pdf_path.stem
        actual_sha = sha256_file(pdf_path)
        assert actual_sha == src_sha, f"Source PDF SHA-256 mismatch: {pdf_path}"
        with fitz.open(pdf_path) as doc:
            n_src_pages = len(doc)
            source_page_counts[src_sha] = n_src_pages
            for pno in range(1, n_src_pages + 1):
                pid = f"{src_sha}_p{pno:04d}"
                short_id = f"{src_sha[:7]}:{pno:04d}"
                img_path = orig_img_dir / f"{pid}.webp"
                assert img_path.exists(), f"Missing immutable page WebP: {img_path}"
                img_sha = sha256_file(img_path)
                with Image.open(img_path) as im:
                    w_px, h_px = im.size
                rend_sha, rw, rh = render_page_rgb_hash(doc[pno - 1], RENDER_WIDTH_PX)
                source_pages[pid] = {
                    "source_page_id": pid,
                    "source_short_id": short_id,
                    "source_sha256": src_sha,
                    "source_page_num": pno,
                    "image_sha256": img_sha,
                    "rendered_sha256": rend_sha,
                    "width_px": int(w_px),
                    "height_px": int(h_px),
                    "render_width_px": rw,
                    "render_height_px": rh,
                    "image_relpath": f"data/images/{pid}.webp",
                }

    assert len(source_pages) == 2780, f"Expected 2,780 source occurrences, got {len(source_pages)}"
    all_source_webp_hashes = {sp["image_sha256"] for sp in source_pages.values()}
    all_source_render_hashes = {sp["rendered_sha256"] for sp in source_pages.values()}

    # ------------------------------------------------------------------
    # Step 2: Validate segment plan and compute WebP / RGB sequence hashes
    # ------------------------------------------------------------------
    covered_primary_slots: Counter[tuple[str, int]] = Counter()
    shared_ends_by_source: dict[str, set[int]] = defaultdict(set)
    segs_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for seg in segments:
        src = seg["source_sha256"]
        assert src in source_page_counts, f"Segment references unknown source PDF: {src}"
        n_src_pages = source_page_counts[src]
        assert 1 <= seg["first"] <= seg["last"] <= n_src_pages, (
            f"Segment {src}:{seg['first']}..{seg['last']} exceeds PDF length {n_src_pages}"
        )
        pids = [f"{src}_p{p:04d}" for p in range(seg["first"], seg["last"] + 1)]
        seg["source_page_ids"] = pids
        seg["webp_sequence"] = sequence_hash([source_pages[pid]["image_sha256"] for pid in pids])
        seg["rendered_sequence"] = sequence_hash([source_pages[pid]["rendered_sha256"] for pid in pids])
        seg["is_full_source_pdf"] = (
            seg["first"] == 1
            and seg["last"] == n_src_pages
            and seg["segment_role"] != "insert"
        )
        segs_by_source[src].append(seg)
        if seg["segment_role"] != "insert":
            for p in range(seg["first"], seg["last"] + 1):
                covered_primary_slots[(src, p)] += 1
            if seg["ends_shared"]:
                shared_ends_by_source[src].add(seg["last"])

    assert set(segs_by_source.keys()) == set(source_page_counts.keys()), (
        "Segment plan must cover all 204 source PDFs"
    )
    assert len(covered_primary_slots) == len(source_pages), (
        f"Non-insert segments must cover all {len(source_pages)} pages, got {len(covered_primary_slots)}"
    )
    assert all(c == 1 for c in covered_primary_slots.values()), (
        "Non-insert segments must partition all source pages with zero gaps and zero overlaps"
    )

    for seg in segments:
        if seg["segment_role"] == "insert":
            assert seg["first"] == seg["last"], "Insert segment must be a single shared page"
            assert seg["first"] in shared_ends_by_source[seg["source_sha256"]], (
                f"Insert {seg['source_sha256']}:{seg['first']} does not match an ends_shared main page"
            )

    # ------------------------------------------------------------------
    # Step 3: Deduplicate by empirical exact ordered WebP sequence
    #         (no forced count; deterministic standalone-first selection)
    # ------------------------------------------------------------------
    groups_by_webp_seq: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seg in segments:
        groups_by_webp_seq[seg["webp_sequence"]].append(seg)

    pdf_out_dir = output_dir / "pdfs"
    if output_dir.exists():
        raise FileExistsError(f"Select a new build destination: {output_dir}")
    if tracked_tsv_dir and any((tracked_tsv_dir / file).exists() for file in ("families.tsv","documents.tsv","pages.tsv")):
        raise FileExistsError("Use a separate directory for the regenerated catalog")
    pdf_out_dir.mkdir(parents=True, exist_ok=True)

    canonical_docs: list[dict[str, Any]] = []
    canonical_pages: list[dict[str, Any]] = []
    page_lineage_rows: list[dict[str, Any]] = []
    insert_regions: list[dict[str, Any]] = []
    shared_page_references: list[dict[str, Any]] = []
    split_render_mismatches = 0
    determinism_mismatches = 0

    for wseq, grp in sorted(groups_by_webp_seq.items()):
        grp_sorted = sorted(
            grp,
            key=lambda s: (
                0 if s["is_full_source_pdf"] else 1,
                0 if s["segment_role"] != "insert" else 1,
                s["source_sha256"],
                s["first"],
            ),
        )
        canon = grp_sorted[0]
        dups = grp_sorted[1:]

        src_sha = canon["source_sha256"]
        src_pdf_path = orig_pdf_dir / f"{src_sha}.pdf"
        is_split = 0 if canon["is_full_source_pdf"] else 1
        seg_role = canon["segment_role"]

        if not is_split:
            doc_id = src_sha
            dst_pdf_path = pdf_out_dir / f"{doc_id}.pdf"
            shutil.copy2(src_pdf_path, dst_pdf_path)
            assert sha256_file(dst_pdf_path) == doc_id
        else:
            split_bytes = deterministic_split_pdf_bytes(src_pdf_path, canon["first"], canon["last"])
            if verify_determinism:
                split_bytes_2 = deterministic_split_pdf_bytes(src_pdf_path, canon["first"], canon["last"])
                if split_bytes != split_bytes_2:
                    determinism_mismatches += 1
            doc_id = sha256_bytes(split_bytes)
            dst_pdf_path = pdf_out_dir / f"{doc_id}.pdf"
            dst_pdf_path.write_bytes(split_bytes)
            assert sha256_file(dst_pdf_path) == doc_id

            # Verify every split page renders pixel-identically at 1100 px width
            with fitz.open(dst_pdf_path) as split_doc:
                assert len(split_doc) == (canon["last"] - canon["first"] + 1)
                for idx_0, spid in enumerate(canon["source_page_ids"]):
                    sr_sha, _, _ = render_page_rgb_hash(split_doc[idx_0], RENDER_WIDTH_PX)
                    if sr_sha != source_pages[spid]["rendered_sha256"]:
                        split_render_mismatches += 1

        # Map segment_role -> corpus/schema.sql doc_role enum ('main', 'part', 'correction', 'frame')
        schema_doc_role = "part" if seg_role == "insert" else seg_role
        doc_type = "other" if seg_role == "frame" else canon["type"]

        with fitz.open(src_pdf_path) as src_doc:
            doi = (
                None
                if seg_role == "insert"
                else extract_doi(src_doc, canon["first"], canon["last"], ocr_by_pid, src_sha)
            )
            printed_map = extract_printed_pages(src_doc, canon["first"], canon["last"])
            portal = detect_patient_portal(
                src_sha,
                canon["first"],
                canon["last"],
                doc_type,
                canon["lang"],
                canon["issuer"],
                src_doc,
                ocr_by_pid,
            )

        n_pages = canon["last"] - canon["first"] + 1
        pdf_relpath = f"pdfs/{doc_id}.pdf"

        doc_rec = {
            "doc_id": doc_id,
            "family_id": "",  # populated in Step 4
            "type": doc_type,
            "doc_role": schema_doc_role,
            "lang": canon["lang"],
            "year": canon["year"],
            "title": canon["title"],
            "issuer": canon["issuer"],
            "doi": doi,
            "page_count": n_pages,
            "source_sha256": src_sha,
            "source_page_start": canon["first"],
            "source_page_end": canon["last"],
            "is_split": is_split,
            "pdf_relpath": pdf_relpath,
            "duplicate_source_count": len(dups),
            "_segment_role": seg_role,
            "_ends_shared": canon["ends_shared"],
            "_region_box_px": canon["region_box_px"],
            "_portal": portal,
            "_webp_sequence": wseq,
            "_rendered_sequence": canon["rendered_sequence"],
        }
        canonical_docs.append(doc_rec)

        for page_num, spid in enumerate(canon["source_page_ids"], 1):
            sp = source_pages[spid]
            page_id = f"{doc_id}_p{page_num:04d}"
            printed_page, printed_basis = printed_map[sp["source_page_num"]]

            if seg_role == "insert":
                # Shared-page sidebar insert: preserve schema.sql UNIQUE(source_page_id)
                # by keeping '<source_sha256>_p<NNNN>' on the primary main-work page and
                # tagging the secondary insert page with '#insert'.
                assert len(dups) == 0, "Shared-page sidebar insert unexpectedly duplicated"
                canonical_pages.append(
                    {
                        "page_id": page_id,
                        "doc_id": doc_id,
                        "page_num": page_num,
                        "printed_page": printed_page,
                        "image_sha256": sp["image_sha256"],
                        "rendered_sha256": sp["rendered_sha256"],
                        "width_px": sp["width_px"],
                        "height_px": sp["height_px"],
                        "image_relpath": sp["image_relpath"],
                        "source_sha256": sp["source_sha256"],
                        "source_page_num": sp["source_page_num"],
                        "source_page_id": f"{spid}#insert",
                        "source_aliases_json": "[]",
                        "source_aliases_count": 0,
                        "_printed_basis": printed_basis,
                    }
                )
                insert_regions.append(
                    {
                        "insert_doc_id": doc_id,
                        "insert_page_id": page_id,
                        "insert_source_page_id": f"{spid}#insert",
                        "source_sha256": src_sha,
                        "source_page_num": sp["source_page_num"],
                        "source_page_id": spid,
                        "source_short_id": sp["source_short_id"],
                        "region_box_px": canon["region_box_px"],
                        "title": canon["title"],
                        "language": canon["lang"],
                        "year": canon["year"],
                        "issuer": canon["issuer"],
                    }
                )
                continue

            aliases: list[str] = []
            for dseg in dups:
                dup_spid = dseg["source_page_ids"][page_num - 1]
                dup_sp = source_pages[dup_spid]
                assert dup_sp["image_sha256"] == sp["image_sha256"]
                assert dup_sp["rendered_sha256"] == sp["rendered_sha256"]
                aliases.append(dup_spid)
                page_lineage_rows.append(
                    {
                        "source_page_id": dup_spid,
                        "source_short_id": dup_sp["source_short_id"],
                        "source_sha256": dup_sp["source_sha256"],
                        "source_page_num": dup_sp["source_page_num"],
                        "source_image_sha256": dup_sp["image_sha256"],
                        "canonical_page_id": page_id,
                        "canonical_doc_id": doc_id,
                        "canonical_page_num": page_num,
                        "family_id": "",
                        "canonical_image_sha256": sp["image_sha256"],
                        "rendered_sha256": sp["rendered_sha256"],
                        "is_canonical_source": 0,
                        "dedup_reason": "exact_webp_duplicate",
                        "canonical_pdf_relpath": pdf_relpath,
                        "canonical_image_relpath": sp["image_relpath"],
                        "additional_canonical_page_ids": "",
                    }
                )

            aliases_sorted = sorted(aliases)
            canonical_pages.append(
                {
                    "page_id": page_id,
                    "doc_id": doc_id,
                    "page_num": page_num,
                    "printed_page": printed_page,
                    "image_sha256": sp["image_sha256"],
                    "rendered_sha256": sp["rendered_sha256"],
                    "width_px": sp["width_px"],
                    "height_px": sp["height_px"],
                    "image_relpath": sp["image_relpath"],
                    "source_sha256": sp["source_sha256"],
                    "source_page_num": sp["source_page_num"],
                    "source_page_id": spid,
                    "source_aliases_json": json.dumps(aliases_sorted),
                    "source_aliases_count": len(aliases_sorted),
                    "_printed_basis": printed_basis,
                }
            )
            page_lineage_rows.append(
                {
                    "source_page_id": spid,
                    "source_short_id": sp["source_short_id"],
                    "source_sha256": sp["source_sha256"],
                    "source_page_num": sp["source_page_num"],
                    "source_image_sha256": sp["image_sha256"],
                    "canonical_page_id": page_id,
                    "canonical_doc_id": doc_id,
                    "canonical_page_num": page_num,
                    "family_id": "",
                    "canonical_image_sha256": sp["image_sha256"],
                    "rendered_sha256": sp["rendered_sha256"],
                    "is_canonical_source": 1,
                    "dedup_reason": "canonical_split" if is_split else "canonical_unmodified",
                    "canonical_pdf_relpath": pdf_relpath,
                    "canonical_image_relpath": sp["image_relpath"],
                    "additional_canonical_page_ids": "",
                }
            )

    assert determinism_mismatches == 0, f"Split PDF determinism failed: {determinism_mismatches}"
    assert split_render_mismatches == 0, f"Split PDF render verification failed: {split_render_mismatches}"
    assert len(page_lineage_rows) == 2780, f"Expected 2,780 lineage rows, got {len(page_lineage_rows)}"

    canonical_docs.sort(key=lambda d: d["doc_id"])
    canonical_pages.sort(key=lambda p: (p["doc_id"], p["page_num"]))
    page_lineage_rows.sort(key=lambda r: (r["source_sha256"], r["source_page_num"]))
    insert_regions.sort(key=lambda r: (r["source_sha256"], r["source_page_num"]))

    doc_by_id = {d["doc_id"]: d for d in canonical_docs}
    lineage_by_src_pid = {r["source_page_id"]: r for r in page_lineage_rows}

    # Document shared-page primary assignment (main work) + additional reference (sidebar insert)
    additional_refs_by_src_pid: dict[str, list[str]] = defaultdict(list)
    for ir in insert_regions:
        spid = ir["source_page_id"]
        primary_lr = lineage_by_src_pid[spid]
        ir["parent_doc_id"] = primary_lr["canonical_doc_id"]
        ir["parent_page_id"] = primary_lr["canonical_page_id"]
        additional_refs_by_src_pid[spid].append(ir["insert_page_id"])

    for spid, add_pids in sorted(additional_refs_by_src_pid.items()):
        lineage_by_src_pid[spid]["additional_canonical_page_ids"] = ";".join(sorted(add_pids))

    # ------------------------------------------------------------------
    # Step 4: Conservative anti-leakage family assignment
    # ------------------------------------------------------------------
    uf = UnionFind([d["doc_id"] for d in canonical_docs])
    family_edges: list[dict[str, Any]] = []

    def add_edge(a: str, b: str, method: str, detail: Any) -> None:
        if a == b:
            return
        u, v = (a, b) if a < b else (b, a)
        uf.union(u, v)
        family_edges.append({"left_doc_id": u, "right_doc_id": v, "method": method, "detail": detail})

    # 4a. Exact shared WebP image hash and exact 1100 px rendered RGB hash across docs
    docs_by_img: dict[str, set[str]] = defaultdict(set)
    docs_by_rend: dict[str, set[str]] = defaultdict(set)
    for pg in canonical_pages:
        docs_by_img[pg["image_sha256"]].add(pg["doc_id"])
        docs_by_rend[pg["rendered_sha256"]].add(pg["doc_id"])

    for sha_val, dset in sorted(docs_by_img.items()):
        ds = sorted(dset)
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                add_edge(ds[i], ds[j], "image_hash", sha_val)

    for sha_val, dset in sorted(docs_by_rend.items()):
        ds = sorted(dset)
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                add_edge(ds[i], ds[j], "rendered_pixel", sha_val)

    # 4b. Split origin (same source PDF split into main/part/correction/insert)
    docs_by_src: dict[str, list[str]] = defaultdict(list)
    for d in canonical_docs:
        docs_by_src[d["source_sha256"]].append(d["doc_id"])
    for src_sha, ds in sorted(docs_by_src.items()):
        if len(ds) > 1:
            ds_s = sorted(ds)
            for other in ds_s[1:]:
                add_edge(ds_s[0], other, "split_origin", src_sha)

    # 4c. Curated conservative clinical/bibliographic families
    curated_tag_by_doc: dict[str, dict[str, Any]] = {}
    for cfg in CURATED_CLINICAL_FAMILIES:
        matched_doc_ids: list[str] = []
        for pref in cfg["prefixes"]:
            hits = [d["doc_id"] for d in canonical_docs if d["source_sha256"].startswith(pref)]
            assert hits, f"Curated prefix {pref} in {cfg['family_id']} matched no canonical doc"
            matched_doc_ids.extend(hits)
        matched_doc_ids = sorted(set(matched_doc_ids))
        for did in matched_doc_ids:
            curated_tag_by_doc[did] = cfg
        for other in matched_doc_ids[1:]:
            add_edge(
                matched_doc_ids[0],
                other,
                "manual_curated",
                {"group": cfg["family_id"], "rationale": cfg["rationale"]},
            )

    # 4d. Conservative patient-portal families (excluding docs already in clinical families)
    portal_groups: dict[str, list[str]] = defaultdict(list)
    for d in canonical_docs:
        if d["doc_id"] in curated_tag_by_doc:
            continue
        if d["_portal"]:
            portal_groups[d["_portal"]].append(d["doc_id"])
    for portal_id, dids in sorted(portal_groups.items()):
        dids_s = sorted(dids)
        _, rat = PATIENT_PORTAL_META[portal_id]
        for other in dids_s[1:]:
            add_edge(
                dids_s[0],
                other,
                "manual_curated",
                {"group": portal_id, "rationale": rat},
            )

    # Finalize connected components into families table
    edges_by_comp: dict[str, set[str]] = defaultdict(set)
    for e in family_edges:
        root = uf.find(e["left_doc_id"])
        edges_by_comp[root].add(e["method"])

    families_rows: list[dict[str, Any]] = []
    doc_to_family: dict[str, str] = {}

    for comp in uf.components():
        root = uf.find(comp[0])
        methods = sorted(edges_by_comp.get(root, set()))
        total_pages = sum(doc_by_id[did]["page_count"] for did in comp)

        curated_hits = [curated_tag_by_doc[did] for did in comp if did in curated_tag_by_doc]
        portal_hits = sorted(
            {
                doc_by_id[did]["_portal"]
                for did in comp
                if doc_by_id[did]["_portal"] and did not in curated_tag_by_doc
            }
        )
        unique_sources = {doc_by_id[did]["source_sha256"] for did in comp}

        if curated_hits:
            uniq_cur = {c["family_id"]: c for c in curated_hits}
            assert len(uniq_cur) == 1, f"Conflicting curated clinical groups merged: {list(uniq_cur)}"
            cfg = next(iter(uniq_cur.values()))
            fam_id = cfg["family_id"]
            label = cfg["label"]
            rationale = cfg["rationale"]
            basis = ",".join(methods) if methods else "manual_curated"
        elif portal_hits:
            assert len(portal_hits) == 1, f"Conflicting patient portals merged: {portal_hits}"
            fam_id = portal_hits[0]
            label, rationale = PATIENT_PORTAL_META[fam_id]
            basis = ",".join(methods) if methods else "manual_curated"
        elif len(comp) == 1:
            did = comp[0]
            fam_id = f"singleton-{did[:12]}"
            label = make_singleton_label(doc_by_id[did])
            basis = "singleton"
            rationale = (
                "Standalone document with no shared page images, no shared rendered pixels, "
                "and no same-series predecessor/successor."
            )
        elif len(unique_sources) == 1:
            main_candidates = [
                doc_by_id[did] for did in comp if doc_by_id[did]["_segment_role"] != "insert"
            ]
            assert len(main_candidates) == 1, f"Unexpected single-source cluster: {comp}"
            main_doc = main_candidates[0]
            fam_id = f"singleton-{main_doc['doc_id'][:12]}"
            label = make_singleton_label(main_doc)
            basis = ",".join(methods)
            rationale = (
                "Standalone clinical document together with its shared-page sidebar insert "
                "from the same source PDF (no leakage to any external document)."
            )
        else:
            fam_id = f"cluster-{comp[0][:12]}"
            label = f"Linked cluster ({len(comp)} docs; lead: {make_singleton_label(doc_by_id[comp[0]])})"
            basis = ",".join(methods)
            rationale = f"Connected component joined via {basis}."

        for did in comp:
            doc_to_family[did] = fam_id
            doc_by_id[did]["family_id"] = fam_id

        families_rows.append(
            {
                "family_id": fam_id,
                "label": label,
                "basis": basis,
                "doc_count": len(comp),
                "page_count": total_pages,
                "rationale": rationale,
            }
        )

    families_rows.sort(key=lambda r: r["family_id"])
    assert len({r["family_id"] for r in families_rows}) == len(families_rows), "Duplicate family_id!"

    for row in page_lineage_rows:
        row["family_id"] = doc_to_family[row["canonical_doc_id"]]

    for ir in insert_regions:
        ir["family_id"] = doc_to_family[ir["parent_doc_id"]]
        assert ir["family_id"] == doc_to_family[ir["insert_doc_id"]], (
            f"Insert {ir['insert_doc_id']} and parent {ir['parent_doc_id']} in different families!"
        )
        shared_page_references.append(
            {
                "source_page_id": ir["source_page_id"],
                "source_short_id": ir["source_short_id"],
                "source_sha256": ir["source_sha256"],
                "source_page_num": ir["source_page_num"],
                "image_sha256": source_pages[ir["source_page_id"]]["image_sha256"],
                "rendered_sha256": source_pages[ir["source_page_id"]]["rendered_sha256"],
                "family_id": ir["family_id"],
                "primary_doc_id": ir["parent_doc_id"],
                "primary_page_id": ir["parent_page_id"],
                "primary_role": "main",
                "additional_doc_id": ir["insert_doc_id"],
                "additional_page_id": ir["insert_page_id"],
                "additional_source_page_id": ir["insert_source_page_id"],
                "additional_role": "insert",
                "additional_region_box_px": ir["region_box_px"],
                "additional_title": ir["title"],
            }
        )

    # ------------------------------------------------------------------
    # Step 5: Write 4-table SQLite database using corpus/schema.sql verbatim
    # ------------------------------------------------------------------
    db_path = output_dir / "corpus.sqlite"
    con = sqlite3.connect(str(db_path))
    try:
        con.executescript(schema_path.read_text(encoding="utf-8"))
        with con:
            con.executemany(
                """
                INSERT INTO families (family_id, label, basis, doc_count, page_count, rationale)
                VALUES (:family_id, :label, :basis, :doc_count, :page_count, :rationale)
                """,
                families_rows,
            )
            con.executemany(
                """
                INSERT INTO documents (
                    doc_id, family_id, type, doc_role, lang, year, title, issuer, doi,
                    page_count, source_sha256, source_page_start, source_page_end,
                    is_split, pdf_relpath, duplicate_source_count
                ) VALUES (
                    :doc_id, :family_id, :type, :doc_role, :lang, :year, :title, :issuer, :doi,
                    :page_count, :source_sha256, :source_page_start, :source_page_end,
                    :is_split, :pdf_relpath, :duplicate_source_count
                )
                """,
                canonical_docs,
            )
            con.executemany(
                """
                INSERT INTO pages (
                    page_id, doc_id, page_num, printed_page, image_sha256, rendered_sha256,
                    width_px, height_px, image_relpath, source_sha256, source_page_num,
                    source_page_id, source_aliases_json
                ) VALUES (
                    :page_id, :doc_id, :page_num, :printed_page, :image_sha256, :rendered_sha256,
                    :width_px, :height_px, :image_relpath, :source_sha256, :source_page_num,
                    :source_page_id, :source_aliases_json
                )
                """,
                canonical_pages,
            )

        tables = [
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
        ]
        assert tables == ["documents", "families", "page_ocr", "pages"], f"Unexpected tables: {tables}"
        integrity = con.execute("PRAGMA integrity_check").fetchall()
        assert integrity == [("ok",)], f"SQLite integrity check failed: {integrity}"
        fk_violations = con.execute("PRAGMA foreign_key_check").fetchall()
        assert fk_violations == [], f"Foreign key violations: {fk_violations}"
        ocr_cnt = con.execute("SELECT COUNT(*) FROM page_ocr").fetchone()[0]
        assert ocr_cnt == 0, f"page_ocr must be empty after P1, got {ocr_cnt}"
        sum_doc_pages = con.execute("SELECT SUM(page_count) FROM documents").fetchone()[0]
        cnt_pages = con.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
        assert sum_doc_pages == cnt_pages, f"SUM(documents.page_count)={sum_doc_pages} != COUNT(pages)={cnt_pages}"
        sum_fam_docs = con.execute("SELECT SUM(doc_count) FROM families").fetchone()[0]
        sum_fam_pages = con.execute("SELECT SUM(page_count) FROM families").fetchone()[0]
        assert sum_fam_docs == len(canonical_docs) and sum_fam_pages == cnt_pages
    finally:
        con.close()

    # ------------------------------------------------------------------
    # Step 6: Write TSV tables, lineage, shared-page refs, and ID lookup
    # ------------------------------------------------------------------
    family_fields = ["family_id", "label", "basis", "doc_count", "page_count", "rationale"]
    doc_fields = [
        "doc_id", "family_id", "type", "doc_role", "lang", "year", "title", "issuer",
        "doi", "page_count", "source_sha256", "source_page_start", "source_page_end",
        "is_split", "pdf_relpath", "duplicate_source_count",
    ]
    page_fields = [
        "page_id", "doc_id", "page_num", "printed_page", "image_sha256", "rendered_sha256",
        "width_px", "height_px", "image_relpath", "source_sha256", "source_page_num",
        "source_page_id", "source_aliases_count",
    ]

    write_tsv(output_dir / "families.tsv", family_fields, families_rows)
    write_tsv(output_dir / "documents.tsv", doc_fields, canonical_docs)
    write_tsv(output_dir / "pages.tsv", page_fields, canonical_pages)

    if tracked_tsv_dir is not None:
        write_tsv(tracked_tsv_dir / "families.tsv", family_fields, families_rows)
        write_tsv(tracked_tsv_dir / "documents.tsv", doc_fields, canonical_docs)
        write_tsv(tracked_tsv_dir / "pages.tsv", page_fields, canonical_pages)

    lineage_fields = [
        "source_page_id", "source_short_id", "source_sha256", "source_page_num",
        "source_image_sha256", "canonical_page_id", "canonical_doc_id", "canonical_page_num",
        "family_id", "canonical_image_sha256", "rendered_sha256", "is_canonical_source",
        "dedup_reason", "canonical_pdf_relpath", "canonical_image_relpath",
        "additional_canonical_page_ids",
    ]
    write_tsv(output_dir / "page_lineage.tsv", lineage_fields, page_lineage_rows)
    write_jsonl(output_dir / "page_lineage.jsonl", page_lineage_rows)
    write_json(output_dir / "insert_regions.json", insert_regions)
    write_json(output_dir / "shared_page_references.json", shared_page_references)

    # Search-friendly O(1) ID lookup JSON
    by_source_page_id: dict[str, Any] = {}
    by_short_page_id: dict[str, Any] = {}
    by_source_doc_pages: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_image_sha256: dict[str, list[str]] = defaultdict(list)
    by_rendered_sha256: dict[str, list[str]] = defaultdict(list)
    by_webp_sequence: dict[str, str] = {}

    for d in canonical_docs:
        by_webp_sequence[d["_webp_sequence"]] = d["doc_id"]

    for pg in canonical_pages:
        if pg["page_id"] not in by_image_sha256[pg["image_sha256"]]:
            by_image_sha256[pg["image_sha256"]].append(pg["page_id"])
        if pg["page_id"] not in by_rendered_sha256[pg["rendered_sha256"]]:
            by_rendered_sha256[pg["rendered_sha256"]].append(pg["page_id"])

    for lr in page_lineage_rows:
        add_list = [x for x in lr["additional_canonical_page_ids"].split(";") if x]
        entry = {
            "page_id": lr["canonical_page_id"],
            "doc_id": lr["canonical_doc_id"],
            "family_id": lr["family_id"],
            "page_num": lr["canonical_page_num"],
            "image_sha256": lr["canonical_image_sha256"],
            "rendered_sha256": lr["rendered_sha256"],
            "is_canonical_source": bool(lr["is_canonical_source"]),
            "dedup_reason": lr["dedup_reason"],
            "additional_page_ids": add_list,
        }
        by_source_page_id[lr["source_page_id"]] = entry
        by_short_page_id[lr["source_short_id"]] = entry
        by_source_doc_pages[lr["source_sha256"]].append(lr)

    inserts_by_src: dict[str, list[str]] = defaultdict(list)
    for ir in insert_regions:
        inserts_by_src[ir["source_sha256"]].append(ir["insert_doc_id"])

    by_source_doc_id: dict[str, Any] = {}
    for src_sha, lrs in sorted(by_source_doc_pages.items()):
        primary_doc_ids = sorted({x["canonical_doc_id"] for x in lrs})
        extra_doc_ids = sorted(inserts_by_src.get(src_sha, []))
        all_doc_ids = sorted(set(primary_doc_ids) | set(extra_doc_ids))
        fam_ids = sorted({x["family_id"] for x in lrs})
        reasons = sorted({x["dedup_reason"] for x in lrs})
        if all(x["is_canonical_source"] == 1 for x in lrs):
            if extra_doc_ids:
                status = "canonical_with_shared_page_insert"
            elif len(primary_doc_ids) > 1:
                status = "canonical_split"
            else:
                status = "canonical_unmodified"
        elif all(x["is_canonical_source"] == 0 for x in lrs):
            status = "deduplicated_compilation"
        else:
            status = "mixed_compilation"
        by_source_doc_id[src_sha] = {
            "status": status,
            "source_pages": len(lrs),
            "canonical_doc_ids": all_doc_ids,
            "primary_doc_ids": primary_doc_ids,
            "additional_insert_doc_ids": extra_doc_ids,
            "family_ids": fam_ids,
            "dedup_reasons": reasons,
        }

    id_lookup = {
        "schema_version": PIPELINE_VERSION,
        "counts": {
            "source_page_ids": len(by_source_page_id),
            "short_page_ids": len(by_short_page_id),
            "source_doc_ids": len(by_source_doc_id),
            "source_image_sha256": len(by_image_sha256),
            "rendered_sha256": len(by_rendered_sha256),
            "webp_sequences": len(by_webp_sequence),
        },
        "by_source_page_id": by_source_page_id,
        "by_short_page_id": by_short_page_id,
        "by_source_doc_id": by_source_doc_id,
        "by_image_sha256": {k: sorted(v) for k, v in sorted(by_image_sha256.items())},
        "by_rendered_sha256": {k: sorted(v) for k, v in sorted(by_rendered_sha256.items())},
        "by_webp_sequence": dict(sorted(by_webp_sequence.items())),
    }
    write_json(output_dir / "id_lookup.json", id_lookup)

    # ------------------------------------------------------------------
    # Step 7: Scientific invariant checks & summary report
    # ------------------------------------------------------------------
    cross_family_image = sum(1 for dset in docs_by_img.values() if len({doc_to_family[d] for d in dset}) > 1)
    cross_family_render = sum(1 for dset in docs_by_rend.values() if len({doc_to_family[d] for d in dset}) > 1)
    cross_family_split = sum(1 for ds in docs_by_src.values() if len({doc_to_family[d] for d in ds}) > 1)

    # Verify concrete printed-page anchor: ESC 2021 HF page 22 -> printed_page == '3620'
    esc_hf_p22 = next(
        (
            p
            for p in canonical_pages
            if p["page_id"] == "66f14f762d9ed93be7e45532f52e341584cfa69a96a4b48ae6ab5277a1a358e7_p0022"
        ),
        None,
    )
    assert esc_hf_p22 is not None and esc_hf_p22["printed_page"] == "3620", (
        f"Printed page anchor check failed: {esc_hf_p22}"
    )

    pdf_files_written = sorted(pdf_out_dir.glob("*.pdf"))
    assert len(pdf_files_written) == len(canonical_docs)
    for d in canonical_docs:
        p = output_dir / d["pdf_relpath"]
        assert p.exists() and sha256_file(p) == d["doc_id"]
        with fitz.open(p) as chk:
            assert len(chk) == d["page_count"]

    canonical_webp_set = {p["image_sha256"] for p in canonical_pages}
    canonical_render_set = {p["rendered_sha256"] for p in canonical_pages}

    checks: dict[str, bool] = {
        "source_pdfs_verified": len(source_pdf_files) == 204,
        "source_occurrences_verified": len(source_pages) == 2780,
        "segment_plan_partitions_2780_primary_pages": len(covered_primary_slots) == 2780,
        "unique_webp_sequences_match_written_pdfs": (
            len(canonical_docs) == len(groups_by_webp_seq) == len(pdf_files_written)
        ),
        "split_pdf_determinism_verified": determinism_mismatches == 0,
        "split_pdf_render_fidelity_verified": split_render_mismatches == 0,
        "sqlite_exact_4_tables": True,
        "sqlite_integrity_ok": True,
        "sqlite_foreign_keys_ok": True,
        "sqlite_page_ocr_empty": True,
        "lineage_covers_all_2780_occurrences": len(by_source_page_id) == 2780,
        "pages_cover_all_2392_source_webps": (
            canonical_webp_set == all_source_webp_hashes and len(canonical_webp_set) == 2392
        ),
        "lookup_covers_all_2392_source_webps": len(by_image_sha256) == 2392,
        "pages_cover_all_2391_unique_renders": (
            canonical_render_set == all_source_render_hashes and len(canonical_render_set) == 2391
        ),
        "shared_pages_primary_main_and_additional_refs_documented": (
            len(shared_page_references) == len(insert_regions)
            and all(
                lineage_by_src_pid[r["source_page_id"]]["canonical_doc_id"] == r["primary_doc_id"]
                and r["additional_page_id"]
                in lineage_by_src_pid[r["source_page_id"]]["additional_canonical_page_ids"].split(";")
                for r in shared_page_references
            )
        ),
        "zero_cross_family_exact_image": cross_family_image == 0,
        "zero_cross_family_rendered_pixel": cross_family_render == 0,
        "zero_cross_family_split_origin": cross_family_split == 0,
        "printed_page_anchor_3620_verified": esc_hf_p22["printed_page"] == "3620",
        "all_checks_passed": False,
    }
    checks["all_checks_passed"] = all(v is True for k, v in checks.items() if k != "all_checks_passed")
    assert checks["all_checks_passed"], f"Verification checks failed: {checks}"

    summary = {
        "source_pdfs": len(source_pdf_files),
        "source_page_occurrences": len(source_pages),
        "source_unique_webp_images": len(all_source_webp_hashes),
        "source_unique_rendered_pages": len(all_source_render_hashes),
        "candidate_segments": len(segments),
        "candidate_segments_by_role": dict(Counter(s["segment_role"] for s in segments)),
        "unique_webp_sequences": len(canonical_docs),
        "pdfs_unmodified": sum(1 for d in canonical_docs if d["is_split"] == 0),
        "pdfs_split": sum(1 for d in canonical_docs if d["is_split"] == 1),
        "pdfs_by_schema_doc_role": dict(Counter(d["doc_role"] for d in canonical_docs)),
        "pdfs_by_segment_role": dict(Counter(d["_segment_role"] for d in canonical_docs)),
        "pdfs_by_type": dict(Counter(d["type"] for d in canonical_docs)),
        "pdfs_by_lang": dict(Counter(d["lang"] for d in canonical_docs)),
        "pages_total": len(canonical_pages),
        "pages_primary_source": sum(1 for p in canonical_pages if not p["source_page_id"].endswith("#insert")),
        "pages_shared_sidebar_insert": sum(1 for p in canonical_pages if p["source_page_id"].endswith("#insert")),
        "pages_unique_webp_images": len(canonical_webp_set),
        "pages_unique_rendered_rgb": len(canonical_render_set),
        "lineage_rows_by_dedup_reason": dict(Counter(r["dedup_reason"] for r in page_lineage_rows)),
        "families_total": len(families_rows),
        "families_multi_doc": sum(1 for f in families_rows if f["doc_count"] > 1),
        "families_singleton": sum(1 for f in families_rows if f["doc_count"] == 1),
    }

    output_files = [
        output_dir / "families.tsv",
        output_dir / "documents.tsv",
        output_dir / "pages.tsv",
        output_dir / "corpus.sqlite",
        output_dir / "page_lineage.tsv",
        output_dir / "page_lineage.jsonl",
        output_dir / "id_lookup.json",
        output_dir / "insert_regions.json",
        output_dir / "shared_page_references.json",
    ]
    if tracked_tsv_dir is not None:
        output_files.extend(
            [
                tracked_tsv_dir / "families.tsv",
                tracked_tsv_dir / "documents.tsv",
                tracked_tsv_dir / "pages.tsv",
            ]
        )

    output_hashes = {
        str(p.relative_to(repo_root)) if p.is_relative_to(repo_root) else str(p): {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }
        for p in output_files
    }
    pdf_bundle_sha = hashlib.sha256(
        "\n".join(f"{d['doc_id']}  {d['pdf_relpath']}" for d in canonical_docs).encode("utf-8")
    ).hexdigest()

    build_manifest = {
        "pipeline": "step1/s1_split_dedup/split_dedup.py",
        "pipeline_version": PIPELINE_VERSION,
        "created_utc": started_utc,
        "counts": {
            "families": len(families_rows),
            "documents": len(canonical_docs),
            "pages": len(canonical_pages),
            "page_ocr": 0,
            "lineage_rows": len(page_lineage_rows),
            "shared_page_references": len(shared_page_references),
        },
        "pdf_manifest_sha256": pdf_bundle_sha,
        "outputs": output_hashes,
        "checks": checks,
    }
    write_json(output_dir / "manifest.json", build_manifest)

    # ------------------------------------------------------------------
    # Step 8: Write immutable run directory under runs/sequences-<ts>-<hash>/
    # ------------------------------------------------------------------
    finished_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    runtime_sec = round(time.monotonic() - t0, 3)
    ts_compact = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"sequences-{ts_compact}-{pdf_bundle_sha[:12]}"
    run_dir: Path | None = None

    if write_run_log:
        run_dir = repo_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        run_manifest = {
            "run_id": run_id,
            "step": "P1-sequences-catalog",
            "pipeline": "step1/s1_split_dedup/split_dedup.py",
            "pipeline_version": PIPELINE_VERSION,
            "pipeline_sha256": sha256_file(Path(__file__).resolve()),
            "git_commit": git_head(repo_root),
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "runtime_seconds": runtime_sec,
            "seed": None,
            "deterministic": True,
            "aborts": 0,
            "hardware": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpu_count": os.cpu_count(),
                "gpu_used": False,
            },
            "software": {
                "python": sys.version.split()[0],
                "pymupdf": list(fitz.version),
                "pillow": getattr(Image, "__version__", "unknown"),
                "sqlite3": sqlite3.sqlite_version,
            },
            "parameters": {
                "render_width_px": RENDER_WIDTH_PX,
                "verify_determinism": verify_determinism,
                "dedup_key": "exact_ordered_webp_sha256_sequence",
                "canonical_tiebreak": (
                    "standalone_unmodified_pdf_first_then_non_insert_then_lex_sha256_then_first_page"
                ),
                "split_pdf_producer": SPLIT_PDF_PRODUCER,
                "shared_page_policy": "primary_main_work_with_additional_insert_reference",
                "insert_schema_doc_role": "part",
                "insert_source_page_id_suffix": "#insert",
                "segments_plan": str(segments_csv.relative_to(repo_root))
                if segments_csv.is_relative_to(repo_root)
                else str(segments_csv),
            },
            "input_hashes": input_hashes,
            "output_hashes": output_hashes,
            "pdf_manifest_sha256": pdf_bundle_sha,
            "counts": build_manifest["counts"],
            "printed_page_provenance": dict(Counter(p["_printed_basis"] for p in canonical_pages)),
            "checks": checks,
        }
        write_json(run_dir / "manifest.json", run_manifest)
        write_json(run_dir / "checks.json", checks)
        write_jsonl(run_dir / "family_edges.jsonl", family_edges)
        write_json(run_dir / "summary.json", summary)

    return {
        "run_id": run_id,
        "run_dir": str(run_dir) if run_dir is not None else None,
        "runtime_seconds": runtime_sec,
        "pdf_manifest_sha256": pdf_bundle_sha,
        "counts": build_manifest["counts"],
        "summary": summary,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CardioCite P1: deterministic 230 unique WebP-sequence PDF catalog reconstruction."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="Path to CardioCite repository root (default: two levels above script).",
    )
    parser.add_argument(
        "--segments-csv",
        type=Path,
        default=None,
        help="Path to public numeric segment boundary plan CSV (default: <repo-root>/corpus/segments.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output build directory (default: <repo-root>/build/corpus).",
    )
    parser.add_argument(
        "--tracked-tsv-dir",
        type=Path,
        default=None,
        help="Optional directory to also write tracked families.tsv, documents.tsv, pages.tsv.",
    )
    parser.add_argument(
        "--skip-determinism-check",
        action="store_true",
        help="Skip double-write byte-identity verification on split PDFs.",
    )
    parser.add_argument(
        "--no-run-log",
        action="store_true",
        help="Skip writing an immutable run directory under runs/.",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    segments_csv = (args.segments_csv or (repo_root / "step1/s1_split_dedup/segments.csv")).resolve()
    output_dir = (args.output_dir or (repo_root / "build" / "corpus")).resolve()
    tracked_tsv_dir = args.tracked_tsv_dir.resolve() if args.tracked_tsv_dir is not None else None

    result = reconstruct_sequences(
        repo_root=repo_root,
        segments_csv=segments_csv,
        output_dir=output_dir,
        tracked_tsv_dir=tracked_tsv_dir,
        verify_determinism=not args.skip_determinism_check,
        write_run_log=not args.no_run_log,
    )
    print(json.dumps(result["counts"], indent=2))
    print(f"PDF bundle manifest SHA-256: {result['pdf_manifest_sha256']}")
    print(f"Run ID: {result['run_id']} ({result['runtime_seconds']}s)")
    print(f"All checks passed: {result['checks']['all_checks_passed']}")


if __name__ == "__main__":
    main()
