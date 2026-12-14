"""Small, self-contained search demonstration. No dependency on the research corpus."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RIGHTS = "docs/OA-rights.tsv"
RIGHTS_SHA = "d5115d324cb6e8002f6ad637b48885465087a811520e6fea945dae6fa5174421"
RECORD = "corpus/sample_oa/abstract.json"
IMAGE = "corpus/sample_oa/abstract.png"
DEFAULT_QUERY = "congenital heart disease"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(root=ROOT):
    """Verify every shipped data file against the pinned rights register before display."""
    ledger = (root / RIGHTS).read_bytes()
    require(digest(ledger) == RIGHTS_SHA, "The rights register changed")
    entries = list(csv.DictReader(io.StringIO(ledger.decode("utf-8")), delimiter="\t"))
    require(len(entries) == 2 and {e["path"] for e in entries} == {RECORD, IMAGE}, "Unexpected assets")
    assets = {}
    for entry in entries:
        path = root / entry["path"]
        require(
            not path.is_symlink() and path.resolve().is_relative_to(root.resolve()), "Invalid asset path"
        )
        raw = path.read_bytes()
        require(digest(raw) == entry["sha256"], "An asset differs from the rights register")
        assets[entry["path"]] = raw
    record, image = json.loads(assets[RECORD]), assets[IMAGE]
    require(record["scope"] == "standalone_demo_only" and record["license"] == "CC-BY-4.0", "Wrong scope")
    for e in entries:
        require(
            e["license_url"] == record["license_url"]
            and e["source_pdf_sha256"] == record["pdf_sha256"]
            and e["authors"] == " · ".join(record["authors"]),
            "Conflicting attribution",
        )
    require(digest(image) == record["image_sha256"], "Image identity mismatch")
    w, h = struct.unpack(">II", image[16:24])
    require([w, h] == record["size_px"], "Unexpected crop dimensions")
    for entry in record["passages"]:
        require(
            all(0 <= a < c <= w and 0 <= b < d <= h for a, b, c, d in entry["boxes_px"]),
            "Invalid crop coordinates",
        )
    return record, image


def tokens(text):
    return set(re.findall("[a-z0-9]+", text.lower()))


def search(record, query):
    """Rank by unique query terms present, preserving source order for ties."""
    terms = tokens(query)
    matches = []
    for passage in record["passages"]:
        common = terms & tokens(passage["text"])
        if common:
            matches.append({**passage, "matched": sorted(common)})
    return sorted(matches, key=lambda x: -len(x["matched"]))
