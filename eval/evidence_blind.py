"""Layer 3. Verify cited original images, never OCR or the reference boxes."""

from __future__ import annotations

import csv
import io
import random
import threading
from collections import defaultdict
from pathlib import Path

from PIL import Image

from .core import DIGEST, ROOT, derive_seed, digest, require, string
from .grouping import keyed_schema, normalize
from .judge import INT, TEXT, array, check, choice, indexed, record

MIME = {"WEBP": "image/webp", "JPEG": "image/jpeg", "PNG": "image/png"}


def inside(box, width, height):
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(type(n) is int for n in box)
        and 0 <= box[0] < box[2] <= width
        and 0 <= box[1] < box[3] <= height
    )


class Pages:
    """The candidate never controls a file path. Resolve IDs through the locked catalogue."""

    def __init__(self, path, root=None):
        self.catalogue = {}
        self.root = Path(root or ROOT)
        self.inspected = {}
        self._inspection_lock = threading.Lock()
        with open(path, encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                pid = row["page_id"]
                require(string(pid) and pid not in self.catalogue, "Invalid page catalogue")
                require(DIGEST.fullmatch(row["image_sha256"]), "Invalid image hash")
                self.catalogue[pid] = row
        require(self.catalogue, "Empty page catalogue")

    def get_path(self, relpath):
        require(
            string(relpath) and not Path(relpath).is_absolute() and ".." not in Path(relpath).parts,
            "Invalid original image path",
        )
        path = (self.root / relpath).resolve()
        require(
            path.is_relative_to(self.root.resolve()) or path.is_relative_to((self.root / "data").resolve()),
            "Image path outside the local project",
        )
        return path

    def load(self, pid):
        row = self.catalogue[pid]
        path = self.get_path(row["image_relpath"])
        binary = path.read_bytes()
        require(digest(binary) == row["image_sha256"], "Original image hash mismatch")
        with self._inspection_lock:
            metadata = self.inspected.get(pid)
        if metadata is None:
            with Image.open(io.BytesIO(binary)) as image:
                require(image.format in MIME and getattr(image, "n_frames", 1) == 1, "Unsupported image")
                require(image.getexif().get(274, 1) == 1, "Original image has non-default orientation")
                width, height = image.size
                require(
                    width == int(row["width_px"]) and height == int(row["height_px"]),
                    "Original dimensions disagree with catalogue",
                )
                mime = MIME[image.format]
                image.load()
            inspected = {
                "page_id": pid,
                "doc_id": row["doc_id"],
                "image_sha256": row["image_sha256"],
                "source_sha256": row.get("source_sha256"),
                "source_page_num": int(row["source_page_num"]) if row.get("source_page_num") else None,
                "source_page_id": row.get("source_page_id"),
                "page_num": int(row["page_num"]),
                "printed_page": row.get("printed_page") or None,
                "image": row["image_relpath"],
                "width_px": width,
                "height_px": height,
                "mime": mime,
            }
            with self._inspection_lock:
                metadata = self.inspected.setdefault(pid, inspected)
        return metadata, binary

    def validate_references(self, qs):
        for q in qs.values():
            for e in q["evidence"]:
                pid = e["page_id"]
                require(pid in self.catalogue, "Reference page absent from catalogue")
                meta = self.inspected[pid] if pid in self.inspected else self.load(pid)[0]
                require(
                    self.get_path(e["image"]) == self.get_path(meta["image"])
                    and e["image_sha256"] == meta["image_sha256"],
                    "Reference image mismatch",
                )
                require(inside(e["box"], meta["width_px"], meta["height_px"]), "Invalid reference box")


EVIDENCE = """Examine only these original page images. For each atomic proposition, decide
whether the visible material fully supports it, contradicts it, lacks support, or is unreadable.
A negative or qualified claim requires its exact meaning, not just a related topic. Check headers,
row alignment, units, footnotes, recommendation colors and legends, arrows with correct direction,
conditions, population and version. Do not rely on OCR or outside knowledge. Return one assessment
per atom ID. Locate every necessary region for support or contradiction using the supplied image
label and a tight rectangle. Use integer coordinates from 0 to 1000 relative to each FULL image,
origin top left, x horizontal, y vertical. Include separate regions for headings and exceptions
when relevant. Give a brief description of what is visible at each rectangle. Do not mark an
entire page. Supported and contradicted verdicts each require at least one visible region for
that atom. A comparison needs the regions showing each input to the comparison. If a necessary
region cannot be located, return unsupported or unreadable and an empty regions array.
For unsupported or unreadable claims never mark a related but insufficient region. Do not invent coordinates."""
REGION = record(image=TEXT, x0=INT, y0=INT, x1=INT, y1=INT, detail=TEXT)
EVIDENCE_SCHEMA = record(
    assessments=array(
        record(
            id=TEXT,
            verdict=choice("supported", "contradicted", "unsupported", "unreadable"),
            regions=array(REGION),
            reason=TEXT,
        )
    )
)


def pixel_region(region, aliases):
    check(region["image"] in aliases, "unknown_image_label")
    meta = aliases[region["image"]]
    normalized = [region[key] for key in ("x0", "y0", "x1", "y1")]
    check(inside(normalized, 1000, 1000) and normalized != [0, 0, 1000, 1000], "invalid_judge_box")
    w, h = meta["width_px"], meta["height_px"]
    x0, y0, x1, y1 = normalized
    box = [x0 * w // 1000, y0 * h // 1000, (x1 * w + 999) // 1000, (y1 * h + 999) // 1000]
    check(inside(box, w, h), "invalid_projected_box")
    return {**meta, "box": box, "box_1000": normalized, "detail": region["detail"]}


def assessment_schema(aliases):
    """Match the pre-existing region rule during decoding as well as local validation."""
    region = record(image=choice(*aliases), x0=INT, y0=INT, x1=INT, y1=INT, detail=TEXT)
    return {
        "anyOf": [
            record(
                verdict=choice("supported", "contradicted"),
                regions={**array(region), "minItems": 1},
                reason=TEXT,
            ),
            record(
                verdict=choice("unsupported", "unreadable"),
                regions={**array(region), "maxItems": 0},
                reason=TEXT,
            ),
        ]
    }


def evidence(judge, pages, q, atoms):
    """One call per distinct set of citations. Never use a different claim's pages to rescue it."""
    groups = defaultdict(list)
    for atom in atoms:
        groups[tuple(sorted(atom["pages"]))].append(atom)
    results, used = {}, defaultdict(set)
    for ids, group in groups.items():
        missing = [pid for pid in ids if pid not in pages.catalogue]
        present = [pid for pid in ids if pid in pages.catalogue]
        if not present:
            for a in group:
                results[a["atom_id"]] = {
                    **a,
                    "verdict": "unknown_page" if ids else "uncited",
                    "regions": [],
                    "missing_pages": missing,
                }
            continue
        random.Random(derive_seed("image-order", q["question_id"], ids)).shuffle(present)
        aliases, images = {}, []
        for i, pid in enumerate(present, 1):
            alias = f"P{i}"
            meta, binary = pages.load(pid)
            aliases[alias] = meta
            images.append((alias, meta["mime"], binary))
        data = {"question": q["question"], "atoms": {a["atom_id"]: a["text"] for a in group}}
        schema = record(assessments=keyed_schema(data["atoms"], assessment_schema(aliases)))
        verdicts = normalize(judge("evidence", EVIDENCE + " Return assessments as an object keyed by exact atom IDs.", data, schema, images),
                             "assessments", data["atoms"], schema)
        items = indexed(verdicts["assessments"], data["atoms"])
        for a in group:
            item = items[a["atom_id"]]
            regions = [pixel_region(r, aliases) for r in item["regions"]]
            positive_or_negative = item["verdict"] in {"supported", "contradicted"}
            check(bool(regions) == positive_or_negative, "inconsistent_regions")
            if item["verdict"] == "supported":
                used[a["claim_id"]].update(r["page_id"] for r in regions)
            results[a["atom_id"]] = {
                **a,
                "verdict": item["verdict"],
                "regions": regions,
                "reason": item["reason"],
                "missing_pages": missing,
            }
    assessed = [results[a["atom_id"]] for a in atoms]
    unused = {a["claim_id"]: sorted(set(a["pages"]) - used[a["claim_id"]]) for a in atoms}
    ok = bool(atoms) and all(a["verdict"] == "supported" for a in assessed) and not any(unused.values())
    return {"pass": ok, "atoms": assessed, "unused_citations": unused}
