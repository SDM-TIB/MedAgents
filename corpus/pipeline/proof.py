"""Document proof: render overlapping magnifications from the original PDF for Terra."""

from __future__ import annotations

import csv
import hashlib
import json
import struct
import threading
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont
import pymupdf

from corpus.pipeline.blocks import pixels, FIGURE
from infra.record import ROOT, sha, write
from infra.vision import digest, picture, text

DRAFT = ROOT / "build/page_ocr"
VERIFIED = DRAFT / "verified"
TILES = {
    "TL": [0, 0, 540, 540],
    "TR": [460, 0, 1000, 540],
    "BL": [0, 460, 540, 1000],
    "BR": [460, 460, 1000, 1000],
}
# Only the native PDF library is serialized. CLI calls run independently.
PDF_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def catalogue():
    with (ROOT / "corpus/pages.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    result = {}
    for page in sorted(rows, key=lambda x: (x["doc_id"], int(x["page_num"]))):
        result.setdefault(page["image_sha256"], page)
    return result


@lru_cache(maxsize=256)
def source_path(source):
    path = ROOT / "data/original-pdfs" / (source + ".pdf")
    if len(source) != 64 or sha(path) != source:
        raise ValueError("unverified source")
    return path


def render(row):
    """Match the 1100px reference render, then sample the PDF again at twice the width."""
    path = source_path(row["source_sha256"])
    with PDF_LOCK, pymupdf.open(path) as pdf:
        page = pdf[int(row["source_page_num"]) - 1]

        def raster(width):
            scale = width / page.rect.width
            return page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False, annots=True
            )

        reference = raster(1100)
        rgb_hash = hashlib.sha256(struct.pack(">II", reference.width, reference.height))
        rgb_hash.update(reference.samples)
        if rgb_hash.hexdigest() != row["rendered_sha256"]:
            raise ValueError("PDF render identity")
        pix = raster(2200)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def code(key, label):
    n = int(hashlib.sha256((key + ":" + label + ":cc-proof-1").encode()).hexdigest(), 16)
    return str(10000 + n % 90000)


def tile(page, box, label, check):
    cut = page.crop(pixels(box, page.size))
    framed = Image.new("RGB", (cut.width, cut.height + 86), "#14283d")
    framed.paste(cut, (0, 86))
    ImageDraw.Draw(framed).text(
        (24, 12), f"{label}    {check}", fill="white", font=ImageFont.load_default(size=49)
    )
    return framed


def gaps(readings, draft, size):
    """Geometry hints only. Never insert an unread region by rule."""
    covered = [x["box"] for x in draft["layout_json"] if x["type"] not in FIGURE and x["text"].strip()]
    suspects = []
    for k, item in readings.items():
        if item["type"] in FIGURE or len(item["text"].strip()) < 4:
            continue
        x, y, X, Y = pixels(item["box"], size)
        area = (X - x) * (Y - y)
        overlap = sum(
            max(0, min(X, c) - max(x, a)) * max(0, min(Y, d) - max(y, b)) for a, b, c, d in covered
        )
        if overlap < area * 0.42:
            suspects.append(k)
    return suspects


def validate(review, key, draft):
    if not isinstance(review, dict) or set(review) != {
        "views",
        "coverage",
        "tables_and_notes",
        "graphics",
        "action",
        "findings",
        "program",
    }:
        raise ValueError("return the exact outer proof schema with all seven keys")
    views = review["views"]
    if not isinstance(views, dict) or set(views) != set(TILES):
        raise ValueError("inspect all four zoom views TL TR BL BR")
    for label in TILES:
        data = views[label]
        if not isinstance(data, dict) or str(data.get("code")) != code(key, label):
            raise ValueError("inspect the band on " + label + " again and read its digits literally")
        anchor = data.get("anchor")
        if not isinstance(anchor, str) or not 1 <= len(anchor.strip()) <= 100:
            raise ValueError("include short visible anchor in " + label)
    if any(review[k] != "checked" for k in ("coverage", "tables_and_notes", "graphics")):
        raise ValueError("all three inspections are required")
    findings = review["findings"]
    if not isinstance(findings, list) or any(not isinstance(s, str) or not s.strip() for s in findings):
        raise ValueError("findings must be short strings")
    if review["action"] == "keep" and review["program"] is None and findings == []:
        return draft
    candidate = review["program"]
    if review["action"] != "replace" or not findings or not isinstance(candidate, dict):
        raise ValueError(
            "use keep, empty findings and null program, or replace with findings and full program"
        )
    if set(candidate) != {
        "base",
        "order",
        "changes",
        "section_path",
        "printed_page",
        "figures",
        "blank",
        "uncertainties",
    }:
        raise ValueError("corrected inner program must have exactly the eight editor keys")
    if any(
        code(key, label) in json.dumps(candidate) and code(key, label) not in json.dumps(draft)
        for label in TILES
    ):
        raise ValueError("check bands are outside the printed page")
    return candidate


class Proof:
    def __init__(self, key, doc):
        self.key = key
        self.row = catalogue()[key]
        if doc != self.row["doc_id"]:
            raise ValueError("worker assigned to different document")
        path = DRAFT / (key + ".json")
        self.page = json.loads(path.read_bytes())
        src = ROOT / "runs" / self.page["run_id"] / key
        self.draft = json.loads((src / "decision.json").read_bytes())
        self.prior_hash = sha(path)
        if (
            json.loads((src / "derived.json").read_bytes())["sha256"] != self.prior_hash
            or digest(self.draft) != self.page["raw_sha256"]
            or self.page["image_sha256"] != key
        ):
            raise ValueError("draft binding")

    def add_views(self, root, data, readings, size, hashes):
        if hashes != self.page["inputs"]:
            raise ValueError("OCR changed since draft")
        self.large = render(self.row)
        for label, box in TILES.items():
            detail = tile(self.large, box, label, code(self.key, label))
            data.extend(
                [
                    text(f"PDF magnification {label} at {box}. Ignore the check band as page content."),
                    picture(detail),
                ]
            )
        possible = gaps(readings, self.page, size)
        data.append(
            text(
                "Draft editing program (unverified):\n"
                + json.dumps(self.draft, ensure_ascii=False)
                + "\nBlocks with little geometric overlap with the draft text, for visual checking only: "
                + json.dumps(possible)
            )
        )
        self.source = dict(
            image_sha256=self.key,
            page_id=self.row["page_id"],
            source_sha256=self.row["source_sha256"],
            source_page_num=int(self.row["source_page_num"]),
            rendered_sha256=self.row["rendered_sha256"],
            high_resolution=list(self.large.size),
            tiles=TILES,
            draft_sha256=self.prior_hash,
            draft_run_id=self.page["run_id"],
            draft_model=self.page["model"],
            geometry_alerts=possible,
        )
        write(root / "proof-source.json", self.source)

    def verify(self, review):
        self.review = review
        return validate(review, self.key, self.draft)

    def finish(self, root, step):
        write(root / "proof.json", self.review)
        return {
            "draft_sha256": self.prior_hash,
            "review_sha256": digest(self.review),
            "action": self.review["action"],
            "step": step,
            "views": list(TILES),
        }
