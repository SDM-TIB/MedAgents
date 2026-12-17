"""Transcribe the printed text inside every figure crop, once per distinct crop.

The model reads all visible labels with their position inside the crop. The result is stored
as `transcription` in each entry of `page_ocr.figures`. Model settings: step1/models.json
(`figure_transcription`), called via the provider-agnostic client in core/llm.py.
"""

import hashlib
import json
import re
import threading
from pathlib import Path

import pymupdf
from PIL import Image

INSTRUCTION = Path(__file__).with_name("figure_transcription_prompt.txt").read_text(encoding="utf-8")
VERSION = "figure-transcription-v1"
PDF_LOCK = threading.Lock()
MAX_ZOOMS = 5


def check(ok, issue):
    if not ok:
        raise ValueError(issue)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rectangle(box):
    check(
        isinstance(box, list)
        and len(box) == 4
        and all(type(v) is int for v in box)
        and 0 <= box[0] < box[2] <= 1000
        and 0 <= box[1] < box[3] <= 1000,
        "Expected integer crop-relative rectangle in 0..1000 with positive width and height.",
    )
    return box


def validate(value):
    check(isinstance(value, dict) and set(value) == {"status", "regions"}, "Use only status and regions.")
    status, regions = value["status"], value["regions"]
    check(
        isinstance(regions, list) and status in ("read", "partial", "no_text"),
        "Invalid status or region list.",
    )
    check((status == "no_text") == (not regions), "Use no_text exactly when regions is empty.")
    seen = set()
    uncertain = False
    for region in regions:
        check(
            isinstance(region, list) and len(region) == 6,
            "Expected [left,top,right,bottom,text,uncertain].",
        )
        rectangle(region[:4])
        text, flag = region[4:]
        check(
            isinstance(text, str) and text.strip() and isinstance(flag, bool),
            "Nonempty text and boolean required.",
        )
        check(
            not re.search(
                r"[\x00-\x08\x0b\x0c\x0e-\x1f]|\x60{3}|<\s*(script|iframe|img|object)\b", text, re.I
            ),
            "Use plain printed text only.",
        )
        check("[unclear]" not in text.lower() or flag, "Mark uncertain regions true.")
        identity = tuple(region[:5])
        check(identity not in seen, "Duplicate region.")
        seen.add(identity)
        uncertain |= flag
    check((status == "partial") == uncertain, "Use partial exactly when some region is uncertain.")
    return value


def page_box(box, crop):
    x, y, r, b = crop
    a, t, c, d = rectangle(box)
    return [
        x + a * (r - x) // 1000,
        y + t * (b - y) // 1000,
        x + (c * (r - x) + 999) // 1000,
        y + (d * (b - y) + 999) // 1000,
    ]


def render(document, number, size, box, path):
    with PDF_LOCK, pymupdf.open(document) as doc:
        page = doc[number - 1]
        rect = page.rect
        clip = pymupdf.Rect(
            *(v * q / n for v, q, n in zip(box, [rect.width, rect.height] * 2, size * 2, strict=True))
        )
        zoom = min(20, 2200 / max(clip.width, clip.height))
        check(min(clip.width, clip.height) * zoom >= 1, "Empty magnification.")
        page.get_pixmap(
            matrix=pymupdf.Matrix(zoom, zoom), clip=clip, colorspace=pymupdf.csRGB, alpha=False
        ).save(path)


def inspect_crop(packet, document, page, figure, work, send):
    """Run on a single page PDF, matching page raster and exact figure PNG."""
    check(
        sha(figure) == packet["crop_sha256"]
        and sha(page) == packet["image_sha256"]
        and sha(document) == packet["page_pdf_sha256"],
        "Source digest mismatch.",
    )
    size = packet["page_size_px"]
    crop = packet["box_px"]
    with Image.open(figure) as f, Image.open(page) as img:
        check(
            list(img.size) == size
            and 0 <= crop[0] < crop[2] <= size[0]
            and 0 <= crop[1] < crop[3] <= size[1],
            "Image geometry.",
        )
        patch = img.crop(crop).convert("RGB")
        check(f.size == patch.size and f.convert("RGB").tobytes() == patch.tobytes(), "Crop pixels.")
    detail = work / "graphic.png"
    render(document, 1, size, crop, detail)
    images = [figure, detail, page]
    prompt = INSTRUCTION + "\n\n[SOURCE GEOMETRY]\n" + json.dumps(packet, sort_keys=True)
    failures = 0
    zooms = 0
    for turn in range(MAX_ZOOMS + 3):
        q = prompt + ("\nReturn the final JSON transcription now." if zooms == MAX_ZOOMS else "")
        answer = send(turn, q, images)
        try:
            result = json.loads(answer)
            if (
                isinstance(result, dict)
                and set(result) == {"tool", "box"}
                and result["tool"] == "zoom"
                and zooms < MAX_ZOOMS
            ):
                box = rectangle(result["box"])
                target = work / f"detail-{turn}.png"
                render(document, 1, size, page_box(box, crop), target)
                zooms += 1
                images.append(target)
                prompt += f"\n[PDF ZOOM] Image {len(images)} is the requested region {json.dumps(box)} in image 1."
                continue
            return validate(result)
        except (ValueError, TypeError) as err:
            failures += 1
            if failures > 2:
                raise
            reason = str(err) if type(err) is ValueError else "Invalid JSON structure."
            prompt += "\n[FORMAT CHECK] " + reason + " Return the complete object for the original crop."
    raise ValueError("No valid figure reading.")


def transcription(value):
    """All transcribed text of one figure in reading order; empty when the figure has no text."""
    return "\n".join(region[4].strip() for region in validate(value)["regions"])


def enriched(fig, value, model):
    """Attach the transcription to one figure entry of page_ocr.figures."""
    return dict(fig, transcription=transcription(value), transcription_model=model)
