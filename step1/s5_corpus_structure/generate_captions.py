"""Figure captioning with page, crop and optional read-only access to the full PDF.

Model settings are configured in step1/models.json (`captions`) and called via the
provider-agnostic ChatClient in core/llm.py. No benchmark or answer is an input.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pymupdf as pdf

INSTRUCTION = Path(__file__).with_name("caption_prompt.txt").read_text(encoding="utf-8")
FIELDS = {"action", "caption", "source_page", "kind", "crop_status", "note"}
KINDS = {"chart", "diagram", "illustration", "photo", "icon", "document", "table", "other"}
STATUS = {"complete", "partial", "mismatch", "uncertain"}
ORIGINS = {"keep": "printed", "transcribe": "recovered", "describe": "generated"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(value, packet, seen):
    require(isinstance(value, dict) and set(value) == FIELDS, "use exactly the six requested fields")
    require(
        value["action"] in ORIGINS and value["kind"] in KINDS and value["crop_status"] in STATUS,
        "unknown enum",
    )
    num = value["source_page"]
    require(type(num) is int and num in seen, "source_page must be a viewed physical PDF page")
    require(
        isinstance(value["note"], str) and (value["crop_status"] == "complete" or value["note"].strip()),
        "describe any crop issue in note",
    )
    text = value["caption"]
    require(
        isinstance(text, str)
        and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]|<\s*(script|iframe|img|object)\b", text, re.I),
        "invalid text",
    )
    if value["action"] == "keep":
        require(
            bool(packet["caption"].strip()) and not text.strip(),
            "keep requires an existing caption and an empty response caption",
        )
    else:
        require(bool(text.strip()), "supply the caption")
    if value["action"] == "describe":
        require(
            num == packet["page"] and len(text.strip().split()) >= 3, "describe the target on its own page"
        )
    return value


def enriched(fig, decision, packet, model):
    """Keep the original display field and the provenance of any addition distinct."""
    require(
        fig["caption"] == packet["caption"]
        and fig["sha256"] == packet["crop_sha256"]
        and fig["box"] == packet["box_px"],
        "changed graphic",
    )
    origin = ORIGINS[decision["action"]]
    caption = fig["caption"] if origin == "printed" else decision["caption"].strip()
    require(bool(caption.strip()), "missing caption")
    return dict(
        fig,
        caption=caption,
        caption_before=fig["caption"],
        caption_origin=origin,
        caption_source_page=decision["source_page"],
        caption_model=model,
        kind=decision["kind"],
        crop_status=decision["crop_status"],
        caption_note=decision["note"],
    )


def request_page(document, query, target):
    require(query["tool"] == "pdf_page" and set(query) <= {"tool", "page", "box"}, "unknown tool")
    index = query["page"]
    require(type(index) is int and 1 <= index <= len(document), "page outside this document")
    page = document[index - 1]
    box = query.get("box", [0, 0, 1000, 1000])
    require(
        type(box) is list
        and len(box) == 4
        and all(type(x) in (float, int) for x in box)
        and 0 <= box[0] < box[2] <= 1000
        and 0 <= box[1] < box[3] <= 1000,
        "invalid normalized rectangle",
    )
    rect = page.rect
    clip = pdf.Rect(*(p * v / 1000 for p, v in zip(box, [rect.width, rect.height] * 2, strict=True)))
    zoom = min(15, 2200 / max(clip.height, clip.width))
    require(min(clip.height, clip.width) * zoom >= 1, "empty detail")
    page.get_pixmap(matrix=pdf.Matrix(zoom, zoom), clip=clip, colorspace=pdf.csRGB, alpha=False).save(
        target
    )
    return index


def caption(packet, document, page, figure, work, send):
    """send(turn, instruction, local_images) returns one JSON string."""
    require(
        checksum(page) == packet["image_sha256"] and checksum(figure) == packet["crop_sha256"],
        "image identity",
    )
    require(checksum(document) == packet["document_sha256"], "PDF identity")
    images = [page, figure]
    prompt = INSTRUCTION + "\n\n[SOURCE PACKET]\n" + json.dumps(packet, ensure_ascii=False, sort_keys=True)
    seen = {packet["page"]}
    with pdf.open(document) as doc:
        require(len(doc) == packet["pages"] and 1 <= packet["page"] <= len(doc), "physical page index")
        failures = 0
        for turn in range(12):
            q = prompt + ("\nGive your final six-field JSON decision now." if turn >= 10 else "")
            raw = send(turn, q, images)
            try:
                value = json.loads(raw)
                if isinstance(value, dict) and "tool" in value and turn < 10:
                    target = work / f"detail-{turn}.png"
                    number = request_page(doc, value, target)
                    images.append(target)
                    seen.add(number)
                    prompt += "\n[READ-ONLY PDF TOOL] Image " + str(len(images)) + " = " + json.dumps(value)
                    continue
                return validate(value, packet, seen)
            except (TypeError, KeyError, ValueError) as err:
                failures += 1
                if failures > 2:
                    raise
                message = str(err) if type(err) is ValueError else "use valid JSON matching the schema"
                prompt += "\n[FORMAT CHECK] " + message + ". Return a valid object for this item."
    raise ValueError("no caption decision")
