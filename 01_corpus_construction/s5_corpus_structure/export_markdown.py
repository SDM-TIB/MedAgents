"""Build the publication view in reading order without mutating page-level model records."""

from __future__ import annotations

import html
import re
from collections import defaultdict

from step1.s3_ocr_three_readers.lib.blocks import FIGURE
from core.vision import digest

_TAG = re.compile(r"<[^>]{1,256}>")
_NUMBER = re.compile(r"^([1-9]\d?(?:\.\d{1,2}){0,6})\.?\s+(?=[^\W\d_])", re.UNICODE)
_LABEL = re.compile(
    r"^\s*((?:Fig(?:ure)?\.?|Abb(?:ildung)?\.?)\s*(?:[A-Z]?\d+[A-Za-z]?|[IVX]+))(?=[\s.,:;()–\-]|$)", re.I
)


def plain(s):
    return " ".join(html.unescape(_TAG.sub(" ", s)).lstrip(" \n#*").split())


def number(label):
    m = _NUMBER.match(plain(label))
    return tuple(m.group(1).split(".")) if m else None


class Sections:
    """Conservative document-local heading inheritance, with the exact source addresses."""

    def __init__(self):
        self.parents = {}
        self.last = None

    def path(self, page, draft):
        position = (page["doc_id"], int(page["page_num"]))
        if self.last != (position[0], position[1] - 1):
            self.parents.clear()
        self.last = position
        local = [s for s in draft["section_path"] if s.strip()]
        links = []
        # The local record lists all the headings on the page. Never drop any of them.
        if local:
            key = number(local[0])
            if key:
                for i in range(1, len(key)):
                    src = self.parents.get(key[:i])
                    if not src:
                        continue
                    if src["heading"] not in local:
                        links.append(src)
        content = plain(draft["content_md"]).casefold()
        for heading in local:
            key = number(heading)
            if not key:
                if plain(heading).casefold() in {
                    "references",
                    "bibliography",
                    "literatur",
                    "appendix",
                    "index",
                }:
                    self.parents.clear()
                continue
            self.parents = {
                k: v for k, v in self.parents.items() if len(k) < len(key) and k == key[: len(k)]
            }
            # Never propagate a heading found only in metadata or a generated context.
            if plain(heading).casefold() in content:
                self.parents[key] = {"heading": heading, "page_id": page["page_id"]}
        return [s["heading"] for s in links] + local, links


def overlap(a, b):
    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda c: (c[2] - c[0]) * (c[3] - c[1])
    return dx * dy / min(area(a), area(b))


def placement(fig, blocks):
    x, y, r, b = fig["box"]
    # Prefer the OCR drawing in the submitted reading order rather than global y-order.
    matches = [
        (i, u)
        for i, u in enumerate(blocks)
        if u["type"] in FIGURE and overlap(fig["box"], u["box"]) >= 0.45
    ]
    if matches:
        return matches[0][0], "graphic"
    # Prose sometimes shares a region with a drawing. Keep both.
    for i, u in enumerate(blocks):
        if overlap(fig["box"], u["box"]) >= 0.50:
            return i, "shared"
    label = _LABEL.match(plain(fig["caption"]))
    if label:
        for i, u in enumerate(blocks):
            if "caption" in u["type"] and plain(u["text"]).startswith(label.group(1)):
                return i, "caption"
    for i, u in enumerate(blocks):
        l, t, e, _ = u["box"]
        if t >= y and min(r, e) > max(l, x):
            return i, "geometry"
    return len(blocks), "end"


def export_page(page, data, sections):
    """Emit one searchable record per placement, including the location of every figure."""
    path, inherited = sections.path(page, data)
    blocks = data["layout_json"]
    slots = defaultdict(list)
    mappings = []
    for i, fig in enumerate(data["figures"]):
        slot, method = placement(fig, blocks)
        slots[slot].append((i, fig))
        mappings.append(dict(index=i, slot=slot, method=method))
    layout, paragraphs = [], []
    for slot in range(len(blocks) + 1):
        for i, fig in sorted(
            slots.get(slot, ()), key=lambda pair: (pair[1]["box"][1], pair[1]["box"][0], pair[0])
        ):
            found = _LABEL.match(plain(fig["caption"]))
            label = found.group(1) if found else "Illustration"
            ref = f"![{label}]({fig['file']})"
            layout.append(
                dict(
                    id=f"F{i + 1}",
                    type="figure",
                    box=fig["box"],
                    file=fig["file"],
                    text=ref,
                    figure_index=i,
                )
            )
            paragraphs.append(ref)
        if slot == len(blocks):
            break
        block = blocks[slot]
        if block["type"] in FIGURE:
            # Raw image blocks can contain model-generated descriptions. Retain their
            # coordinates for diagnostics, without injecting them into the transcript.
            if not any(overlap(block["box"], f["box"]) >= 0.45 for f in data["figures"]):
                layout.append(dict(id=block["id"], type="unlinked_graphic", box=block["box"], text=""))
            continue
        layout.append(block)
        if block["text"]:
            paragraphs.append(block["text"])
    md = "\n\n".join(paragraphs).strip()
    if any(md.count("](" + f["file"] + ")") != 1 for f in data["figures"]):
        raise ValueError("publication figure reference mismatch")
    result = dict(
        page_id=page["page_id"],
        section_path=path,
        content_md=md,
        layout_json=layout,
        figures=data["figures"],
    )
    return result, dict(
        page_id=page["page_id"],
        source_image=page["image_sha256"],
        inherited=inherited,
        placements=mappings,
        export_sha256=digest(result),
    )
