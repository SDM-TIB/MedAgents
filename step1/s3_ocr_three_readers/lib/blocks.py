"""Loss-aware conversion of independent OCR layouts to a page-editing representation."""

from __future__ import annotations

import re
from step1.s3_ocr_three_readers.lib.otsl_tables import decode
from bs4 import BeautifulSoup
from markdownify import markdownify
from PIL import Image

CHANNELS = {"C": "chandra", "M": "miner", "P": "paddle"}
FIGURE = {"image", "figure", "diagram", "chart", "figure_image", "illustration", "graph"}
KINDS = FIGURE | {
    "caption",
    "text",
    "title",
    "section_header",
    "table",
    "math",
    "footnote",
    "list",
    "header",
    "footer",
}


def pixels(box, size):
    if (
        not isinstance(box, list)
        or len(box) != 4
        or not all(type(v) in (int, float) and 0 <= v <= 1000 for v in box)
    ):
        raise ValueError("box must have four coordinates in 0..1000")
    x, y, r, b = [round(v * k / 1000) for v, k in zip(box, size * 2, strict=True)]
    if not (x < r and y < b):
        raise ValueError("empty box")
    return [x, y, r, b]


def normalize(box, size):
    vals = [min(1000, max(0, round(float(z) * 1000 / u))) for z, u in zip(box, size * 2, strict=True)]
    if len(vals) != 4 or vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError("empty box")
    return vals


def region(page, box, scale=2, longest=1740):
    crop = page.crop(pixels(box, page.size))
    ratio = min(scale, longest / max(crop.size))
    return crop.resize(tuple(max(1, round(n * ratio)) for n in crop.size), Image.Resampling.LANCZOS)


def clean_html(content):
    """Preserve mathematical signs, super/subscripts and table topology without active markup."""
    tree = BeautifulSoup(content, "html.parser")
    for tag in tree.find_all(["script", "style", "iframe", "embed", "svg"]):
        tag.decompose()
    for tag in tree.find_all(True):
        if tag.name not in {
            "table",
            "thead",
            "tbody",
            "tfoot",
            "th",
            "tr",
            "td",
            "sup",
            "sub",
            "br",
            "caption",
            "i",
            "b",
            "u",
            "strong",
            "em",
            "math",
            "li",
            "ol",
            "ul",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "p",
            "pre",
            "code",
            "div",
        }:
            tag.unwrap()
            continue
        tag.attrs = {
            k: v
            for k, v in tag.attrs.items()
            if k in {"rowspan", "colspan"} and re.fullmatch(r"[1-9]\d{0,2}", str(v))
        }
    if tree.find("table"):
        return str(tree).strip()
    if tree.find(["sup", "sub", "math"]):
        return str(tree).strip()
    return markdownify(
        str(tree), heading_style="ATX", escape_asterisks=False, escape_underscores=False, escape_misc=False
    ).strip()


def chandra_html(source):
    tree = BeautifulSoup(source, "html.parser")
    divs = [d for d in tree.select("div[data-bbox]") if not d.find_parent("div", attrs={"data-bbox": True})]
    for div in divs:
        vals = re.findall(r"-?\d+(?:\.\d+)?", div["data-bbox"])
        yield div.get("data-label", "text"), vals, div.decode_contents()
    if not divs and source.strip():
        yield "unparsed", [0, 0, 1000, 1000], source


def blocks(rows, size):
    out = {}
    issues = []
    for head, name in CHANNELS.items():
        data = rows[name]["result"]
        if head == "C":
            if data["finish"] != "stop":
                issues.append("C: " + str(data["finish"]))
            records = chandra_html(data["text"])
            units = (1000, 1000)
        elif head == "M":
            records = ((d["type"], d["bbox"], d.get("content")) for d in data)
            units = (1, 1)
        else:
            records = ((d["type"], d["box"], d.get("text")) for d in data)
            units = size
            if any(d.get("finish", "stop") != "stop" for d in data):
                issues.append("P: truncation")
        for i, (tag, box, content) in enumerate(records, 1):
            ident = f"{head}{i}"
            kind = str(tag).lower().replace("-", "_").replace(" ", "_")
            try:
                box = normalize(box, units)
            except (TypeError, ValueError):
                box = [0, 0, 1000, 1000]
                issues.append(ident + ": invalid original coordinates")
            if kind == "unparsed":
                issues.append("C: missing layout")
            value = str(content or "").strip()
            if head == "P" and kind == "table" and "<fcel>" in value:
                try:
                    value = decode(value)
                except ValueError:
                    issues.append(ident + ": irregular OTSL")
            if head == "C" or re.search(r"<(?:script|table|svg|iframe|img|a|div|p)\b", value, re.I):
                value = clean_html(value)
            out[ident] = {"type": kind, "box": box, "text": value}
        if not any(k.startswith(head) for k in out):
            issues.append(head + ": empty")
    return out, issues


def compact(data):
    return [[ident, b["type"], b["box"], b["text"]] for ident, b in data.items()]


def reconcile(decision, source, size):
    base = decision.get("base")
    if base not in CHANNELS:
        raise ValueError("invalid base")
    layout = dict(source)
    if not isinstance(decision.get("changes"), list):
        raise ValueError("missing changes list")
    changed = set()
    for item in decision["changes"]:
        ident = item["id"]
        if ident in changed:
            raise ValueError("duplicate change id")
        changed.add(ident)
        if ident not in layout and not re.fullmatch(r"N[1-9]\d*", ident):
            raise ValueError("invalid edit target")
        block = dict(layout.get(ident, {}))
        for key in ["text", "type", "box"]:
            if key in item and item[key] is not None:
                block[key] = item[key]
        if (
            "type" not in block
            or not isinstance(block.get("text"), str)
            or not isinstance(block.get("type"), str)
        ):
            raise ValueError("missing edit text or type")
        if (
            "type" in item
            and block["type"] not in KINDS
            and block["type"] != source.get(ident, {}).get("type")
        ):
            raise ValueError("unrecognized new type")
        if re.search(r"<(?:script|iframe|embed|img|svg|table|a|div|p)\b", block["text"], re.I):
            block["text"] = clean_html(block["text"])
        pixels(block["box"], size)
        layout[ident] = block
    order = decision["order"] or [k for k in source if k[0] == base]
    if not isinstance(order, list) or len(set(order)) != len(order) or any(k not in layout for k in order):
        raise ValueError("order must list unique existing block ids")
    if changed - set(order):
        raise ValueError("edits outside final order")
    if not isinstance(decision.get("section_path"), list) or not all(
        isinstance(s, str) for s in decision["section_path"]
    ):
        raise ValueError("invalid headings")
    if not isinstance(decision.get("uncertainties"), list) or not all(
        isinstance(s, str) for s in decision["uncertainties"]
    ):
        raise ValueError("invalid uncertainties")
    if not isinstance(decision.get("figures"), list):
        raise ValueError("missing figures list")
    flags = list(decision["uncertainties"])
    figures = []
    for figure in decision["figures"]:
        bbox = pixels(figure["box"], size)
        cap = figure["caption"]
        if not isinstance(cap, str):
            raise ValueError("invalid caption")
        if any(f["box"] == bbox for f in figures):
            raise ValueError("duplicate figure box")
        figures.append(dict(box=bbox, caption=cap.strip()))
    result = []
    paras = []
    for i in order:
        block = layout[i]
        bbox = pixels(block["box"], size)
        value = block["text"]
        if "<fcel>" in value:
            raise ValueError("use a complete HTML table instead of broken OTSL")
        result.append(dict(id=i, type=block["type"], box=bbox, edited=i in changed, text=value))
        # Never conflate an OCR engine's generated image description with printed words.
        if block["type"] in FIGURE:
            if not figures:
                flags.append("unlinked illustration " + i)
        elif value:
            paras.append(value)
    content = "\n\n".join(paras)
    if not content and not figures and not decision.get("blank"):
        raise ValueError("empty page without blank decision")
    if decision.get("blank") and (content or figures):
        raise ValueError("nonempty blank page")
    baseline = [
        sum(len(x["text"]) for k, x in source.items() if k[0] == c and x["type"] not in FIGURE)
        for c in CHANNELS
    ]
    if len(content) < 0.60 * sorted(baseline)[1]:
        flags.append("short vs median transcription")
    if len(content) > max(800, 1.8 * sorted(baseline)[1]):
        flags.append("long vs median transcription")
    printed = decision.get("printed_page")
    if printed is not None and (not isinstance(printed, (int, str)) or len(str(printed)) > 32):
        raise ValueError("invalid print label")
    return dict(
        content_md=content,
        section_path=decision["section_path"],
        printed_page=str(printed) if printed is not None else None,
        figures=figures,
        layout_json=result,
        base=base,
        changes=len(changed),
        flags=flags,
    )
