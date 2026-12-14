"""Build a private, offline booklet from a finished spot review and its recorded rehearsal.

Run with python -m corpus.pipeline.sample_report runs/<spot-review>. No inference or image review.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote, unquote

import pymupdf as pdf
from bs4 import BeautifulSoup
from PIL import Image

from infra.record import ROOT, run, sha, write
from infra.vision import digest

GROUP = {"table": "Tables", "figure": "Figures", "de": "German text", "columns": "Dense columns"}
BASE = {"C": "Chandra", "M": "MinerU", "P": "Paddle"}
ACTION = {"keep": "Kept", "replace": "Revised"}
EXACT, EQUIV = "exact", "equivalent formatting"
NAME = "Terra OCR pilot"
REPORT = "Terra-OCR-pilot.pdf"
FONT = Path("/usr/share/fonts/truetype/liberation")
FONTS = [FONT / f"LiberationSans-{weight}.ttf" for weight in ("Regular", "Bold")]


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def keyed(rows, key):
    result = {row[key]: row for row in rows}
    require(len(rows) == len(result), f"Duplicate {key}")
    return result


def page_number(page_id):
    return int(page_id.split("_p")[1])


@dataclass
class Entry:
    record: dict
    page: dict
    placement: dict
    trace: dict
    label: dict
    paths: dict

    @property
    def title(self):
        if not self.record:
            return "Slide 6"
        return f"{self.record['index']:02}   {GROUP[self.record['stratum']]}"

    @property
    def identity(self):
        pid = self.page["page_id"]
        parts = [f"Document  {pid[:10]}…", f"PDF page  {page_number(pid)}"]
        catalog, editor = self.label["catalog"], self.label["editor"]
        parts.append(f"OCR print label  {editor or 'unrecorded'}")
        if catalog and catalog != editor:
            parts.append(f"Catalog  {catalog}  (unresolved)")
        return "     /     ".join(parts)


def collect(review):
    """Bind the page IDs, image hashes, saved decisions, and preregistered checks."""
    review = review.resolve()
    require(review.parent == ROOT / "runs", "Expected a private review run")
    meta = read(review / "manifest.json")
    export = ROOT / meta["parameters"]["join"]
    manifest = export / "manifest.json"
    recorded = read(manifest)
    prior = meta["inputs_sha256"]
    require(sha(manifest) == prior[str(manifest.relative_to(ROOT))], "Unexpected rehearsal")
    require(meta["abort"] is None and recorded["abort"] is None, "Aborted input run")
    source = review / "review.json"
    require(sha(source) == meta["outputs_sha256"][source.name], "Review hash mismatch")
    (anchors,) = [ROOT / f for f in prior if f.endswith("/anchors.json")]
    require(sha(anchors) == prior[str(anchors.relative_to(ROOT))], "Checkpoint hash mismatch")
    original = keyed(read(anchors), "image_sha256")
    slide = ROOT / "build/docs/slide-6.txt"
    inputs = [
        Path(__file__),
        ROOT / "infra/vision.py",
        ROOT / "uv.lock",
        *FONTS,
        review / "manifest.json",
        source,
        manifest,
        anchors,
        slide,
    ]

    def rows(name, key="page_id"):
        path = export / (name + ".jsonl")
        require(sha(path) == recorded["outputs_sha256"][path.name], f"Modified {name}")
        inputs.append(path)
        return keyed([json.loads(line) for line in path.read_text().splitlines()], key)

    pages, placements, labels = rows("page_ocr"), rows("placements"), rows("labels")
    lineage = rows("lineage", "image_sha256")
    prefix, suffix = re.search(r"\b([a-f0-9]{8,})…(_p\d+)\b", slide.read_text()).groups()
    (example,) = [pid for pid in pages if pid.startswith(prefix) and pid.endswith(suffix)]
    sample = read(source)
    require([r["index"] for r in sample] == list(range(1, len(sample) + 1)), "Review order")
    require(len({r["doc_id"] for r in sample}) == len(sample) == len(original), "Distinct documents")
    require({r["image_sha256"] for r in sample} == set(original), "Different sample")
    entries = []
    for record in [{}, *sample]:
        pid = record.get("page_id", example)
        page, placement = pages[pid], placements[pid]
        key = placement["source_image"]
        trace = lineage[key]
        require(digest(page) == placement["export_sha256"], "Export hash mismatch")
        draft = ROOT / "runs" / trace["draft_run"] / key
        proof = ROOT / "runs" / trace["editor_run"] / key / "proof.json"
        image = ROOT / record.get("file", f"data/images/{pid}.webp")
        require(sha(image) == key, "Page image hash mismatch")
        paths = {
            "Source": image,
            "First request": draft / "turn-0-request.json",
            "First response": draft / "turn-0-response.json",
            "Raw decision": draft / "decision.json",
            "Proof pilot": proof,
        }
        request, response = read(paths["First request"]), read(paths["First response"])
        decision, pilot = read(paths["Raw decision"]), read(proof)
        require(
            request["images"][0] == key and request["model"] == trace["draft_editor"], "Request identity"
        )
        require(sha256(request["prompt"].encode()).hexdigest() == request["prompt_sha256"], "Prompt hash")
        require(json.loads(response["text"]) == decision, "Different raw decision")
        require(read(draft / "derived.json")["sha256"] == trace["draft_sha256"], "Draft hash")
        require(
            digest(pilot) == trace["review_sha256"] and pilot["action"] == trace["inspection"], "Proof hash"
        )
        if record:
            require(record["image_sha256"] == key and pid.startswith(record["doc_id"] + "_p"), "Placement")
            require(
                record["digest"] == trace["draft_sha256"]
                and ROOT / record["draft_record"] == draft / "derived.json",
                "Sample draft",
            )
            require(
                ROOT / record["proof_record"] == proof and sha(proof) == prior[record["proof_record"]],
                "Sample proof",
            )
            require(
                record["findings"] == pilot["findings"] and record["action"] == pilot["action"],
                "Proof result",
            )
            checks = record["anchors"]
            require(
                len(checks) == 2 and original[key]["anchors"] == [a["check"] for a in checks], "Check text"
            )
            require(all(a["verdict"] in (EXACT, EQUIV) for a in checks), "Unhandled verdict")
        else:
            require(key not in original and labels[pid]["editor"] in slide.read_text(), "Example scope")
        for i, figure in enumerate(page["figures"], 1):
            crop = ROOT / figure["file"]
            require(sha(crop) == figure["sha256"] and figure["file"] in page["content_md"], "Crop identity")
            paths[f"Crop {i}"] = crop
        inputs.extend([draft / "derived.json", *paths.values()])
        entries.append(Entry(record, page, placement, trace, labels[pid], paths))
    refs = {
        "Review": source,
        "Original checkpoints": anchors,
        "Slide 6": slide,
        **{name: export / f"{name}.jsonl" for name in ("page_ocr", "placements", "lineage", "labels")},
    }
    return entries, inputs, refs, meta


W, H, M = 960, 760, 46
R = W - M
INK, MUTED, BLUE, LINE = (0.09, 0.12, 0.16), (0.31, 0.36, 0.43), (0.02, 0.31, 0.63), (0.83, 0.86, 0.89)


class Book:
    def __init__(self, total):
        self.doc = pdf.open()
        self.total = total
        self.toc, self.links = [], []
        self.fonts = [pdf.Font(fontfile=str(p)) for p in FONTS]

    def text(self, x, y, text, size=15, color=INK, bold=False, right=False):
        font = self.fonts[bold]
        width = font.text_length(text, fontsize=size)
        x -= width if right else 0
        require(x >= M - 1 and x + width <= R + 1 and y < H - 12, f"Text overflow at {x} / {y}")
        require(all(font.has_glyph(ord(c)) for c in text), "Missing glyph")
        self.p.insert_text((x, y), text, color=color, fontsize=size, fontname=f"F{int(bold)}")
        return x + width

    def para(self, x, y, width, text, size=15, color=INK, bold=False):
        line = ""
        for word in text.split():
            longer = f"{line} {word}".strip()
            if self.fonts[bold].text_length(longer, fontsize=size) > width:
                require(line, "Unbreakable text")
                self.text(x, y, line, size, color, bold)
                line = ""
                y += size * 1.31
            line = f"{line} {word}".strip()
        self.line_end = self.text(x, y, line, size, color, bold)
        return y

    def rule(self, y, x=M, right=R):
        self.p.draw_line((x, y), (right, y), color=LINE, width=0.7)

    def start(self, title, section):
        self.p = self.doc.new_page(width=W, height=H)
        for i, path in enumerate(FONTS):
            self.p.insert_font(fontname=f"F{i}", fontfile=str(path))
        num = len(self.doc)
        self.toc.append([1, title, num])
        self.text(M, 37, "CardioCite", 14, INK, True)
        self.text(M + 89, 37, section, 13, MUTED)
        self.text(R, 37, "Private    /    Development sample", 12.5, MUTED, right=True)
        self.rule(51)
        self.rule(710)
        self.text(M, 735, "Research only    /    No clinical use", 12, MUTED)
        if num > 1:
            self.text(R - 96, 735, "Contents", 12.5, BLUE, True, True)
            self.links.append((num - 1, (R - 169, 715, R - 86, 749), 0))
        self.text(R, 735, f"{num:02}   /   {self.total:02}", 12.5, MUTED, True, True)

    def picture(self, path, frame):
        """Preserve native dimensions and aspect ratio. Embed existing PNG crops as supplied."""
        with Image.open(path) as im:
            scale = min(frame.width / im.width, frame.height / im.height)
            box = pdf.Rect(0, 0, im.width * scale, im.height * scale)
            delta = (frame.tl + frame.br - box.br) / 2
            box += (delta.x, delta.y, delta.x, delta.y)
            if path.suffix == ".webp":
                data = io.BytesIO()
                im.convert("RGB").save(data, format="JPEG", quality=94, subsampling=0)
                self.p.insert_image(box, stream=data.getvalue())
            else:
                self.p.insert_image(box, filename=str(path))
        self.p.draw_rect(box, color=LINE, width=0.7)
        return box

    def finish(self):
        require(len(self.doc) == self.total, "Page count")
        for page, rect, target in self.links:
            self.doc[page].insert_link(dict(kind=pdf.LINK_GOTO, page=target, **{"from": pdf.Rect(rect)}))
        self.doc.set_toc(self.toc)
        self.doc.set_metadata({"title": NAME, "subject": "Private development sample"})
        self.doc.subset_fonts()
        return self.doc.tobytes(garbage=4, deflate=True, no_new_id=True)


def overview(b, sample, meta):
    b.start("Contents", "OCR     /     Contents")
    counts = Counter(a["verdict"] for e in sample for a in e.record["anchors"])
    revised = sum(e.record["action"] == "replace" for e in sample)
    b.text(M, 111, NAME, 43, bold=True)
    b.text(M, 148, f"{len(sample)} pages from {len(sample)} documents", 19, MUTED)
    for x, label, value in [
        (M, "Exact", counts[EXACT]),
        (M + 115, "Equivalent", counts[EQUIV]),
        (M + 250, "Drafts revised", revised),
    ]:
        b.text(x, 217, str(value), 35, BLUE, True)
        b.text(x, 239, label, 14, MUTED)
    items = [
        (
            "How the checks worked",
            (
                f"The reviewer recorded two checkpoints on each original page before seeing the output. "
                f"The {counts.total()} verdicts concern those details alone. Equivalent means that the "
                "meaning survived a change in formatting. Literal searches can still fail."
            ),
        ),
        (
            "What Terra did",
            (
                "Terra combined three OCR readings into a draft. In a separate proofreading pilot, Terra "
                f"revised {revised} drafts and kept {len(sample) - revised}. A revision could concern text "
                "outside the two checkpoints."
            ),
        ),
        (
            "Limits",
            (
                "These selected pages cannot establish an overall error rate or clinical safety. "
                "This booklet reproduces the completed pilot. It adds no new image assessments."
            ),
        ),
    ]
    y = 287
    for heading, body in items:
        b.text(M, y, heading, 18, bold=True)
        y = b.para(M, y + 25, 370, body, 15, MUTED) + 37
    require(y <= 716, "Overview overflow")
    b.text(
        M,
        688,
        f"Reviewer    {meta['models']['inspector']}     /     Editor    {meta['models']['proof']}",
        12,
        MUTED,
    )

    x = 472
    b.text(x, 106, "Contents", 23, bold=True)
    for number, name in [(2, "Slide 6    /    Page and figure"), (3, "Slide 6    /    Exported table")]:
        y = 146 + (number - 2) * 29
        b.text(x, y, name, 15.5, BLUE, True)
        b.text(R, y, f"{number:02}", 15, BLUE, True, True)
        b.links.append((0, (x, y - 18, R, y + 6), number - 1))
    b.text(x, 212, "SAMPLE", 11.5, MUTED, True)
    b.text(x + 166, 212, "CHECKPOINTS", 11.5, MUTED, True)
    b.text(x + 307, 212, "DRAFT", 11.5, MUTED, True)
    b.text(R, 212, "PAGE", 11.5, MUTED, True, True)
    for i, e in enumerate(sample):
        y = 242 + i * 34
        b.rule(y - 22, x)
        b.text(x, y, e.title, 15, BLUE, True)
        exact = sum(a["verdict"] == EXACT for a in e.record["anchors"])
        result = ("2 equivalent", "1 of each", "2 exact")[exact]
        b.text(x + 166, y, result, 14, MUTED)
        b.text(x + 307, y, ACTION[e.record["action"]], 14, MUTED)
        b.text(R, y, f"{i + 4:02}", 15, BLUE, True, True)
        b.links.append((0, (x, y - 20, R, y + 7), i + 3))
    b.para(
        x,
        666,
        R - x,
        "Open Index.md beside this PDF for the original requests, responses, decisions and complete page records.",
        14,
        MUTED,
    )


def source_panel(b, e):
    with Image.open(e.paths["Source"]) as im:
        dims = f"{im.width} × {im.height} px"
        edge = 587 if im.width > im.height else 467
    box = b.picture(e.paths["Source"], pdf.Rect(M, 125, edge, 664))
    b.text(box.x0, 689, f"Source image    {e.trace['image_sha256'][:12]}…     /     {dims}", 12.5, MUTED)
    return edge + 35


def example_figure(b, e):
    (figure,) = e.page["figures"]
    name = re.search(r"!\[(.*?)\]\(", e.page["content_md"])[1]
    b.start(f"Slide 6  /  {name}", "Slide 6     /     Separate example")
    b.text(M, 90, f"From page to {name}", 28, bold=True)
    b.text(M, 111, e.identity, 13.5, MUTED)
    source_panel(b, e)
    x = 502
    b.text(x, 145, "Exported crop", 17, bold=True)
    b.text(R, 145, f"Pixel box    {figure['box']}", 12.5, MUTED, right=True)
    b.picture(e.paths["Crop 1"], pdf.Rect(x, 158, R, 448))
    y = b.para(x, 472, R - x, figure["caption"], 13, MUTED)
    b.rule(y + 17, x)
    (slot,) = e.placement["placements"]
    y = b.para(
        x,
        y + 41,
        R - x,
        f"The figure occupies block {slot['slot'] + 1} in reading order. "
        "Its caption stays in the text. The next page shows the table from the same export.",
        14.5,
    )
    require(y < 695, "Figure notes overflow")


def example_table(b, e):
    blocks = e.page["layout_json"]
    (i,) = [i for i, block in enumerate(blocks) if block["type"] == "table"]
    table = BeautifulSoup(blocks[i]["text"], "html.parser")
    rows = table.select("tbody tr")
    headings = [cell.get_text() for cell in table.select("thead th")]
    title = blocks[i - 1]["text"].strip("*")
    require(len(rows) == 5 and len(headings) == 3, "Unexpected example table")
    (parent,) = e.placement["inherited"]
    chapter, section = e.page["section_path"]
    require(parent["heading"] == chapter and blocks[i]["text"] in e.page["content_md"], "Table source")
    headers = [item["text"] for item in blocks if item["type"] == "page_header"]
    b.start("Slide 6  /  Exported table", "Slide 6     /     Separate example")
    b.text(M, 90, "The five exported rows", 28, bold=True)
    b.text(M, 114, f"{headers[1]}     /     {headers[-1]}     /     {e.identity}", 13.5, MUTED)
    b.text(M, 151, chapter, 15, BLUE, True)
    b.text(R, 151, f"Inherited from PDF page {page_number(parent['page_id'])}", 13.5, MUTED, right=True)
    b.text(M, 174, section, 16, bold=True)
    b.rule(193)
    b.para(M, 218, R - M, title, 15.5, bold=True)
    cx = (R - 143, R - 49)

    def cell(center, y, value, bold=False):
        width = b.fonts[bold].text_length(value, fontsize=15)
        b.text(center - width / 2, y, value, 15, INK, bold)

    y = 273
    b.text(M, y, headings[0], 15, bold=True)
    for center, value, mark in zip(cx, headings[1:], "ᵃᵇ", strict=True):
        cell(center, y, value[:-1] + mark, True)
    for row in rows:
        rec, grade, level = row.select("td")
        ref = rec.sup.extract().get_text()
        b.rule(y + 11)
        y += 33
        cell(cx[0], y + 9, grade.get_text(), True)
        cell(cx[1], y + 9, level.get_text(), True)
        y = b.para(M, y, 622, rec.get_text(), 15)
        end = b.line_end
        require(end + 42 < cx[0] - 25, "Reference overflow")
        b.text(end + 2, y - 5, ref, 10.5, BLUE)
    b.rule(y + 14)
    notes = []
    for mark, block in zip("ᵃᵇ", blocks[i + 2 : i + 4], strict=True):
        foot = BeautifulSoup(block["text"], "html.parser")
        foot.sup.extract()
        notes.append(f"{mark} {foot.get_text()}")
    b.text(M, y + 39, "       ".join(notes), 14, bold=True)
    y = b.para(M, y + 62, R - M, blocks[i + 1]["text"], 13, MUTED)
    require(y < 638, "Table overflow")
    b.text(
        M,
        661,
        f"Source    {e.page['page_id'][:10]}…_p{page_number(e.page['page_id']):04}"
        f"     /     {blocks[i]['id']}     /     Pixel box    {blocks[i]['box']}",
        13,
        MUTED,
    )
    b.text(
        M,
        686,
        "This transcription is a separate format example. It contributes no checkpoints to the sample.",
        14,
        MUTED,
    )


def sample_page(b, e):
    review = e.record
    b.start(e.title, "OCR     /     Development sample")
    b.text(M, 90, e.title, 28, bold=True)
    b.text(M, 111, e.identity, 13.5, MUTED)
    trace = e.trace
    b.text(
        R,
        88,
        f"Base    {BASE[trace['base']]}     /     {len(e.page['layout_json'])} layout blocks"
        f"     /     Flags    {trace['flags']}",
        13,
        MUTED,
        right=True,
    )
    x = source_panel(b, e)
    width = R - x
    crop = bool(e.page["figures"])
    if crop:
        (figure,) = e.page["figures"]
        b.text(x, 142, "Exported crop", 15, bold=True)
        b.text(R, 142, f"Pixel box    {figure['box']}", 12.5, MUTED, right=True)
        b.picture(e.paths["Crop 1"], pdf.Rect(x, 154, R, 377))
    y, gap, size = (403, 28, 14.5) if crop else (161, 41, 16.5)
    for letter, anchor in zip("AB", review["anchors"], strict=True):
        b.text(x, y, f"Checkpoint {letter}", size, INK, True)
        b.text(R, y, anchor["verdict"].capitalize(), size - 1, BLUE, True, True)
        y = b.para(x, y + size + 7, width, anchor["check"], size) + gap
    b.rule(y - gap / 2, x)
    y += 6
    b.text(x, y, "Review notes", size, bold=True)
    y = b.para(x, y + size + 7, width, review["notes"], size) + gap
    b.text(x, y, "Proofreading pilot", size, bold=True)
    b.text(R, y, ACTION[review["action"]] + " draft", size - 1, BLUE, True, True)
    if review["findings"]:
        y = b.para(x, y + size + 7, width, " ".join(review["findings"]), size, MUTED)
    require(y <= 693, f"{e.title} notes overflow at {y}")


def render(entries, meta):
    example, *sample = entries
    b = Book(len(sample) + 3)
    overview(b, sample, meta)
    example_figure(b, example)
    example_table(b, example)
    for e in sample:
        sample_page(b, e)
    return b.finish()


def index(folder, entries, refs):
    def link(label, path):
        target = quote(os.path.relpath(path, folder), safe="/-._")
        return f"[{label}]({target})"

    lines = [
        f"# {NAME} · Private index",
        "",
        link("Open the booklet", folder / REPORT),
        "",
        "Keep this folder private and in its original location. Links point to the existing local files.",
        (
            "The first request contains the prompt and image hashes. The first response contains Terra’s raw "
            "output. The decision is its parsed edit program. The proof file comes from the earlier pilot. "
            "Each page_ocr file contains the complete object from the recorded rehearsal."
        ),
        "",
        (
            "PDF previews retain the source dimensions and use JPEG compression. Source links open the "
            "original WebP files. Crop links open the original exported PNGs."
        ),
        "",
        " · ".join(link(label, path) for label, path in refs.items()),
        "",
    ]
    (folder / "page_ocr").mkdir(mode=0o700)
    for i, e in enumerate(entries):
        pid = e.page["page_id"]
        obj = folder / "page_ocr" / (pid + ".json")
        write(obj, e.page)
        require(digest(read(obj)) == e.placement["export_sha256"], "Saved page mismatch")
        section = f"{e.title} · PDF page {i + 3}" if i else "Slide 6 · PDF pages 2–3 · Outside the sample"
        lines.extend(
            [
                f"## {section}",
                "",
                e.identity,
                "",
                f"Page ID    {pid}",
                "",
                f"Image SHA-256    {e.trace['image_sha256']}",
                "",
            ]
        )
        if pid != e.paths["Source"].stem:
            lines.extend(
                ["The source filename and page ID differ. The image hash matches the placement.", ""]
            )
        paths = {**e.paths, "page_ocr": obj}
        lines.extend([" · ".join(link(label, path) for label, path in paths.items()), ""])
    path = folder / "Index.md"
    with path.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines))
    links = re.findall(r"\]\(([^)]+)\)", path.read_text())
    require(len(links) == 1 + len(refs) + sum(len(e.paths) + 1 for e in entries), "Link count")
    for href in links:
        relative = Path(unquote(href))
        require(not relative.is_absolute() and (folder / relative).is_file(), "Broken relative link")
    return len(links)


def verify(data, entries):
    """Check PDF navigation, preserved review notes, image counts and the rendered page boundaries."""

    def clean(text):
        return " ".join(text.split())

    with pdf.open(stream=data, filetype="pdf") as doc:
        count = len(entries) + 2
        require(len(doc) == len(doc.get_toc()) == count, "PDF outline")
        links = 0
        for i, p in enumerate(doc):
            actual = p.get_links()
            targets = list(range(1, count)) if i == 0 else [0]
            require([l["page"] for l in actual if l["kind"] == pdf.LINK_GOTO] == targets, "PDF navigation")
            links += len(actual)
            image_count = 0
            text = clean(p.get_text())
            if i == 1 or i >= 3:
                e = entries[0 if i == 1 else i - 2]
                image_count = 1 + len(e.page["figures"])
                if e.record:
                    for part in [
                        e.record["notes"],
                        *e.record["findings"],
                        *(a["check"] for a in e.record["anchors"]),
                    ]:
                        require(clean(part) in text, f"Missing note on page {i + 1}")
            require(len(p.get_images()) == image_count, "Missing source or crop")
            require(all(pdf.Rect(block[:4]) in p.rect for block in p.get_text("blocks")), "Clipped text")
            pix = p.get_pixmap()
            require(pix.width == W and pix.height == H and not pix.is_unicolor, "Render failure")
        return {"rendered_pages": count, "internal_links": links, "bookmarks": len(doc.get_toc())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    entries, inputs, refs, meta = collect(args.review)
    params = {
        "review": meta["run_id"],
        "export": meta["parameters"]["join"],
        "page_size": [W, H],
        "hardware": platform.machine(),
        "pymupdf": pdf.VersionBind,
        "pillow": Image.__version__,
        "model_calls": 0,
        "cost_usd": 0,
        "prior_models": meta["models"],
    }
    with run("sample-report", inputs, params, seed=meta["seed"]) as folder:
        with (folder / REPORT).open("xb") as f:
            f.write(render(entries, meta))
        stats = verify((folder / REPORT).read_bytes(), entries)
        stats["relative_links"] = index(folder, entries, refs)
        sample = entries[1:]
        stats["checkpoints"] = Counter(a["verdict"] for e in sample for a in e.record["anchors"])
        stats["drafts"] = Counter(e.record["action"] for e in sample)
        stats["documents"] = len({e.record["doc_id"] for e in sample})
        stats["bytes"] = (folder / REPORT).stat().st_size
        write(folder / "verification.json", stats)
        print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    main()
