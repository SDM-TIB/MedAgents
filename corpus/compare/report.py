"""Assemble the private P1 comparison from sealed scores, side assignments and review notes.

python -m corpus.compare.report DRAW FIRST RESUME PAIRED VISUAL
All five arguments are paths to existing local run directories.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from urllib.parse import quote, unquote

import pymupdf as pdf
from bs4 import BeautifulSoup
from PIL import Image

from corpus.pipeline import sample_report as style
from corpus.pipeline.sample_report import BLUE, INK, MUTED, Book, M, R, keyed, read, require
from infra.record import ROOT, run, sha, write

ARMS = ("astra", "terra")
GROUPS = {"figure": "Figures", "table": "Tables", "dense": "Dense text", "short": "Short text"}
RESULTS = (*ARMS, "tie", "mixed", "uncertain")
CASES = ("V08", "V12")
REPORT, CSV = "OCR-comparison.pdf", "pairs.csv"
TITLE = "Astra and Terra in page editing"
PROTOCOL = ROOT / "protocols/P1-compare.md"


def rel(path):
    return str(path.relative_to(ROOT))


def check_scores(rows, result, measure):
    subset = [row for row in rows if row["eligible_" + measure]]
    require(
        len(subset) == result["n"] and len({r["family"] for r in subset}) == result["families"], "Coverage"
    )
    for arm in ARMS:
        values = [r[arm][measure] for r in subset]
        require(math.isclose(mean(values), result[arm]), "Score mismatch")
        require(values.count(1.0) == result[arm + "_exact"], "Exact pages")
    require(math.isclose(result["astra"] - result["terra"], result["difference"], abs_tol=1e-12), "Delta")


class Comparison:
    def __init__(self, draw, first, resume, paired, visual):
        runs = [draw, first, resume, paired, visual]
        require(all(p.parent == ROOT / "runs" for p in runs), "Expected private run paths")
        self.paired = paired
        self.refs = {"Protocol": PROTOCOL}
        self.inputs = [Path(__file__), Path(style.__file__), *style.FONTS, ROOT / "uv.lock", PROTOCOL]
        meta = {}
        for folder in runs:
            manifest = folder / "manifest.json"
            meta[folder] = read(manifest)
            require(meta[folder]["run_id"] == folder.name and meta[folder]["abort"] is None, "Run status")
            self.inputs.append(manifest)
        self.runs = runs
        for parent, path in [
            (draw, PROTOCOL),
            (visual, PROTOCOL),
            (visual, paired / "manifest.json"),
            *((paired, p / "manifest.json") for p in (draw, first, resume)),
        ]:
            require(meta[parent]["inputs_sha256"][rel(path)] == sha(path), "Manifest provenance")

        def output(folder, name, link=None):
            path = folder / name
            require(sha(path) == meta[folder]["outputs_sha256"][name], "File changed " + name)
            self.inputs.append(path)
            if link:
                self.refs[link] = path
            return path

        self.stats = read(output(paired, "stats.json", "Summary statistics"))
        self.rows = read(output(paired, "pairs.json", "Paired measurements"))
        self.sample = keyed(read(output(draw, "sample.json", "Draw")), "image_sha256")
        self.mapping = read(output(paired, "mapping.json", "Side key"))
        self.verdicts = read(output(visual, "verdicts.json", "Recorded judgments"))
        self.models = meta[paired]["models"]
        self.resamples = meta[paired]["parameters"]["resamples"]
        self.seed = meta[paired]["seed"]
        self.inspector = meta[visual]["models"]["inspection"]
        self.n = len(self.rows)
        self.docs = len({r["doc_id"] for r in self.sample.values()})
        self.pdfs = len({r["source_sha256"] for r in self.sample.values()})
        self.families = len({r["family"] for r in self.rows})
        self.by_image = keyed(self.rows, "image")
        require(
            self.n == len({r["rendered_sha256"] for r in self.sample.values()}) == 200, "Distinct sample"
        )
        require(self.by_image.keys() == self.sample.keys(), "Different pairs")
        require(meta[visual]["parameters"]["independent_review"] is False, "Review design")

        attempts = []
        for folder, label in [(first, "First pass"), (resume, "Resume")]:
            ledger = output(folder, "outcomes.jsonl", label)
            outcomes = [json.loads(line) for line in ledger.read_text().splitlines()]
            summary = read(output(folder, "summary.json"))
            require(Counter(o["state"] for o in outcomes) == summary["counts"], "Run counts")
            attempts.append(keyed(outcomes, "image_sha256"))
        primary, resumed = attempts
        require(set(primary) == set(self.sample) and len(resumed) == 1, "Attempt coverage")
        (self.retry,) = resumed
        require({k for k in primary if primary[k]["state"] == "transport"} == set(resumed), "Retry scope")
        require(primary[self.retry]["error"] == "CLI time limit", "Unexpected transport failure")
        require(all(r["state"] == "ok" for r in (primary | resumed).values()), "Missing result")
        self.workers = meta[first]["parameters"]["workers"]
        starts = [
            min(r["started"] for r in primary.values() if r["worker"] == i)
            for i in range(1, self.workers + 1)
        ]
        require(
            self.workers == 50 and max(starts) < min(r["finished"] for r in primary.values()), "Concurrency"
        )
        require(
            Counter((r["worker"], r["stratum"]) for r in primary.values())
            == Counter((i, g) for i in range(1, self.workers + 1) for g in GROUPS),
            "Worker allocation",
        )
        self.exports, self.sources = {}, {}
        self.empty = Counter()
        for row in self.rows:
            key = row["image"]
            src = self.sample[key]
            require(
                src["worker"] == primary[key]["worker"]
                and src["stratum"] == row["stratum"]
                and src["page_id"] == row["page_id"],
                "Sample identity",
            )
            require(
                row["eligible_text"] == (row["native"] >= 100)
                and row["eligible_numbers"] == (row["eligible_text"] and row["native_numbers"] >= 5),
                "Eligibility",
            )
            image = ROOT / src["image_relpath"]
            require(sha(image) == key, "Source image identity")
            self.inputs.append(image)
            self.sources[key] = image
            for arm in ARMS:
                file = output(paired, f"exports/{key}-{arm}.json")
                obj = read(file)
                require(obj["page_id"] == row["page_id"], "Export identity")
                self.exports[key, arm] = file
                self.empty[arm] += not obj["content_md"].strip()
        for measure in ("text", "numbers"):
            check_scores(self.rows, self.stats["overall"][measure], measure)
            for s in GROUPS:
                check_scores(
                    [r for r in self.rows if r["stratum"] == s], self.stats["strata"][s][measure], measure
                )
        for field, value in self.stats["changes"].items():
            require(sum(r[field] for r in self.rows) == value, "Change count")
        items = read(output(paired, "blinded/items.json", "Masked sample"))
        require(
            items == [{k: v[k] for k in ("code", "stratum", "same")} for v in self.verdicts], "Review order"
        )
        self.cases, self.counts = {}, Counter()
        for v in self.verdicts:
            code = v["code"]
            side = self.mapping[code]
            key = side["image"]
            masked = output(paired, f"blinded/{code}.json")
            require(meta[visual]["inputs_sha256"][rel(masked)] == sha(masked), "Masked sheet identity")
            row = self.by_image[key]
            require(
                key not in self.cases and row["changed"] != v["same"] and row["stratum"] == v["stratum"],
                "Case mismatch",
            )
            require(read(masked)["image"] == self.sample[key]["image_relpath"], "Masked source")
            result = side.get(v["closer"], v["closer"])
            require(result in RESULTS and {side["left"], side["right"]} == set(ARMS), "Assignment")
            self.cases[key] = dict(v, result=result, sheet=masked)
            if not v["same"]:
                self.counts[result] += 1
        self.controls = [v for v in self.cases.values() if v["same"]]
        require(all(v["result"] == "tie" for v in self.controls), "Control result")
        require(
            all(sum(not v["same"] and v["stratum"] == g for v in self.verdicts) == 6 for g in GROUPS),
            "Visual strata",
        )


def row(b, y, xs, values, heading=False, strong=False, size=15):
    for i, (x, item) in enumerate(zip(xs, values, strict=True)):
        b.text(
            x, y, str(item), 13 if heading else size, MUTED if heading else INK, heading or strong, i > 0
        )


def overview(b, c):
    b.start("Contents and design", "P1     /     Paired OCR pilot")
    b.text(M, 106, TITLE, 37, bold=True)
    b.text(
        M,
        140,
        f"{c.n} paired pages   /   {c.docs} document records   /   {c.pdfs} source PDFs   /   {c.families} families",
        18,
        MUTED,
    )
    text, numbers = [c.stats["overall"][m] for m in ("text", "numbers")]
    for x, val, name in [
        (M, str(c.stats["changes"]["changed"]), "Pages with different exports"),
        (358, f"{text['difference'] * 100:+.3f} pp", "Text F1 difference"),
        (647, f"{numbers['difference'] * 100:+.3f} pp", "Numeric F1 difference"),
    ]:
        b.text(x, 208, val, 33, BLUE, True)
        b.text(x, 232, name, 15, MUTED)
    b.rule(256)
    for x, title, first, second in [
        (
            M,
            "What the editors received",
            "Both workflows used the same page image, automatic crop when available, and Chandra, MinerU and Paddle OCR blocks. Neither editor received native PDF words.",
            "The pilot reused Terra’s first successful medium-effort draft. Astra ran at low effort with added precision instructions and the slide 6 examples. The shared exporter processed each page in isolation.",
        ),
        (
            504,
            "How the pilot ran",
            f"The draw balanced four groups of {c.workers} pages each. All {c.workers} CLI workers ran concurrently. Each had four pages, one per group. Only the single timed-out request ran again.",
            f"Both workflows exported all {c.n} pages. Median response time per page was {c.stats['astra']['median_seconds']:.2f} s for Astra and {c.stats['terra']['median_seconds']:.2f} s for Terra. Different prompts, effort settings and run conditions rule out a controlled speed comparison.",
        ),
    ]:
        b.text(x, 294, title, 20, bold=True)
        end = b.para(x, 323, 407, first, 16)
        end = b.para(x, end + 35, 407, second, 16)
        require(end < 534, "Overview overflow")
    b.text(M, 512, f"Editors    {c.models['astra']}    /    {c.models['terra']}", 14, MUTED)
    b.text(504, 512, "The balanced draw does not reflect the full corpus mix.", 14, MUTED)
    b.rule(542)
    b.text(M, 577, "What the differences mean", 19, bold=True)
    b.para(
        M,
        603,
        R - M,
        "Astra’s mean text score was slightly higher. The numeric interval included zero. Differences are Astra minus Terra in percentage points (pp). These results describe the pilot alone. The newer workflow that supplies native PDF words requires a separate evaluation.",
        15.5,
        MUTED,
    )
    for i, (x, label) in enumerate(
        [
            (M, "02    PDF agreement"),
            (275, "03    Masked review"),
            (510, "04    Row groups"),
            (723, "05    Headers"),
        ]
    ):
        end = b.text(x, 686, label, 15.5, BLUE, True)
        b.links.append((0, (x, 662, end, 696), i + 1))


def scores(b, c):
    b.start("Agreement with the PDF text layer", "P1     /     Paired scores")
    b.text(M, 103, "Agreement with the PDF text layer", 32, bold=True)
    b.para(
        M,
        137,
        R - M,
        "The native PDF text served as a proxy after editing. Text F1 compares normalized counts of words and numbers on pages with at least 100 PDF tokens. Numeric F1 also requires at least five numbers.",
        16,
        MUTED,
    )
    xs = (M, 259, 350, 455, 554, 666, R)
    row(
        b,
        198,
        xs,
        ("Measure", "Coverage", "Families", "Astra", "Terra", "Delta, pp", "95% interval, pp"),
        True,
    )
    y = 198
    for m, label in [("text", "Text"), ("numbers", "Numbers")]:
        for group, desc in [("", label), *GROUPS.items()]:
            value = (c.stats["strata"][group] if group else c.stats["overall"])[m]
            lo, hi = value["interval"]
            n = sum(r["stratum"] == group for r in c.rows) if group else c.n
            if not group:
                b.rule(y + 11)
            y += 31
            row(
                b,
                y,
                xs,
                (
                    ("    " if group else "") + desc,
                    f"{value['n']} / {n}",
                    value["families"],
                    f"{value['astra']:.5f}",
                    f"{value['terra']:.5f}",
                    f"{100 * value['difference']:+.4f}",
                    f"{100 * lo:+.4f}  to  {100 * hi:+.4f}",
                ),
                strong=not group,
            )
    b.rule(y + 13)
    v = c.stats["overall"]["numbers"]
    b.text(M, 555, "Exact numeric matches", 18, bold=True)
    b.para(
        M,
        580,
        R - M,
        f"The full numeric multiset matched the PDF on {v['astra_exact']} of {v['n']} pages for Astra and {v['terra_exact']} for Terra. Both editors had the same numeric F1 on {v['same']} pages. Astra scored higher on {v['astra_higher']} and Terra on {v['terra_higher']}.",
        15.5,
    )
    b.para(
        M,
        642,
        R - M,
        f"Scores are page means. Intervals use {c.resamples:,} paired bootstrap samples of document families (seed {c.seed}). The PDF layer can omit diagrams or misread symbols. Token counts ignore order, inequality signs and the assignment of values to table rows.",
        14.5,
        MUTED,
    )


def visual_review(b, c):
    b.start("Masked technical review", "P1     /     Recorded visual judgments")
    b.text(M, 102, "Where the readings differed", 32, bold=True)
    b.para(
        M,
        136,
        R - M,
        "The reviewer compared six randomly selected changed pages per group with the original images. Left and right assignments were randomized and masked. Astra itself was the reviewer, so this is a technical self-comparison without independent clinical review.",
        16,
        MUTED,
    )
    xs = (M, 245, 368, 465, 557, 646, 737, R)
    row(b, 220, xs, ("Group", "Changed", "Reviewed", "Astra", "Terra", "Tie", "Mixed", "Uncertain"), True)
    for i, (g, label) in enumerate([*GROUPS.items(), ("", "Total")]):
        y = 253 + 31 * i
        if not g:
            b.rule(y - 21)
        subset = [r for r in c.rows if not g or r["stratum"] == g]
        changed = sum(r["changed"] for r in subset)
        counts = Counter(
            v["result"] for v in c.cases.values() if not v["same"] and (not g or v["stratum"] == g)
        )
        row(
            b,
            y,
            xs,
            (label, f"{changed} / {len(subset)}", counts.total(), *(counts[name] for name in RESULTS)),
            strong=not g,
        )
    b.para(
        M,
        410,
        R - M,
        f"The model columns count closer readings at the inspected locations. All {len(c.controls)} additional controls with identical exports were ties. A mixed result means each reading preserved something the other missed.",
        15,
        MUTED,
    )
    b.rule(452)
    b.text(M, 486, "What changed", 18, bold=True)
    b.text(500, 486, "Export checks", 18, bold=True)
    changes = c.stats["changes"]
    for i, (field, label) in enumerate(
        [
            ("boxes", "Block types or boxes"),
            ("text", "Text or markup"),
            ("headings", "Section path"),
            ("figures", "Figure box or caption"),
        ]
    ):
        b.text(M, 522 + i * 28, label, 15)
        b.text(423, 522 + i * 28, str(changes[field + "_changed"]), 15, right=True)
    b.para(
        M,
        640,
        390,
        "Counts overlap. A changed export alone says nothing about which reading is closer.",
        14.5,
        MUTED,
    )
    labels = [sum(r[arm]["label_match"] == 1 for r in c.rows) for arm in ARMS]
    n = sum(r["astra"]["label_match"] is not None for r in c.rows)
    xs = (500, 827, R)
    row(b, 512, xs, ("Measure", "Astra", "Terra"), True)
    for i, (label, values) in enumerate(
        [
            ("Pages with uncertainty flags", [c.stats[a]["flags"] for a in ARMS]),
            ("Pages using tools", [c.stats[a]["tools"] for a in ARMS]),
            (f"Catalog label matches (of {n})", labels),
            ("Figures placed at page end", [c.stats[a]["unplaced"] for a in ARMS]),
            ("Malformed tables flagged", [c.stats[a]["malformed_table"] for a in ARMS]),
            ("Empty exports", [c.empty[a] for a in ARMS]),
        ]
    ):
        row(b, 540 + i * 26, xs, (label, *values))


def groups(table):
    """Expand first-column row spans into destination-to-group pairs."""
    zones, remaining = {}, 0
    for tr in table.select("tr")[1:]:
        cells = tr.find_all("td")
        if len(cells) == 1:
            continue
        if not remaining:
            header = cells.pop(0)
            zone = header.get_text(" ", strip=True).split(":")[0].removesuffix(" Altitude")
            remaining = int(header.get("rowspan", 1))
        destination = cells[0].get_text(" ", strip=True).split(",")[0]
        zones[destination] = zone
        remaining -= 1
    require(not remaining, "Unfinished row span")
    return zones


def example(b, c, code):
    mapping = c.mapping[code]
    key = mapping["image"]
    v = c.cases[key]
    source, pair = c.sample[key], c.by_image[key]
    tables = []
    for arm in ARMS:
        blocks = read(c.exports[key, arm])["layout_json"]
        (table,) = [block for block in blocks if block["type"] == "table"]
        tables.append(BeautifulSoup(table["text"], "html.parser"))
    is_group = code == CASES[0]
    title = (
        "How row spans change group membership" if is_group else "How header cells preserve table structure"
    )
    b.start(title, "P1     /     Example " + code)
    b.text(M, 93, title, 28, bold=True)
    b.text(
        M,
        118,
        f"Source PDF   {source['source_sha256'][:12]}…     /     PDF page   {source['source_page_num']}     /     Image   {key[:12]}…",
        13,
        MUTED,
    )
    b.picture(c.sources[key], pdf.Rect(M, 138, 455, 678))
    x = 488
    b.text(x, 158, "Recorded review", 17.5, bold=True)
    b.text(R, 158, f"{v['result'].title()} closer", 15, BLUE, True, True)
    y = b.para(x, 184, R - x, v["observation"], 15)
    b.text(
        x,
        y + 24,
        f"Left    {mapping['left'].title()}      /      Right    {mapping['right'].title()}",
        13,
        MUTED,
    )
    y += 46
    b.rule(y, x)
    if is_group:
        a, t = map(groups, tables)
        require(list(a) == list(t) and len(a) == 7, "Destination order")
        b.text(x, y + 31, "Groups encoded by the HTML row spans", 17, bold=True)
        xs = (x, 790, R)
        row(b, y + 60, xs, ("Destination", "Astra", "Terra"), True)
        for i, destination in enumerate(a):
            row(
                b,
                y + 87 + i * 26,
                xs,
                (destination, a[destination], t[destination]),
                strong=a[destination] != t[destination],
            )
        b.text(x, y + 272, "Bold rows show different assignments.", 13, MUTED)
    else:
        blocks = [t.select("tr")[:2] for t in tables]

        def labels(tr):
            return [z.get_text(" ", strip=True) for z in tr.select("th,td")]

        require(
            [labels(r) for r in blocks[0]] == [labels(r) for r in blocks[1]], "Different table headings"
        )
        head = blocks[0][0].find_all("td")[-1]
        b.text(x, y + 33, "Column group", 17, bold=True)
        b.text(x, y + 61, head.get_text(strip=True), 16, BLUE, True)
        for i, label in enumerate(labels(blocks[0][1])):
            b.text(x + 18, y + 89 + i * 24, f"{i + 1}     {label}", 15)
        xs = (x, 790, R)
        row(b, y + 180, xs, ("Exported HTML", "Astra", "Terra"), True)
        for i, name in enumerate(("Top level", "Subcolumns")):
            tags = [{cell.name for cell in pair_rows[i].select("td,th")} for pair_rows in blocks]
            require(all(len(s) == 1 for s in tags), "Mixed cells")
            row(b, y + 207 + i * 27, xs, (name, *(f"<{next(iter(s))}>" for s in tags)))
        b.para(
            x,
            y + 266,
            R - x,
            "HTML uses <th> for headers and <td> for data cells. Token counts discard this distinction.",
            14.5,
            MUTED,
        )
    require(y + 287 < 601, "Example overflow")
    b.rule(606, x)
    xs = (x, 790, R)
    row(b, 630, xs, ("Whole-page PDF agreement", "Astra", "Terra"), True)
    for i, (metric, label) in enumerate([("text", "Text F1"), ("numbers", "Numeric F1")]):
        require(pair["eligible_" + metric], "Example eligibility")
        row(b, 655 + i * 25, xs, (label, *(f"{pair[arm][metric]:.5f}" for arm in ARMS)))


def render(c):
    b = Book(5)
    overview(b, c)
    scores(b, c)
    visual_review(b, c)
    for code in CASES:
        example(b, c, code)
    for page, rect, target in b.links:
        b.doc[page].insert_link({"kind": pdf.LINK_GOTO, "page": target, "from": pdf.Rect(rect)})
    b.doc.set_toc(b.toc)
    b.doc.set_metadata({"title": TITLE, "subject": "Private paired OCR pilot"})
    b.doc.subset_fonts()
    return b.doc.tobytes(garbage=4, deflate=True, no_new_id=True)


def details(c, folder):
    def records():
        for i, r in enumerate(c.rows, 1):
            key = r["image"]
            src, v = c.sample[key], c.cases.get(key, {})
            side = c.mapping.get(v.get("code"), {})
            item = {
                "sample_order": i,
                "worker": src["worker"],
                "astra_resumed": key == c.retry,
                "stratum": r["stratum"],
                "family": r["family"],
                "page_id": r["page_id"],
                "document_sha256": src["doc_id"],
                "page_num": src["page_num"],
                "source_pdf_sha256": src["source_sha256"],
                "source_pdf_page": src["source_page_num"],
                "catalog_print_label": src["printed_page"],
                "image_sha256": key,
                "rendered_sha256": src["rendered_sha256"],
                "native_tokens": r["native"],
                "native_numbers": r["native_numbers"],
            }
            for name in ("text", "numbers"):
                eligible = r["eligible_" + name]
                item["eligible_" + name] = eligible
                for arm in ARMS:
                    item[f"{arm}_{name}_f1"] = r[arm][name] if eligible else None
                item[f"{name}_delta_pp"] = (r["astra"][name] - r["terra"][name]) * 100 if eligible else None
            item.update({k: v for k, v in r.items() if k.endswith("changed")})
            for arm in ARMS:
                item.update(
                    {arm + "_" + k: value for k, value in r[arm].items() if k not in ("text", "numbers")}
                )
            item.update(
                visual_code=v.get("code"),
                visual_control=v.get("same"),
                left=side.get("left"),
                right=side.get("right"),
                closer=v.get("closer"),
                result=v.get("result"),
                issue=v.get("issue"),
                observation=v.get("observation"),
            )
            paths = {
                "source": c.sources[key],
                **{a + "_export": c.exports[key, a] for a in ARMS},
                "masked_sheet": v.get("sheet"),
            }
            item.update({k + "_path": os.path.relpath(f, folder) if f else None for k, f in paths.items()})
            yield item

    items = list(records())
    path = folder / CSV
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=items[0].keys())
        writer.writeheader()
        writer.writerows(items)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for actual, expected in zip(reader, items, strict=True):
            require(
                actual == {k: str(v) if v is not None else "" for k, v in expected.items()},
                "CSV round trip",
            )
            for k, v in actual.items():
                if k.endswith("_path") and v:
                    require(not os.path.isabs(v) and (folder / v).is_file(), "CSV link")
        require(reader.line_num == c.n + 1, "CSV physical row count")
    return len(items[0])


def write_index(c, folder):
    def link(label, path):
        return f"[{label}]({quote(os.path.relpath(path, folder))})"

    lines = [
        "# OCR comparison · Private pilot",
        "",
        link("Read the five-page report", folder / REPORT)
        + "   ·   "
        + link("Open the paired CSV", folder / CSV),
        "",
        (
            "Keep this directory private and in place. All links are relative to the report directory. "
            "The PDF uses compressed previews. Open the source links for the original page images."
        ),
        "",
        "## Scope",
        "",
        (
            f"Each of the {c.n} rows pairs {c.models['astra']} with {c.models['terra']}. "
            "Terra contributed a stored first-pass draft. Only Astra received an extended prompt with slide 6 examples. "
            "Neither editor received native PDF words in this pilot. The newer workflow needs its own evaluation. "
            "The balanced strata are deliberately different from a natural corpus sample."
        ),
        "",
        (
            "Astra reviewed randomized left and right readings against the source. These historical technical judgments "
            "are a self-comparison without independent clinical approval. The report adds no fresh image readings."
        ),
        "",
        "## CSV guide",
        "",
        "- The source PDF page, document page, catalog print label and each editor’s printed label are separate fields.",
        (
            "- Text F1 counts normalized word and number tokens. Numeric F1 counts only numbers. "
            "F1 values and differences are blank when the native PDF text layer fails the eligibility thresholds. "
            "F1 ranges from 0 to 1. Deltas are Astra minus Terra in percentage points."
        ),
        (
            "- Change flags compare exported text and markup, section paths, graphic boxes and captions, and block types "
            "and coordinates. Graphic file references were normalized before comparison. Flags may overlap."
        ),
        (
            "- Per editor, flags, tools, auto_crop, heading, repairs and malformed_table are page indicators. "
            "Caption, figures, tables and unplaced are counts. Unplaced figures fell back to the end of the page. "
            "A blank label_match means no catalog label was available."
        ),
        (
            "- Seconds are summed response times on the successful attempt. Only the timed-out page has astra_resumed set. "
            "These durations are descriptive and exclude the interrupted attempt."
        ),
        (
            "- Empty visual fields identify unreviewed pages. The original observation uses masked sides. "
            "The result resolves those sides through the saved key. The three control rows remain separate."
        ),
        "- Path fields resolve from this folder. Source, both exports and any masked sheet are linked below for the visual subset.",
        "",
        "## Recorded evidence",
        "",
        " · ".join(link(label, p) for label, p in c.refs.items()),
        "",
        "## Visual subset",
        "",
        "| Case | Group | Recorded result | Original | Paired records |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, v in c.cases.items():
        name = GROUPS[v["stratum"]] + (" · control" if v["same"] else "")
        result = v["result"].title()
        sides = " · ".join(link(a.title(), c.exports[key, a]) for a in ARMS)
        lines.append(
            f"| {link(v['code'], v['sheet'])} | {name} | {result} | {link('Page', c.sources[key])} | {sides} |"
        )
    lines.extend(["", "## Run manifests", ""])
    for p in c.runs:
        lines.append("- " + link(p.name, p / "manifest.json"))
    path = folder / "Index.md"
    with path.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    links = re.findall(r"\]\(([^)]+)\)", path.read_text())
    require(len(links) == 2 + len(c.refs) + 4 * len(c.cases) + len(c.runs), "Index coverage")
    for href in links:
        path = Path(unquote(href))
        require(not path.is_absolute() and (folder / path).is_file(), "Index link")
    return len(links)


def verify_pdf(data, c):
    with pdf.open(stream=data, filetype="pdf") as doc:
        require(len(doc) == len(doc.get_toc()) == 5, "Outline")
        for i, p in enumerate(doc):
            links = p.get_links()
            require(
                [l["page"] for l in links if l["kind"] == pdf.LINK_GOTO]
                == ([1, 2, 3, 4] if not i else [0]),
                "Navigation",
            )
            require(all(pdf.Rect(block[:4]) in p.rect for block in p.get_text("blocks")), "Clipping")
            require(len(p.get_images()) == int(i >= 3) and not p.get_pixmap().is_unicolor, "Rendered page")
            if i >= 3:
                v = c.cases[c.mapping[CASES[i - 3]]["image"]]
                require(v["observation"] in " ".join(p.get_text().split()), "Missing review")
        for value in c.stats["overall"].values():
            require(all(f"{value[a]:.5f}" in doc[1].get_text() for a in ARMS), "Missing score")
        return {"pdf_pages": len(doc), "internal_links": sum(len(p.get_links()) for p in doc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs=5, type=Path)
    c = Comparison(*(p.resolve() for p in parser.parse_args().folders))
    params = {
        "source_runs": [p.name for p in c.runs],
        "report_only": True,
        "model_calls": 0,
        "cost_usd": 0,
        "hardware": platform.machine(),
        "pymupdf": pdf.VersionBind,
        "pillow": Image.__version__,
        "prior_workflows": c.models,
        "prior_inspector": c.inspector,
        "native_words_in_editing": False,
        "selected_cases": CASES,
        "family_resamples_in_pilot": c.resamples,
    }
    with run("ocr-comparison-report", c.inputs, params, seed=c.seed) as folder:
        with (folder / REPORT).open("xb") as f:
            f.write(render(c))
        checks = verify_pdf((folder / REPORT).read_bytes(), c)
        checks.update(
            csv_rows=c.n,
            csv_columns=details(c, folder),
            index_links=write_index(c, folder),
            paired_exports=len(c.exports),
            changed=c.stats["changes"]["changed"],
            changed_review=c.counts,
            controls=len(c.controls),
            resumed_image=c.retry,
        )
        write(folder / "verification.json", checks)
        print(json.dumps(checks, sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    main()
