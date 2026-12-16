"""Descriptive between-group differences with shared family bootstrap draws."""

import csv

import numpy as np

from evaluate import METHODS

METRICS = ("recall_10", "mrr")
LABELS = ("Hard", "Not hard", "All")
NAMES = [
    "Page image · late",
    "Page text · late",
    "BM25 context + late text",
    "BM25 context + dense crop + late text",
    "Page image · dense",
    "Page text · dense",
    "BM25 · contextual chunks",
    "Late image + UMLS",
    "Late image + BM25 editor text",
    "Late image + BM25 lettering",
    "Dense crop + late text",
    "Figure crop · dense",
]


def differences(out):
    with (out / "per_question.csv").open() as f:
        data = [r for r in csv.DictReader(f) if r["answerable"] == "True"]
    families = sorted({r["family_id"] for r in data})
    assert len(families) == 7
    # Resample whole families once per draw, keeping every wording and method.
    draws = np.random.default_rng(20261213).multinomial(7, [1 / 7] * 7, 10000)
    records = []
    for method in METHODS:
        for metric in METRICS:
            means = []
            samples = []
            for label in LABELS[:2]:
                groups = [
                    [
                        float(r[metric])
                        for r in data
                        if r["method"] == method
                        and r["label"] == label
                        and r["family_id"] == fam
                    ]
                    for fam in families
                ]
                counts = np.array(list(map(len, groups)))
                sums = np.array(list(map(sum, groups)))
                means.append(sums.sum() / counts.sum())
                denom = draws @ counts
                samples.append(
                    np.divide(
                        draws @ sums,
                        denom,
                        where=denom > 0,
                        out=np.full(len(draws), np.nan),
                    )
                )
            d = samples[1] - samples[0]
            lo, hi = np.nanquantile(d, [0.025, 0.975])
            records.append(
                dict(
                    method=method,
                    metric=metric,
                    not_hard_minus_hard=means[1] - means[0],
                    low=lo,
                    high=hi,
                    valid_draws=int(np.isfinite(d).sum()),
                )
            )
    with (out / "difficulty.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return {(r["method"], r["metric"]): r for r in records}


# One geometry for slide, raster export and editable vector typesetting.
import base64
from html import escape

import cairosvg

NAVY = "#122844"
MUTED = "#526782"
WHITE = "#FFFFFF"


def palette(v, j):
    stops = [
        ["F1F6FF", "CADFFB", "8CBEF8", "326ECD", "0C3176"],
        ["F0F9F6", "BCEADE", "68C9B6", "008476", "004641"],
    ][j]
    i = min(3, int(v * 4))
    a, b = [bytes.fromhex(x) for x in stops[i : i + 2]]
    return "#" + "".join(
        f"{round(x + (y - x) * (v * 4 - i)):02X}" for x, y in zip(a, b)
    )


class Canvas:
    def __init__(self, h):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 {h}" role="img" aria-label="Recall at ten and MRR by difficulty" style="display:block;width:100%;height:auto"><rect width="1440" height="{h}" fill="white"/>'
        ]
        self.tex = [
            r"""% Compile with pdflatex. The tikzpicture can also be used inside a figure.
\documentclass[border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet,tikz}
\ifdefined\pdfmapfile
  \pdfmapline{=phvb8r NimbusSanL-Bold "TeXBase1Encoding ReEncodeFont" <8r.enc <uhvb8a.pfb}
  \pdfmapline{=phvr8r NimbusSanL-Regu "TeXBase1Encoding ReEncodeFont" <8r.enc <uhvr8a.pfb}
\fi
\begin{document}
\begin{tikzpicture}[x=.5pt,y=-.5pt,inner sep=0pt,outer sep=0pt]
"""
        ]
        self.colors = set()

    def col(self, c):
        if c not in self.colors:
            self.tex.append(r"\definecolor{c" + c[1:] + "}{HTML}{" + c[1:] + "}")
            self.colors.add(c)
        return "c" + c[1:]

    def rect(self, x, y, w, h, c, r=0):
        self.svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>'
        )
        self.tex.append(
            r"\fill["
            + self.col(c)
            + f",rounded corners={r / 2}pt] ({x},{y}) rectangle ({x + w},{y + h});"
        )

    def dot(self, x, y, r, c):
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
        self.tex.append(r"\fill[" + self.col(c) + f"] ({x},{y}) circle ({r / 2}pt);")

    def text(self, x, y, s, size=20, c=NAVY, bold=False, align="middle"):
        self.svg.append(
            f'<text x="{x}" y="{y + size * 0.34}" fill="{c}" text-anchor="{align}" font-size="{size}" font-weight="{700 if bold else 400}" font-family="Liberation Sans, Arial, sans-serif">{escape(s)}</text>'
        )
        anchor = {"middle": "center", "start": "west", "end": "east"}[align]
        val = (
            s.replace("%", r"\%")
            .replace("·", r"$\cdot$")
            .replace("Δ", r"$\Delta$")
            .replace("−", r"$-$")
            .replace("–", "--")
        )
        font = (
            r"\fontfamily{phv}\fontsize{"
            + str(size / 2)
            + "}{"
            + str(size / 2 + 1)
            + "}"
            + (r"\bfseries" if bold else "")
            + r"\selectfont "
        )
        self.tex.append(
            r"\node[anchor="
            + anchor
            + ",text="
            + self.col(c)
            + f"] at ({x},{y}) "
            + "{"
            + font
            + val
            + "};"
        )

    def finish(self):
        return (
            "".join(self.svg) + "</svg>",
            "\n".join(self.tex)
            + r"""
\end{tikzpicture}
\end{document}
""",
        )


def draw(scores, full=False):
    """Keep the live figure quiet. Display one method's four scores on demand."""
    a = Canvas(742 if full else 594)
    y = 87 if full else 0
    if full:
        a.text(
            18, 30, "Search performance by question difficulty", 34, NAVY, True, "start"
        )
        a.text(
            18,
            66,
            "Experiment 2C   /   Test set   ·   92 answerable questions   ·   7 guideline families",
            20,
            MUTED,
            False,
            "start",
        )
    else:
        a.svg.append("""<style>
        .cc2crow .cc2cvalue,.cc2crow .cc2cbg{opacity:0}
        .cc2crow{cursor:pointer;outline:none}
        .cc2crow:is(:hover,:focus) .cc2cvalue,.cc2crow:is(:hover,:focus) .cc2cbg{opacity:1}
        .cc2crow:is(:hover,:focus) .cc2cmark{opacity:0}
        </style>""")
    a.text(18, y + 61, "Search method", 23, MUTED, True, "start")
    panels = [(503, "Recall@10", "#154EAA"), (996, "MRR", "#006760")]
    for j, (x, title, accent) in enumerate(panels):
        a.text(x + 211, y + 20, title, 30, accent, True)
        for k, label in enumerate(["Hard", "Not hard"]):
            a.text(x + 105 + k * 213, y + 62, label, 23, NAVY, True)
        a.text(x, y + 567, "0", 18, MUTED, False, "start")
        for step in range(100):
            a.rect(x + 28 + step * 3.66, y + 561, 5, 12, palette(step / 99, j))
        a.text(x + 422, y + 567, "1", 18, MUTED, False, "end")
    for i, (m, name) in enumerate(zip(METHODS, NAMES, strict=True)):
        cy = y + 102 + 38 * i
        if not full:
            a.svg.append(
                f'<g class="cc2crow" tabindex="0" role="group" aria-label="{escape(name)}" onclick="this.focus()"><rect class="cc2cbg" x="6" y="{cy - 18}" width="478" height="36" rx="5" fill="#EFF4FA"/><rect x="0" y="{cy - 19}" width="1430" height="38" fill="transparent"/>'
            )
        a.text(18, cy, name, 23, NAVY, False, "start")
        if i < 11:
            a.rect(18, cy + 18.5, 454, 1, "#E6EBF0")
        for j, (x, _, _) in enumerate(panels):
            values = [float(scores[m, l][METRICS[j]]) for l in LABELS[:2]]
            for k, v in enumerate(values):
                cx = x + 105 + k * 213
                a.rect(cx - 104.5, cy - 17.5, 209, 35, palette(v, j), 3)
                ink = WHITE if v >= 0.65 else NAVY
                if v > values[1 - k]:
                    a.svg.append('<g class="cc2cmark">')
                    a.dot(cx, cy, 5.4, ink)
                    a.svg.append("</g>")
                if not full:
                    a.svg.append('<g class="cc2cvalue">')
                    a.text(cx, cy, f"{v:.3f}", 22, ink, True)
                    a.svg.append("</g>")
                else:
                    a.tex.append(f"% {name} | {panels[j][1]} | {LABELS[k]} = {v:.6f}")
        if not full:
            a.svg.append("</g>")
    a.dot(25, y + 567, 5.4, NAVY)
    a.text(44, y + 567, "Higher score in each pair", 21, MUTED, False, "start")
    if full:
        a.text(
            18,
            707,
            "65 Hard and 27 Not hard questions. The 31 BRINK patient wordings inherit their expert labels.",
            20,
            MUTED,
            False,
            "start",
        )
    return a.finish()


def buttons(out):
    links = []
    for ext, title in [("tex", "LaTeX"), ("png", "PNG")]:
        data = base64.b64encode((out / ("difficulty." + ext)).read_bytes()).decode()
        mime = "image/png" if ext == "png" else "application/x-tex"
        links.append(
            f'<a href="data:{mime};base64,{data}" download="CardioCite-2C.{ext}" aria-label="Download {title}" style="display:inline-flex;align-items:center;gap:.45em;padding:.43em .95em;border:1px solid #c8d6e5;background:#f6f9fd;color:#17467b;border-radius:2em;text-decoration:none;font-weight:600;line-height:1"><svg viewBox="0 0 20 20" width="1.1em" height="1.1em" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M10 2v10m-4-4 4 4 4-4M3 13v4h14v-4"/></svg>{title}</a>'
        )
    return (
        '<span style="display:inline-flex;gap:.55em;align-items:center">'
        + "".join(links)
        + "</span>"
    )


def build(out, view="all_wordings"):
    scores = {
        (r["method"], r["label"]): r
        for r in csv.DictReader((out / "scores.csv").open())
        if r["view"] == view
    }
    if view != "all_wordings":
        return draw(scores)[0]
    differences(out)
    svg, tex = draw(scores, True)
    svg = svg.replace(
        'style="display:block;width:100%;height:auto"', 'width="1440" height="742"'
    )
    (out / "difficulty.svg").write_text(svg)
    (out / "difficulty.tex").write_text(tex)
    cairosvg.svg2png(
        bytestring=svg.encode(),
        write_to=str(out / "difficulty.png"),
        output_width=4320,
        output_height=2226,
    )
    return draw(scores)[0]


def slide(out):
    chart = (out / "inline.html").read_text().split("<!--figure-->")[1]
    return (
        """<section class="slide corpus" data-step="2" id="heat-2c" style="padding:4.65% 4.1% 1.4%;background:white">
<div class="slide-head" style="margin-bottom:1.04cqi"><div class="kicker">Experiment 2C · Combined search · Test set</div><h2>Retrieval by question difficulty</h2></div>"""
        + chart
        + """<div style="display:flex;align-items:center;justify-content:space-between;font-size:1.18cqi;color:#536782;line-height:1.3;margin-top:.25cqi"><span>Hard · 65 questions &nbsp;&nbsp;&nbsp; Not hard · 27 questions</span>"""
        + buttons(out)
        + "</div></section>"
    )
