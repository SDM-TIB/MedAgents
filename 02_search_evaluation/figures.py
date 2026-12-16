"""Generate two independent, print-ready heatmaps and a responsive comparison."""

import csv
import sys
from html import escape
from pathlib import Path

import cairosvg

from difficulty import build, buttons
from evaluate import METHODS

OUT = Path(sys.argv[1])
scores = {
    (r["view"], r["method"], r["label"]): r
    for r in csv.DictReader((OUT / "scores.csv").open())
}
LABELS = ["Hard", "Not hard", "All"]
metrics = {"mrr": "MRR", "recall_10": "Recall@10"}


def color(v):
    stops = [
        (244, 248, 252),
        (197, 223, 246),
        (110, 178, 229),
        (38, 112, 185),
        (12, 48, 108),
    ]
    k = min(3, int(v * 4))
    return "#" + "".join(
        f"{round(a + (b - a) * (v * 4 - k)):02x}"
        for a, b in zip(stops[k], stops[k + 1])
    )


def ink(v):
    return "#ffffff" if v >= 0.68 else "#09203b"


main = build(OUT)
(OUT / "inline.html").write_text(
    '<!doctype html><meta charset="utf-8"><!--figure-->' + main + "<!--figure-->"
)
(OUT / "index.html").write_text(
    """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CardioCite · Test retrieval</title><style>"""
    + """
body{margin:0 auto;padding:4vw 3vw;max-width:1180px;color:#152743;font:15px/1.5 -apple-system,BlinkMacSystemFont,Arial,sans-serif}
h1{font-size:clamp(23px,4vw,36px);letter-spacing:-.04em;margin:4px 0 12px}
header{font-weight:650;color:#275f99;font-size:12px;letter-spacing:.08em}
p,details{color:#516780;font-size:14px}summary{cursor:pointer}select{font:inherit;border:1px solid #d5dfeb;border-radius:8px;padding:7px;color:inherit;background:white}
nav{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:12px;font-size:13px}
b{display:inline-block;width:90px;height:9px;border-radius:4px;background:linear-gradient(90deg,#f4f8fc,#c5dff6,#6eb2e5,#2670b9,#0c306c)}
</style><header>CARDIOCITE &nbsp; / &nbsp; 2C &nbsp; · &nbsp; TEST SET</header><h1>Search performance by difficulty</h1>
<nav><select aria-label="Subset" onchange="full.hidden=this.selectedIndex===1;direct.hidden=!full.hidden"><option>65 Hard · 27 Not hard</option><option>45 Hard · 16 Not hard (direct only)</option></select></nav>
<section id="full"><div style="overflow:auto"><div style="min-width:860px">"""
    + main
    + "</div></div>"
    + buttons(OUT)
    + """</section><section id="direct" hidden>"""
    + '<div style="overflow:auto"><div style="min-width:860px">'
    + build(OUT, "direct_only")
    + "</div></div>"
    + """</section>
<p>Hover over a row or tap it to see the scores.</p>
<details><summary>How to read the results</summary><p>MRR measures how early the first relevant page appears. Recall@10 measures the fraction of relevant pages in the first ten. Both average over questions. Darker cells indicate higher values. The dot identifies the higher score within a pair. It does not indicate statistical significance. The 20 evidence gaps have no relevant page and are excluded.</p>
<p>Difficulty approximates review selection. The primary view copies 31 BRINK expert labels to their paired patient wordings. The remaining answerable questions use three-judge majority votes. The two groups differ in topic and question type. Comparisons are descriptive.</p>
<p>Late uses a vector per token or image patch. Dense uses one vector per unit. Combined methods use reciprocal rank fusion with k = 60. Crop means figure crop. Editor text and lettering are separate BM25 channels.</p></details></html>"""
)

for metric, title in metrics.items():
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="780" viewBox="0 0 1000 780"><rect width="100%" height="100%" fill="white"/>'
    ]

    def text(x, y, s, size=18, weight=400, fill="#112944", anchor="start"):
        elements.append(
            f'<text font-family="DejaVu Sans" x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{fill}">{escape(s)}</text>'
        )

    text(
        32, 38, "CARDIOCITE    /    EXPERIMENT 2C    ·    TEST SET", 14, 700, "#225f9a"
    )
    text(32, 84, title + " by difficulty", 34, 700)
    text(32, 135, "Search method", 17, 700)
    for j, l in enumerate(LABELS):
        text(
            594 + j * 148,
            134,
            l + "  ·  " + scores["all_wordings", "late_image", l]["n"],
            16,
            700,
            anchor="middle",
        )
    for i, (m, name) in enumerate(METHODS.items()):
        y = 154 + 45 * i
        text(32, y + 26, name, 17)
        for j, l in enumerate(LABELS):
            v = float(scores["all_wordings", m, l][metric])
            elements.append(
                f'<rect x="{523 + j * 148}" y="{y}" width="142" height="41" rx="5" fill="{color(v)}"/>'
            )
            text(594 + j * 148, y + 27, f"{v:.3f}", 18, 700, ink(v), "middle")
    text(32, 724, "92 answerable questions · 46 pairs · 7 guideline families", 16, 700)
    text(
        32,
        753,
        "Difficulty is a selection proxy. BRINK patient wordings inherit the expert label.",
        15,
        400,
        "#516780",
    )
    for j in range(100):
        elements.append(
            f'<rect x="{758 + 1.6 * j}" y="716" width="2" height="10" fill="{color(j / 99)}"/>'
        )
    text(736, 728, "0", 15)
    text(930, 728, "1", 15)
    svg = "".join(elements) + "</svg>"
    (OUT / (metric + ".svg")).write_text(svg)
    cairosvg.svg2png(
        bytestring=svg.encode(), write_to=str(OUT / (metric + ".png")), scale=2
    )
