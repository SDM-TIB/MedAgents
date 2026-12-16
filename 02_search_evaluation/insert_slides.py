"""Insert the test table and two heatmaps after the unchanged 2C development table."""

import sys, re, csv
from pathlib import Path
from evaluate import METHODS
from html import escape

source, target = map(Path, sys.argv[1:])
deck = source.read_text()
slides = re.findall(r"<section .*?</section>", deck, re.S)
dev = slides[27]
assert (
    "Does combining methods beat" in dev
    and "Dev set: 82" in dev
    and 'id="test-2c"' not in deck
)
scores = {
    (r["method"], r["label"]): r
    for r in csv.DictReader(Path("outputs/scores.csv").open())
    if r["view"] == "all_wordings"
}
rows = re.findall(r'<tr[^>]*><td class="e-m">.*?</tr>', dev)
assert len(rows) == len(METHODS)
test = dev.replace("<section ", '<section id="test-2c" ', 1).replace(
    "Combined search · results", "Combined search · test set"
)
test = test.replace(
    "Dev set: 82 answerable questions, 8 guideline families · mean over questions · the highlighted row is frozen as the search of step 3",
    "Test set · 92 answerable questions · 7 guideline families · mean over questions · highlighted method selected on the dev set for Step 3",
)
for row, m in zip(rows, METHODS, strict=True):
    a, b, c, d = [
        float(scores[m, "All"][k]) for k in ("recall_1", "recall_3", "recall_10", "mrr")
    ]
    new = (
        row.split('<td class="num">')[0]
        + f'<td class="num">{a:.2f}</td><td class="num">{b:.2f}</td><td class="num r10"><span class="res-bar"><i style="width:{c * 100:.1f}%"></i></span><b>{c:.2f}</b></td><td class="num">{d:.2f}</td></tr>'
    )
    test = test.replace(row, new)
assert "Dev set: 82" not in test
heat = """<section class="slide corpus" data-step="2" id="heat-2c">
<div class="slide-head"><div class="kicker">Experiment 2C · Combined search · test set</div>
<h2>How does search performance vary by difficulty?</h2></div>
<table style="width:100%;border-spacing:.26cqi .19cqi;table-layout:fixed;font-size:1.22cqi;line-height:1.25;color:#1d1d1f;font-variant-numeric:tabular-nums">
<colgroup><col style="width:45%"><col span="3"><col style="width:1.2%"><col span="3"></colgroup>
<thead><tr style="font-size:1.54cqi"><th></th><th colspan="3">Recall@10</th><th></th><th colspan="3">MRR</th></tr>
<tr style="font-size:1.08cqi;color:#54545b"><th style="text-align:left">Search method</th>"""
labels = ["Hard", "Not hard", "All"]
headers = "".join(
    f'<th>{l}<br><span style="font-weight:400">n = {scores["late_image", l]["n"]}</span></th>'
    for l in labels
)
heat += headers + "<th></th>" + headers + "</tr></thead><tbody>"
for m, name in METHODS.items():
    heat += f'<tr><td style="font-weight:500;white-space:nowrap">{escape(name)}</td>'
    for metric in ("recall_10", "mrr"):
        if metric == "mrr":
            heat += "<td></td>"
        for label in labels:
            v = float(scores[m, label][metric])
            # Inline RGB works in the live deck, standalone copy and PDF print.
            stops = [
                (244, 248, 252),
                (197, 223, 246),
                (110, 178, 229),
                (38, 112, 185),
                (12, 48, 108),
            ]
            k = min(3, int(v * 4))
            color = "#" + "".join(
                f"{round(a + (b - a) * (v * 4 - k)):02x}"
                for a, b in zip(stops[k], stops[k + 1])
            )
            ink = "white" if v >= 0.68 else "#09203b"
            heat += f'<td style="text-align:center;border-radius:.32cqi;font-weight:600;background:{color};color:{ink};padding:.40cqi 0;print-color-adjust:exact;-webkit-print-color-adjust:exact">{v:.3f}</td>'
    heat += "</tr>"
heat += """</tbody></table>
<div class="slide-note" style="font-size:1.12cqi;margin-top:1.1cqi">92 answerable test questions · darker cells indicate higher scores on a 0–1 scale<br>Difficulty follows review selection or majority vote. BRINK patient questions inherit the label of their expert wording.</div>
</section>"""
out = deck.replace(dev, dev + "\n      " + test + "\n      " + heat, 1)
updated = re.findall(r"<section .*?</section>", out, re.S)
assert updated[:28] + updated[30:] == slides
with target.open("x") as f:
    f.write(out)
