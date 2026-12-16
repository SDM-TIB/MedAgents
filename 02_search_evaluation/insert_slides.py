"""Insert the test table and two heatmaps after the unchanged 2C development table."""

import csv
import re
import sys
from pathlib import Path

from difficulty import slide
from evaluate import METHODS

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
heat = slide(Path("outputs"))
out = deck.replace(dev, dev + "\n      " + test + "\n      " + heat, 1)
updated = re.findall(r"<section .*?</section>", out, re.S)
assert updated[:28] + updated[30:] == slides
with target.open("x") as f:
    f.write(out)
