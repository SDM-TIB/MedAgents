"""Cross-check every displayed cell directly against the question records."""

import csv
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from evaluate import METHODS

source, output = map(Path, sys.argv[1:])
with source.open() as f:
    rows = list(csv.DictReader(f))

# The SVG uses method order, with the two Recall@10 cells before the MRR pair.
expected = []
for method in METHODS:
    for metric in ("recall_10", "mrr"):
        for label, count in (("Hard", 65), ("Not hard", 27)):
            values = [
                float(row[metric])
                for row in rows
                if row["method"] == method
                and row["label"] == label
                and row["answerable"] == "True"
            ]
            assert len(values) == count, (method, label, len(values))
            expected.append(f"{statistics.mean(values):.3f}")

chart = ET.parse(output / "difficulty.svg")
cells = [
    node.text
    for node in chart.iter("{http://www.w3.org/2000/svg}text")
    if re.fullmatch(r"\d\.\d{3}", node.text or "")
]
assert cells == expected, "Heatmap values or order differ from the input records"
print(f"{len(cells)} heatmap cells verified")
