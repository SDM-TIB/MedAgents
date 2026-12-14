"""Audit figure text coverage without opening questions, ranking files or answer data.

The overlap rule measures page structure. The word intersections are descriptive
probes of added lexical coverage, never reference transcriptions or accuracy.
"""

import html
import itertools
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

from corpus.pipeline.figure_ocr import search_string
from corpus.pipeline.materialize import encoded, load, manifest, provenance, require, run_path
from infra.record import ROOT, run, sha, write

BASE = ROOT / "build"
CAPTION = (BASE / "caption-edition/initial").resolve()
PREP = (BASE / "astra-native-v1/sources").resolve()
PAGE = (BASE / "astra-native-v1/publication").resolve()
INDEX = (BASE / "figure-ocr-v1/edition").resolve()
POLICY = ROOT / "protocols/figure-ocr.sha256"
BLOCKS = {"figure", "image", "diagram", "chart", "graph", "figure_image", "illustration"}
REMOVED = frozenset(
    [
        "mermaid",
        "graph",
        "flowchart",
        "subgraph",
        "classdef",
        "end",
        "style",
        "class",
        "fill",
        "stroke",
        "figure",
        "image",
        "diagram",
        "graphical",
        "illustration",
        "chart",
        "continued",
        "width",
        "height",
        "px",
        "color",
        "title",
        "default",
        "direction",
        "click",
    ]
)


def words(s):
    """Match the initial corpus-only diagnostic, including its markup exclusions."""
    s = re.sub(r"!\[[^]]*\]\([^)]*\)", " ", s)
    s = html.unescape(re.sub(r"</?[a-zA-Z][^>]*>", " ", s))
    s = unicodedata.normalize("NFKC", s).casefold()
    return set(re.findall(r"[^\W\d_]{3,}", s)) - REMOVED


def overlap(a, b):
    """Return the share of the text block inside the crop. This is directional."""
    x, y, r, t = a
    l, u, w, h = b
    inside = max(0, min(r, w) - max(x, l)) * max(0, min(t, h) - max(y, u))
    return inside / max(1, (r - x) * (t - y))


def product(folder, name):
    info = manifest(folder)
    require(not info["abort"], "aborted source")
    return provenance(folder, info, name)


def rows(folder, name):
    with product(folder, name).open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def initial(image, folder):
    # Use the exact alternatives presented to the editor. Later normalization
    # might merge blocks and change which words meet the overlap threshold.
    raw = load(product(folder, image + "/turn-0-request.json"))["prompt"]
    data = raw.rsplit(
        "\nOCR alternatives (complete original records also available in the tool workspace):\n", 1
    )
    require(len(data) == 2, "OCR alternatives")
    readings = json.JSONDecoder().raw_decode(data[1])[0]
    native = load(product(PREP, "packets/" + image + "/words.json"))
    return readings, native


def probe(page, figure, reading, text, alternatives, native):
    box = figure["box"]
    w, h = reading["page_size_px"]

    def pixels(coords):
        return [v * scale / 1000 for v, scale in zip(coords[:4], [w, h, w, h], strict=True)]

    def inside(token):
        a, b, c, d = pixels(token)
        return box[0] <= (a + c) / 2 <= box[2] and box[1] <= (b + d) / 2 <= box[3]

    editor = [
        r for r in page["layout_json"] if r["type"] == "figure_text" and overlap(r["box"], box) >= 0.8
    ]
    channels = [
        set().union(
            *(
                words(t[3])
                for t in alternatives
                if t[0][0] == channel and t[1] in BLOCKS and overlap(pixels(t[2]), box) >= 0.8
            )
        )
        for channel in "CMP"
    ]
    # Count distinct words per crop. Two matching OCR readers may share an
    # error, so the narrower comparison also requires a spatial PDF text hit.
    common = set().union(*(a & b for a, b in itertools.combinations(channels, 2)))
    pdf = set().union(*(words(tok[4]) for tok in native if inside(tok)))
    # A hit already available to a page or caption search is not additional.
    # This lexical diagnostic does not assess reading order or arrow direction.
    baseline = words(page["content_md"]) | words(figure["caption"])
    two = common - baseline
    both = two & pdf
    new = words(text) - baseline
    return {
        "kind": figure["kind"],
        "editor_block": bool(editor),
        "editor_blocks": [b["id"] for b in editor],
        "reading": reading["status"],
        "searchable": bool(text),
        "new_words": len(new),
        "two_ocr": len(two),
        "two_ocr_recovered": len(two & new),
        "pdf_two_ocr": len(both),
        "pdf_two_ocr_recovered": len(both & new),
    }


def summarize(items):
    return dict(
        total=len(items),
        editor=sum(r["editor_block"] for r in items),
        searchable=sum(r["searchable"] for r in items),
        status=dict(Counter(r["reading"] for r in items)),
        **{
            name: {
                "crops_with_five": sum(r[name] >= 5 for r in items),
                "crops_with_five_recovered": sum(r[name + "_recovered"] >= 5 for r in items),
                "crops_with_any_recovered_among_five": sum(
                    r[name] >= 5 and r[name + "_recovered"] > 0 for r in items
                ),
                "distinct_terms_per_crop_summed": sum(r[name] for r in items),
                "recovered_terms_per_crop_summed": sum(r[name + "_recovered"] for r in items),
            }
            for name in ("two_ocr", "pdf_two_ocr")
        },
    )


def audit():
    sources = {x["image_sha256"]: run_path(x["editor_run"]) for x in rows(PAGE, "lineage.jsonl")}
    labels = {x["crop_sha256"]: x for x in rows(INDEX, "readings.jsonl")}
    links = {x["id"]: x for x in rows(INDEX, "placements.jsonl")}
    query_text = {x["id"]: x["text"] for x in rows(INDEX, "search.jsonl")}
    require(set(query_text) <= set(labels), "unknown search entry")
    inputs = [f / "manifest.json" for f in sorted(set(sources.values()) | {PAGE, PREP, INDEX, CAPTION})]
    with run(
        "figure-coverage",
        [*inputs, POLICY, Path(__file__)],
        {"overlap": 0.8, "word_threshold": 5, "descriptive_only": True, "ranking_inputs": []},
    ) as folder:
        all_rows = {}
        unique = {}
        for page in rows(CAPTION, "page_ocr.jsonl"):
            if not page["figures"]:
                continue
            image = links[page["page_id"] + "_f001"]["image_sha256"]
            alternatives, native = initial(image, sources[image])
            for i, figure in enumerate(page["figures"], 1):
                key = figure["sha256"]
                ref = f"{page['page_id']}_f{i:03d}"
                loc = links[ref]
                reading = labels[key]
                text = query_text.get(key, "")
                require(
                    ref not in all_rows
                    and reading["retrieval_only"]
                    and loc["crop_sha256"] == key
                    and reading["image_sha256"] == loc["image_sha256"] == image
                    and reading["box_px"] == loc["box_px"] == figure["box"],
                    "placement changed",
                )
                require(
                    text == search_string({k: reading[k] for k in ("status", "regions")}),
                    "unsafe search text",
                )
                found = probe(page, figure, reading, text, alternatives, native)
                all_rows[ref] = {**loc, **found}
                # Preserve every location above, but count a repeated crop once.
                # Page text can differ, so name the representative rule below.
                unique[key] = all_rows[ref]
        require(set(all_rows) == set(links) and set(unique) == set(labels), "incomplete coverage")
        with (folder / "strata.jsonl").open("x", encoding="utf-8") as f:
            for ref in sorted(all_rows):
                print(encoded(all_rows[ref]), file=f)
        plots = [r for r in unique.values() if r["kind"] in {"chart", "diagram"}]
        report = {
            "placements": summarize(list(all_rows.values())),
            "crops": summarize(list(unique.values())),
            "diagrams_charts": summarize(plots),
            "strata_sha256": sha(folder / "strata.jsonl"),
            "unique_rule": "one per crop, last placement in page export order for lexical counts",
        }
        write(folder / "summary.json", report)
        print(report["diagrams_charts"])
        print(report["strata_sha256"])


if __name__ == "__main__":
    os.umask(0o077)
    audit()
