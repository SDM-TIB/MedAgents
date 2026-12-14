"""Offline lexical search with an inspectable image of the source text."""

from __future__ import annotations

import argparse
import base64
import json
import sys

from . import DEFAULT_QUERY, ROOT, load, require, search
from .journal import run, write_json


def render(record, image, query, selected):
    data = {
        "record": record,
        "query": query,
        "selected": selected,
        "image": base64.b64encode(image).decode("ascii"),
    }
    safe = (
        json.dumps(data, ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return (ROOT / "demo/view.html").read_text(encoding="utf-8").replace("__OA_PAYLOAD__", safe)


def demonstrate(query, rank):
    record, image = load()
    hits = search(record, query)
    require(rank is None or 1 <= rank <= len(hits), "There is no result at that rank")
    selected = hits[(rank or 1) - 1]["id"] if hits else None
    result = {
        "scope": record["scope"],
        "query": query,
        "results": hits,
        "opened": selected,
        "fixture_id": record["id"],
        "title": record["title"],
        "doi": record["doi"],
        "pdf_sha256": record["pdf_sha256"],
        "clip_pt": record["clip_pt"],
        "printed_page": record["printed_page"],
        "size_px": record["size_px"],
        "pdf_index": record["pdf_index"],
        "section": record["section"],
        "image_sha256": record["image_sha256"],
        "source": record["source"],
        "authors": record["authors"],
        "copyright": record["copyright"],
        "license": record["license_url"],
        "changes": record["changes"],
    }
    with run("search", {"query": query, "rank": rank}) as folder:
        write_json(folder / "results.json", result)
        view = folder / "evidence.html"
        with view.open("x", encoding="utf-8") as f:
            f.write(render(record, image, query, selected))
    return result, view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    parser.add_argument("--open", type=int, metavar="RANK", help="open a one-based hit, default first")
    parser.add_argument("--json", action="store_true", help="print the stable machine-readable result")
    args = parser.parse_args()
    try:
        result, view = demonstrate(args.query, args.open)
    except (OSError, ValueError) as exc:
        print(f"Demo stopped. {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    print("CardioCite   ·   Open excerpt   ·   Outside the benchmark")
    print("Local word search only. No generated answer or clinical guidance.\n")
    print("Search   " + json.dumps(result["query"], ensure_ascii=False))
    for rank, hit in enumerate(result["results"], 1):
        n = len(hit["matched"])
        print(f"{rank}   {hit['id']}   {hit['kind']}   ·   {n} matched {'term' if n == 1 else 'terms'}")
        if hit["id"] == result["opened"]:
            print(f"    “{hit['text']}”")
            print(f"    PDF index {result['pdf_index']}   ·   {result['section']}")
            print(f"    Crop boxes in pixels {hit['boxes_px']}\n")
    if not result["results"]:
        print("No matching words in the two excerpts.\n")
    print(result["title"])
    print(" · ".join(result["authors"]))
    print(result["source"])
    print(result["copyright"], " · ", result["license"])
    print(result["changes"])
    print("\nOpen the local source viewer\n" + view.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
