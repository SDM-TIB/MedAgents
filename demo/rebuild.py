"""Reproduce the two text lines from an exact publisher PDF, independently of the search code."""

from __future__ import annotations

import argparse
import math
import re
import urllib.request
from importlib.metadata import version
from itertools import groupby
from pathlib import Path

from . import digest, load, require
from .journal import run, write_json


def compact(text):
    return "".join(x.lower() for x in text if x.isalpha())


def passages(words, clip, scale):
    """Split this specific abstract at the two periods. Group each passage by source line."""
    result, current = [], []
    for word in words:
        current.append(word)
        if not word[4].endswith("."):
            continue
        boxes = []
        for _, seq in groupby(current, key=lambda x: x[5:7]):
            line = list(seq)
            rect = []
            for axis, extreme in enumerate((min, min, max, max)):
                point = extreme(token[axis] for token in line)
                local = (point - clip[axis % 2]) * scale
                rect.append(math.floor(local) if axis < 2 else math.ceil(local))
            boxes.append(rect)
        result.append({"text": " ".join(w[4] for w in current), "boxes_px": boxes})
        current = []
    require(not current and len(result) == 2, "Unexpected source segmentation")
    return result


def reproduce(source, record):
    require(digest(source) == record["pdf_sha256"], "The publisher PDF differs from the verified version")
    import pymupdf

    with pymupdf.open(stream=source, filetype="pdf") as doc:
        page = doc[record["pdf_index"]]
        text = page.get_text()
        require(doc.metadata["title"] == record["title"], "Unexpected title")
        require(
            all(compact(name) in compact(text) for name in record["authors"]), "Author verification failed"
        )
        require(
            "creativecommons.org/licenses/by/4.0/" in re.sub(r"\s+", "", text),
            "Publisher license statement missing",
        )
        clip = pymupdf.Rect(record["clip_pt"])
        require(
            not any(clip.intersects(pymupdf.Rect(x["bbox"])) for x in page.get_image_info()),
            "Image in text-only region",
        )
        scale = record["pixels_per_point"]
        rows = passages(page.get_text("words", clip=clip), clip, scale)
        expected = [{"text": r["text"], "boxes_px": r["boxes_px"]} for r in record["passages"]]
        require(rows == expected, "Text or source regions differ")
        raster = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale),
            clip=clip,
            colorspace=pymupdf.csRGB,
            alpha=False,
            annots=False,
        )
        require(
            digest(raster.samples) == record["rgb_sha256"], "Raster mismatch. Check the renderer version"
        )
        png = raster.tobytes("png")
        require(digest(png) == record["image_sha256"], "PNG differs. Check the locked Python environment")
        return png, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdf", type=Path, help="read an already downloaded publisher PDF")
    source.add_argument("--fetch", action="store_true", help="download only the public PDF into memory")
    args = parser.parse_args()
    record, _ = load()
    params = {
        "source": record["pdf_url"] if args.fetch else "local PDF",
        "pdf_sha256": record["pdf_sha256"],
        "pymupdf": version("pymupdf"),
    }
    with run("rebuild", params) as folder:
        print(folder, flush=True)
        if args.fetch:
            with urllib.request.urlopen(record["pdf_url"], timeout=45) as response:
                binary = response.read()
        else:
            binary = args.pdf.read_bytes()
        write_json(folder / "source.json", {"observed_pdf_sha256": digest(binary)})
        png, rows = reproduce(binary, record)
        with (folder / "abstract.png").open("xb") as f:
            f.write(png)
        write_json(folder / "passages.json", rows)
        print("Verified author list, license URL, text, boxes, pixels and PNG bytes.")
        print(digest(png))


if __name__ == "__main__":
    main()
