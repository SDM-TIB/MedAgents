"""Check the exact full-page handoff from the sealed corpus to the two image loaders.

Run offline. Each placement is checked independently. The stored per-page
records contain identities and digests only. Temporary PNGs are discarded.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from PIL import __version__ as PILLOW_VERSION

from agent.harness import config, images
from agent.harness.corpus import Corpus
from eval import decision
from eval.evidence_blind import Pages
from infra.record import ROOT, run, sha, write
from retrieval.records import DB, DEV, inputs, require, write_rows

CATALOGUE = Path("corpus/pages.tsv")


def pixels(image):
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def compare(placement, original, delivered):
    """Check pixels and placement lineage, independent of container bytes."""
    with Image.open(io.BytesIO(original)) as webp, Image.open(delivered.path) as png:
        require(png.format == "PNG" and png.mode == "RGB", "Unexpected delivery format")
        require(
            webp.size == png.size == (placement["width_px"], placement["height_px"]),
            "Changed page dimensions",
        )
        require(
            delivered.page_id == placement["page_id"]
            and delivered.scale == 1
            and delivered.source_sha256 == placement["image_sha256"]
            and delivered.source_sha256 == hashlib.sha256(original).hexdigest(),
            "Changed source identity",
        )
        require(delivered.sha256 == sha(delivered.path), "Changed delivery digest")
        fingerprint = pixels(webp)
        require(fingerprint == pixels(png), "Changed pixels")
    return {
        "page_id": placement["page_id"],
        "image_sha256": placement["image_sha256"],
        "width": delivered.width,
        "height": delivered.height,
        "rgb_sha256": fingerprint,
        "png_sha256": delivered.sha256,
        "png_bytes": Path(delivered.path).stat().st_size,
    }


def partition(ids):
    catalogue = Pages(ROOT / CATALOGUE)
    budget = config.load_budget()["images"]
    results = []
    with (
        closing(Corpus(ROOT / DB, repo_root=ROOT)) as corpus,
        TemporaryDirectory(dir=ROOT / "build", prefix="page-pixel-check-") as scratch,
    ):
        for pid in ids:
            page = corpus.get_page(pid)
            meta, original = catalogue.load(pid)
            require(
                page
                and page.image_path is not None
                and page.image_path.resolve() == catalogue.get_path(meta["image"])
                and page.doc_id == meta["doc_id"]
                and page.page_num == meta["page_num"]
                and page.image_sha256 == meta["image_sha256"],
                "Mismatched placement",
            )
            delivered = images.prepare(
                page.image_path,
                scratch,
                budget["max_side_px"],
                source_sha256=page.image_sha256,
                page_id=pid,
                fmt=budget["format"],
            )
            results.append(compare(meta, original, delivered))
            Path(delivered.path).unlink()
    return results


def audit(workers):
    require(type(workers) is int and 1 <= workers <= 8, "Use one to eight workers")
    source = inputs(ROOT)
    paths = [ROOT / key for key in source["files"]]
    paths.extend(
        [
            Path(__file__),
            config.BUDGET_FILE,
            Path(images.__file__),
            ROOT / "agent/harness/corpus.py",
            ROOT / "eval/evidence_blind.py",
            ROOT / "eval/decision.py",
            ROOT / "protocols/P3.sha256",
            ROOT / "protocols/P5.sha256",
        ]
    )
    with run(
        "pixel-check", paths, {"workers": workers, "pillow": PILLOW_VERSION, "full_pages": True}
    ) as folder:
        catalogue = Pages(ROOT / CATALOGUE)
        questions = decision.questions(ROOT / DEV)
        catalogue.validate_references(questions)
        ids = sorted(catalogue.catalogue)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = pool.map(partition, [ids[i::workers] for i in range(workers)])
            results = sorted((r for batch in batches for r in batch), key=lambda r: r["page_id"])
        require(ids and [r["page_id"] for r in results] == ids, "Incomplete placement set")
        require(inputs(ROOT) == source, "Inputs changed")
        write_rows(folder / "checked.jsonl", results)
        report = {
            "placements": len(ids),
            "unique_sources": len({r["image_sha256"] for r in results}),
            "distinct_rgb": len({r["rgb_sha256"] for r in results}),
            "dev_questions": len(questions),
            "dev_reference_regions": sum(len(q["evidence"]) for q in questions.values()),
            "dev_reference_placements": len(catalogue.inspected),
            "maximum_png_bytes": max(r["png_bytes"] for r in results),
            "maximum_side_px": max(max(r["width"], r["height"]) for r in results),
        }
        write(folder / "summary.json", report)
    return report


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    print(audit(cli.parse_args().workers))
