"""Step 1 · S3 — Three Independent OCR Readers (High-Level Entry Point).

Reads every unique page image (2,392 distinct pages) independently with three
pinned open-weight OCR models loaded from `step1/models.json`:

  1. Chandra OCR 2     (`datalab-to/chandra-ocr-2`)        -> block prefix `C`
  2. MinerU2.5-Pro     (`opendatalab/MinerU2.5-Pro-2605-1.2B`) -> block prefix `M`
  3. PaddleOCR-VL-1.6  (`PaddlePaddle/PaddleOCR-VL-1.6` + PP-DocLayoutV3) -> block prefix `P`

Each reader writes one content-addressed JSON record per page image (`ocr/<reader>/<sha256>.json`).
The three outputs are normalized into a common `[id, kind, box, text]` schema (0..1000 coordinates)
with HTML tables before entering the VLM merge in S4.

All GPU engine, OTSL table parsing, and block normalization helpers live in `lib/`.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
from contextlib import closing, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from core.llm import load_step1_models
from step1.s1_split_dedup.lib.inputs import read_only, sha
from step1.s3_ocr_three_readers.lib.blocks import CHANNELS, blocks, compact

HERE = Path(__file__).resolve().parent
MODELS_FILE = HERE.parent / "models.json"
ENGINES_SCRIPT = HERE / "lib" / "engines.py"
READERS = tuple(CHANNELS.values())  # ("chandra", "miner", "paddle")


def list_catalog_images(work: Path) -> dict[str, list[int]]:
    """Verify and collect all unique page images from `catalog.sqlite`."""
    images: dict[str, list[int]] = {}
    with read_only(work / "catalog.sqlite") as db:
        for key, relpath, width, height in db.execute(
            "SELECT DISTINCT image_sha256, image_relpath, width_px, height_px FROM pages ORDER BY 1"
        ):
            if key in images or relpath != f"images/{key}.webp" or len(key) != 64:
                raise ValueError(f"Inconsistent image entry: {key}")
            file = work / relpath
            if sha(file) != key:
                raise ValueError(f"Image hash mismatch for {key}")
            with Image.open(file) as im:
                if im.format != "WEBP" or im.size != (width, height):
                    raise ValueError(f"Invalid image dimensions for {key}")
            images[key] = [width, height]
    if not images:
        raise ValueError("Empty catalog")
    return images


def _run_gpu_engine(stage: Path, reader: str):
    """Stream OCR records from one isolated local GPU process (`lib/engines.py`)."""
    env = dict(
        os.environ,
        HF_HUB_DISABLE_TELEMETRY="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    with subprocess.Popen(
        [sys.executable, "-u", str(ENGINES_SCRIPT), reader, str(MODELS_FILE)],
        cwd=stage,
        env=env,
        stdout=subprocess.PIPE,
        start_new_session=True,
    ) as proc:
        try:
            for line in proc.stdout:
                if line.startswith(b"OCR_ROW "):
                    yield json.loads(base64.b64decode(line[8:].strip(), validate=True))
                elif line.startswith((b"OCR batch ", b"OCR device:")):
                    print(line.decode().strip(), flush=True)
            if proc.wait():
                raise RuntimeError(f"{reader} GPU process exited with non-zero status")
        finally:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()


def run_reader(work: Path, reader: str) -> int:
    """Run one pinned OCR model on all pending pages in `work` (resumable cache)."""
    if reader not in READERS:
        raise ValueError(f"Expected one of {READERS}")
    work = work.resolve(strict=True)
    revision = load_step1_models(MODELS_FILE)["ocr_readers"][reader]["revision"]

    pending = list_catalog_images(work)
    output_dir = work / "ocr" / reader
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    # Skip pages that already have a valid record from the exact pinned model revision.
    for existing in output_dir.glob("*.json"):
        key = existing.stem
        if key in pending:
            row = json.loads(existing.read_bytes())
            if row.get("revision") == revision and row.get("image_sha256") == key:
                pending.pop(key)

    if not pending:
        return 0

    with TemporaryDirectory(dir=work, prefix=f".{reader}-") as tmp:
        stage = Path(tmp)
        (stage / "images").mkdir()
        for key in pending:
            (stage / "images" / f"{key}.webp").symlink_to(work / "images" / f"{key}.webp")

        written = 0
        with closing(_run_gpu_engine(stage, reader)) as rows:
            for row in rows:
                key = row["image_sha256"]
                pending.pop(key)
                record = {field: row[field] for field in ("model", "image_sha256", "size", "result")}
                record["revision"] = revision
                staged = stage / f"{key}.json"
                staged.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
                os.link(staged, output_dir / staged.name)
                written += 1

        if pending:
            raise RuntimeError(f"{len(pending)} missing {reader} results")
        return written


def load_normalized_readings(ocr_dir: Path, image_sha256: str, page_size: tuple[int, int]) -> tuple[dict, list[str]]:
    """Load and normalize all three OCR JSON records for one page into `[id, kind, box, text]` blocks."""
    rows = {
        reader: json.loads((ocr_dir / reader / f"{image_sha256}.json").read_bytes())
        for reader in READERS
    }
    return blocks(rows, page_size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Corpus directory containing catalog.sqlite and images/")
    parser.add_argument("--reader", choices=[*READERS, "all"], default="all", help="Which OCR model(s) to run")
    args = parser.parse_args()

    targets = READERS if args.reader == "all" else (args.reader,)
    for reader in targets:
        added = run_reader(args.work, reader)
        print(f"{reader}: wrote {added} page records", flush=True)


if __name__ == "__main__":
    main()
