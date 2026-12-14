"""Run one local GPU OCR worker on the catalog's outstanding page images."""

from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import sys
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .inputs import read_only, sha

HERE = Path(__file__).resolve().parent
CHANNELS = ("chandra", "miner", "paddle")


def _images(work):
    images = {}
    with read_only(work / "catalog.sqlite") as db:
        for key, path, width, height in db.execute(
            "SELECT DISTINCT image_sha256, image_relpath, width_px, height_px FROM pages ORDER BY 1"
        ):
            if key in images or path != f"images/{key}.webp" or len(key) != 64 or not key.isalnum():
                raise ValueError("Inconsistent image identifier, path or dimensions")
            file = work / path
            if sha(file) != key:
                raise ValueError(f"Image hash mismatch for {key}")
            with Image.open(file) as im:
                if im.format != "WEBP" or im.size != (width, height):
                    raise ValueError(f"Incorrect image format or dimensions for {key}")
            images[key] = [width, height]
    if not images:
        raise ValueError("Empty catalog")
    return images


def _check(row, model, key, size):
    if (
        not isinstance(row, dict)
        or row.get("model") != model
        or row.get("image_sha256") != key
        or row.get("size") != size
    ):
        raise ValueError(f"Unexpected OCR identity or page dimensions for {key}")
    value = row.get("result")
    if model == "chandra":
        valid = isinstance(value, dict) and isinstance(value.get("text"), str) and "finish" in value
    else:
        box = "bbox" if model == "miner" else "box"
        valid = isinstance(value, list) and all(
            isinstance(item, dict) and "type" in item and box in item for item in value
        )
    if not valid:
        raise ValueError(f"Invalid {model} result for {key}")


@contextmanager
def _exclusive(folder):
    """Serialize access per channel on local POSIX GPU hosts. A crash releases the lock."""
    if os.name != "posix":
        yield
        return
    import fcntl

    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _worker(stage, channel):
    env = dict(
        os.environ,
        HF_HUB_DISABLE_TELEMETRY="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_USE_FLASHINFER_SAMPLER="0",
    )
    env.setdefault("OMP_NUM_THREADS", "4")
    with subprocess.Popen(
        [sys.executable, "-u", str(HERE / "gpu_ocr.py"), channel],
        cwd=stage,
        env=env,
        stdout=subprocess.PIPE,
        start_new_session=True,
    ) as process:
        try:
            for line in process.stdout:
                if line.startswith(b"CC_ROW "):
                    yield json.loads(base64.b64decode(line[7:].strip(), validate=True))
                elif line.startswith((b"CC batch ", b"CC device ")):
                    print(line.decode().strip(), flush=True)
            status = process.wait()
            if status:
                raise RuntimeError(f"{channel} GPU process exited with status {status}")
        finally:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()


def run(work: Path, channel: str) -> int:
    """Return the number of new records. Reuse complete, matching records after interruption."""
    if channel not in CHANNELS:
        raise ValueError("Expected chandra, miner or paddle")
    work = work.resolve(strict=True)
    models = (HERE / "models.json").read_bytes()
    revision = json.loads(models)[channel][1]
    pending = _images(work)
    output = work / "ocr" / channel
    if output.parent.is_symlink() or output.is_symlink():
        raise ValueError("Use a local OCR directory")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _exclusive(output):
        for path in output.glob("*.json"):
            key = path.stem
            if key not in pending or path.is_symlink():
                raise ValueError(f"Unexpected OCR file {path.name}")
            row = json.loads(path.read_bytes())
            _check(row, channel, key, pending.pop(key))
            if row.get("revision") != revision:
                raise ValueError(f"Stale {channel} revision for {key}")
        count = len(pending)
        if not count:
            return 0
        with TemporaryDirectory(dir=work, prefix=f".{channel}-") as name:
            stage = Path(name)
            (stage / "models.json").write_bytes(models)
            (stage / "images").mkdir()
            for key in pending:
                image = work / "images" / f"{key}.webp"
                (stage / "images" / image.name).symlink_to(image)
            with closing(_worker(stage, channel)) as rows:
                for row in rows:
                    key = row.get("image_sha256") if isinstance(row, dict) else None
                    if not isinstance(key, str) or key not in pending:
                        raise ValueError("Unexpected or repeated OCR result")
                    _check(row, channel, key, pending.pop(key))
                    if row.get("revision", revision) != revision:
                        raise ValueError("Unexpected OCR model revision")
                    record = {field: row[field] for field in ("model", "image_sha256", "size", "result")}
                    record["revision"] = revision
                    path = stage / f"{key}.json"
                    path.write_text(
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
                    )
                    # An interrupted write never leaves a partial file in the resumable cache.
                    os.link(path, output / path.name)
            if pending:
                raise RuntimeError(f"{len(pending)} missing {channel} results")
    return count
