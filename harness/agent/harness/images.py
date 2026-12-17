"""Deterministic preparation of page images and crops for native delivery.

Source images are never changed. A delivered image is a PNG rendering of the
whole page or of a crop box given in pixel coordinates of the original image.
Both the SHA-256 of the source file and of the delivered file are recorded so
that every image a model saw can be traced back to its page.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, asdict
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = 400_000_000


class ImageError(ValueError):
    pass


@dataclass
class Delivered:
    path: str
    mime: str
    sha256: str
    width: int
    height: int
    source_sha256: str | None
    source_width: int
    source_height: int
    box: list[int] | None
    scale: float
    kind: str
    page_id: str | None = None

    def trace(self) -> dict:
        data = asdict(self)
        data.pop("mime")
        return data


def _clamp_box(box, width: int, height: int) -> tuple[int, int, int, int]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ImageError("crop must be [x0, y0, x1, y1] in pixels of the original page image")
    try:
        x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    except (TypeError, ValueError) as exc:
        raise ImageError("crop coordinates must be numbers") from exc
    x0, x1 = sorted((max(0, min(width, x0)), max(0, min(width, x1))))
    y0, y1 = sorted((max(0, min(height, y0)), max(0, min(height, y1))))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ImageError(f"crop is empty or smaller than 8 px after clamping to the page ({width}x{height})")
    return x0, y0, x1, y1


def prepare(source: str | Path, out_dir: str | Path, max_side_px: int, *, box=None, kind: str = "page",
            source_sha256: str | None = None, page_id: str | None = None, fmt: str = "png") -> Delivered:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as opened:
        opened.load()
        image = opened.convert("RGB")
    src_w, src_h = image.size
    clamped = None
    if box is not None:
        clamped = _clamp_box(box, src_w, src_h)
        image = image.crop(clamped)
    scale = min(1.0, max_side_px / max(image.size))
    if scale < 1.0:
        size = (max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    if fmt == "png":
        image.save(buffer, format="PNG", optimize=False, compress_level=6)
        mime, ext = "image/png", "png"
    elif fmt in ("jpg", "jpeg"):
        image.save(buffer, format="JPEG", quality=92, subsampling=0)
        mime, ext = "image/jpeg", "jpg"
    else:
        raise ImageError(f"unsupported delivery format: {fmt}")
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    path = out_dir / f"{digest}.{ext}"
    if not path.exists():
        path.write_bytes(data)
    return Delivered(str(path), mime, digest, image.size[0], image.size[1], source_sha256, src_w, src_h,
                     list(clamped) if clamped else None, round(scale, 6), kind, page_id)
