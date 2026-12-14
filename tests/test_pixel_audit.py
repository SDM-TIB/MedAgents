"""Whole-page controls catch changed lineage even for a visually similar file."""

from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from infra import pixel_audit as audit


@pytest.fixture
def example(tmp_path):
    source = tmp_path / "source.webp"
    Image.new("RGB", (37, 61), color=(200, 202, 205)).save(source, lossless=True)
    entry = {
        "page_id": "p1",
        "image_sha256": audit.sha(source),
        "width_px": 37,
        "height_px": 61,
    }
    file = audit.images.prepare(source, tmp_path, 2000, page_id="p1", source_sha256=entry["image_sha256"])
    return entry, source.read_bytes(), file


def test_image_equality_and_lineage(example):
    row = audit.compare(*example)
    assert row["page_id"] == "p1"
    assert row["width"] == 37 and row["height"] == 61
    assert row["image_sha256"] != row["png_sha256"]
    assert row["png_bytes"] > 0 and len(row["rgb_sha256"]) == 64


def test_changed_pixel_even_after_redigest(example):
    entry, binary, file = example
    image_path = Path(file.path)
    with Image.open(image_path) as image:
        image.putpixel((0, 0), (200, 203, 205))
        image.save(image_path)
    with pytest.raises(ValueError, match="Changed pixels"):
        audit.compare(entry, binary, replace(file, sha256=audit.sha(image_path)))


@pytest.mark.parametrize(
    "changes", [{"page_id": "p2"}, {"scale": 0.99}, {"source_sha256": "b" * 64}, {"sha256": "c" * 64}]
)
def test_wrong_attribution_or_parameters(example, changes):
    entry, binary, file = example
    with pytest.raises(ValueError):
        audit.compare(entry, binary, replace(file, **changes))


@pytest.mark.parametrize("n", [0, 9, True])
def test_bad_partition_count_prevents_input_access(n):
    with pytest.raises(ValueError):
        audit.audit(n)
