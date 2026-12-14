from pathlib import Path

import pymupdf
import pytest

from eval.core import sha
from infra.refine import figure_labels as labels


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_screen_to_pdf_coordinates(rotation):
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=500)
        page.insert_text((40, 50), "West")
        page.insert_text((210, 430), "East")
        page.set_rotation(rotation)
        area = pymupdf.Rect(10, 10, 120, 80) * page.rotation_matrix
        box = [int(x * 2) for x in area]
        assert labels.region_text(page, box, page.rect.width * 2, page.rect.height * 2) == "West"
        with pytest.raises(ValueError):
            labels.region_text(page, [-2, 0, 100, 200], page.rect.width, page.rect.height)
        with pytest.raises(ValueError):
            labels.region_text(page, [0, 0, 100, 100], 400, 400)


def test_select_only_the_given_box_and_sheet(tmp_path, monkeypatch):
    monkeypatch.setattr(labels, "PDFS", tmp_path)
    with pymupdf.open() as pdf:
        pdf.new_page(width=400, height=500).insert_text((50, 50), "Earlier")
        pdf.new_page(width=400, height=500).insert_text((50, 50), "Target")
        path = tmp_path / "example.pdf"
        pdf.save(path)
    doc = sha(path)
    path.rename(tmp_path / (doc + ".pdf"))
    record = {
        "page_id": "p",
        "doc_id": doc,
        "page_num": 2,
        "image_sha256": "img",
        "width_px": 400,
        "height_px": 500,
        "figures": [
            {"box": [0, 0, 200, 100], "crop_status": "partial", "caption": "not included"},
            {"box": [0, 100, 200, 200], "crop_status": "complete"},
        ],
    }
    inputs = {doc: labels.source(doc)}
    out = list(labels.extract([record], inputs))
    assert [r["text"] for r in out] == ["Target", ""]
    assert out[0]["crop_status"] == "partial" and "caption" not in out[0]
    with pytest.raises(ValueError):
        list(labels.extract([{**record, "page_num": 0}], inputs))
    Path(inputs[doc]).write_bytes(b"modified")
    with pytest.raises(ValueError):
        labels.source(doc)
    with pytest.raises(ValueError):
        labels.source("../other")
