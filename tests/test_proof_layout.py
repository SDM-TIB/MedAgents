"""Synthetic tests of document allocation, visual receipt and the published view."""

import copy
import pytest
from corpus.pipeline.terra_books import assign
from corpus.pipeline.proof import code, validate, TILES, gaps
from corpus.pipeline.layout import Sections, export_page


def test_single_worker_owns_a_book_and_hash():
    rows = [
        dict(doc_id=d, page_num=n, image_sha256=k)
        for d, n, k in (("A", 3, "y"), ("A", 2, "x"), ("B", 1, "x"), ("B", 2, "z"))
    ]
    assert assign(rows, ["x", "y", "z"], 2) == [{"A": ["x", "y"]}, {"B": ["z"]}]
    with pytest.raises(ValueError):
        assign(rows, ["no-page"], 2)


def test_zoom_receipts_are_bound_to_image_and_area():
    key = "a" * 64
    r = dict(
        views={k: dict(code=code(key, k), anchor="print") for k in TILES},
        coverage="checked",
        tables_and_notes="checked",
        graphics="checked",
        action="keep",
        findings=[],
        program=None,
    )
    assert validate(r, key, {"base": "C"}) == {"base": "C"}
    with pytest.raises(ValueError):
        validate(r, "b" * 64, {})
    broken = copy.deepcopy(r)
    del broken["views"]["BL"]
    with pytest.raises(ValueError):
        validate(broken, key, {})
    r["views"]["TL"]["anchor"] = ""
    with pytest.raises(ValueError):
        validate(r, key, {})


def test_missing_side_text_is_a_warning_only():
    layout = [
        dict(type="diagram", text="description", box=[0, 0, 100, 100]),
        dict(type="text", text="Heading", box=[0, 0, 100, 15]),
    ]
    source = {
        "P2": dict(type="text", text="side paragraph", box=[600, 300, 970, 750]),
        "M1": dict(type="text", text="Heading", box=[0, 0, 1000, 150]),
    }
    assert gaps(source, {"layout_json": layout}, (100, 100)) == ["P2"]


def _page(n, doc="D"):
    return dict(doc_id=doc, page_id=f"{doc}-{n}", page_num=n, image_sha256="x" * 64)


def _draft(heading):
    return dict(section_path=[heading], content_md=heading, layout_json=[], figures=[])


def test_only_confirmed_ancestor_in_same_book():
    s = Sections()
    s.path(_page(1), _draft("5. Main chapter"))
    assert s.path(_page(2), _draft("5.1 First"))[0] == ["5. Main chapter", "5.1 First"]
    assert s.path(_page(3), _draft("5.2 Second"))[0] == ["5. Main chapter", "5.2 Second"]
    assert s.path(_page(4, "other"), _draft("5.3 Third"))[0] == ["5.3 Third"]
    s.path(_page(6), _draft("6 New"))
    assert s.path(_page(8), _draft("6.1 Last"))[0] == ["6.1 Last"]
    s.path(_page(9), dict(_draft("7 Heading"), content_md="other words"))
    assert s.path(_page(10), _draft("7.1 Local"))[0] == ["7.1 Local"]


def test_in_place_print_number_and_preserved_table():
    fig = dict(file="build/figures/verified/test.png", box=[12, 13, 87, 56], caption="Figure 21 A chart")
    blocks = [
        dict(id="M2", type="image", text="generated description", box=[10, 11, 90, 58]),
        dict(id="P3", type="caption", text="Figure 21 A chart", box=[10, 60, 90, 68]),
        dict(id="C4", type="table", text="<table><tr><td>12</td></tr></table>", box=[10, 75, 90, 95]),
    ]
    d = dict(_draft("5 Heading"), layout_json=blocks, figures=[fig])
    out, meta = export_page(_page(1), d, Sections())
    assert (
        out["content_md"]
        == "![Figure 21](build/figures/verified/test.png)\n\nFigure 21 A chart\n\n" + blocks[2]["text"]
    )
    assert out["layout_json"][0]["box"] == fig["box"]
    assert meta["placements"][0]["method"] == "graphic"
    assert d["layout_json"][0]["type"] == "image"
    d["figures"][0]["caption"] = ""
    d["layout_json"][0]["type"] = "text"
    d["layout_json"][0]["text"] = "Adjacent explanation"
    out, meta = export_page(_page(1), d, Sections())
    assert out["content_md"].startswith("![Illustration](") and "Adjacent explanation" in out["content_md"]
    assert meta["placements"][0]["method"] == "shared"
