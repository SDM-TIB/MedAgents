"""Synthetic tests for the native editor boundary. No model or credential required."""

import json
from unittest.mock import patch

import pymupdf as pdf
import pytest
from PIL import Image

from benchmark.construct import split
from corpus.native import editor, prepare, publish
from corpus.pipeline.split_dedup import render_page_rgb_hash
from infra.record import sha


def test_native_rotation():
    with pdf.open() as doc:
        page = doc.new_page(width=200, height=300)
        page.insert_text((25, 90), "Aster 123")
        words = prepare.extract_words(page)
        assert [w[4] for w in words] == ["Aster", "123"]
        page.set_rotation(90)
        rot = prepare.extract_words(page)
        for i, j in zip(words, rot, strict=True):
            assert [1000 - i[3], i[0], 1000 - i[1], i[2]] == pytest.approx(j[:4], abs=0.02)
        src = doc.tobytes()
        expected = {"rendered_sha256": render_page_rgb_hash(page)[0]}
        assert prepare.verify_pdf(src, expected, rot)
        assert not prepare.verify_pdf(src, expected, words)
        assert not prepare.verify_pdf(src, {"rendered_sha256": "x"}, rot)


def test_pdf_and_raw_access(tmp_path):
    with pdf.open() as doc:
        page = doc.new_page(width=300, height=400)
        page.insert_text((60, 30), "A dictionary")
        doc.save(tmp_path / "page.pdf")
    for name in ("chandra", "miner", "paddle", "words", "blocks"):
        (tmp_path / (name + ".json")).write_text("{}")
    with patch.object(editor, "AREA", tmp_path):
        msg, fp = editor.auxiliary({"tool": "crop", "box": [0, 0, 500, 200]}, tmp_path, tmp_path, 0)
        assert msg.startswith("Tool exit 0")
        with Image.open(fp) as im:
            assert im.width > 1000 and im.convert("L").getextrema()[0] < 10
        msg, _ = editor.auxiliary(
            {
                "tool": "bash",
                "command": """python -c 'import pymupdf as f; print(f.open("page.pdf")[0].get_text())' && test -f chandra.json && test -f miner.json && test -f paddle.json && test ! -f ../.env""",
            },
            tmp_path,
            tmp_path,
            1,
        )
        assert msg.startswith("Tool exit 0") and "A dictionary" in msg
        with pytest.raises(ValueError):
            editor.auxiliary({"tool": "crop", "box": [1, 2, -1, 50]}, tmp_path, tmp_path, 2)


def test_program_keeps_own_reading():
    blocks = {c + "1": {"type": "text", "box": [10, 20, 900, 930], "text": "2"} for c in ("C", "M", "P")}
    d = {
        "base": "P",
        "order": ["C1"],
        "changes": [{"id": "C1", "text": "≥3"}],
        "section_path": ["B", "A"],
        "printed_page": "iv",
        "figures": [],
        "blank": False,
        "uncertainties": ["unit unclear"],
    }
    out = editor.reconcile(d, blocks, (500, 400))
    view, trace = publish.export_page(
        {"page_id": "p", "image_sha256": "0" * 64}, out, publish.ExactHeading()
    )
    assert view["content_md"] == "≥3" and view["section_path"] == ["B", "A"] and not trace["inherited"]
    assert out["flags"] == ["unit unclear"]


def test_only_failed_retry_counts(tmp_path):
    path = tmp_path / "runs/clock-verify-gap-sample"
    seed = "X"
    case = path / seed
    case.mkdir(parents=True)
    (path / "start.json").write_text(json.dumps({"parameters": {"batch": "main"}}))
    (path / "outcomes.jsonl").write_text('{"seed_id":"X","reason":"incomplete","error":"ValueError"}\n')
    for stage in ("aliases", "negative-2-reader"):
        (case / f"{stage}-2-response-1.json").write_text('{"status":200,"response":{"choices":[{}]}}')
    (case / "aliases-answer.json").write_text("{}")
    files = {str(f.relative_to(path)): sha(f) for f in path.rglob("*") if f.is_file()}
    (path / "manifest.json").write_text(json.dumps({"outputs_sha256": files}))
    with patch.object(split, "ROOT", tmp_path):
        assert len(split.technical_failures()[seed]) == 1
        (case / "aliases-answer.json").write_text('{"changed":true}')
        with pytest.raises(ValueError):
            split.technical_failures()


def test_keep_final_graphic_text_separate_from_caption():
    from corpus.native.publish import ExactHeading
    from corpus.native.retain import project
    from corpus.pipeline.layout import export_page

    box = [10, 10, 100, 100]

    def graphic(key, text):
        return dict(id=key, type="figure", text=text, box=box, edited=True)

    label = "<table><tr><th>7%</th><td>Orange</td></tr></table>"
    blocks = [
        dict(id="M1", text="Header", type="title", box=[1, 1, 95, 8]),
        graphic("C1", label),
        graphic("C2", "Unverified description"),
        graphic("C3", "7%"),
        graphic("C4", ""),
        dict(id="C5", text="End", type="text", box=[1, 103, 90, 119]),
    ]
    doc = dict(page_id="item", image_sha256="hash")
    data = dict(section_path=[], layout_json=blocks, figures=[dict(box=box, caption="", file="crop.png")])
    before, index = export_page(doc, data, ExactHeading())
    after, extra, refs = project(
        before,
        index,
        blocks,
        [
            dict(id="C1", text=label),
            dict(id="C2", box=box),
            dict(id="C3", text="7%"),
            dict(id="C4", text=""),
        ],
    )
    assert not refs
    assert [b["text"] for b in extra] == [label, "7%"]
    assert before["content_md"] == "Header\n\n![Illustration](crop.png)\n\nEnd"
    assert after["content_md"] == "Header\n\n![Illustration](crop.png)\n\n" + label + "\n\n7%\n\nEnd"
    assert after["figures"] == before["figures"] and not after["figures"][0]["caption"]


def test_bind_standalone_graphic_link():
    from corpus.native.retain import project

    ph = "![Fig 8](fig8.png)"
    blocks = [dict(id="M6", type="figure", text=ph, edited=True)]
    page = dict(layout_json=[], content_md="![Fig 8](catalog.png)")
    editor = [dict(id="M6", text=ph)]
    result, extra, refs = project(page, dict(placements=[dict(slot=0, index=0)]), blocks, editor)
    assert page == result and not extra and refs == ["M6"]
    with pytest.raises(ValueError):
        project(page, dict(placements=[]), blocks, editor)
