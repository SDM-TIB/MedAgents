import pytest
from step1.s3_ocr_three_readers.lib.blocks import blocks, pixels, reconcile, region
from core.llm import load_step1_models
from core.vision import clean
from PIL import Image


def example():
    return dict(
        chandra=dict(
            result=dict(
                text='<div data-bbox="2 2 777 444" data-label="Table"><table><tr><th colspan="2">A</th></tr><tr><td>12</td><td>µg</td></tr></table></div>',
                finish="stop",
            )
        ),
        miner=dict(result=[dict(content="text", type="text", bbox=[0.2, 0.1, 0.7, 0.5])]),
        paddle=dict(result=[dict(text="info", type="text", box=[34, 8, 90, 120], finish="stop")]),
    )


def answer(**updates):
    return dict(
        dict(base="C", changes=[], order=[], section_path=[], figures=[], blank=False, uncertainties=[]),
        **updates,
    )


def test_layout():
    b, w = blocks(example(), (100, 200))
    assert not w
    assert b["P1"]["box"] == [340, 40, 900, 600]
    assert b["M1"]["box"] == [200, 100, 700, 500]
    resolved = reconcile(answer(), b, (100, 200))
    assert 'colspan="2"' in resolved["content_md"] and "µg" in resolved["content_md"]
    assert resolved["layout_json"][0]["box"] == [0, 0, 78, 89]
    with pytest.raises(ValueError):
        reconcile(answer(order=["C1", "C1"]), b, (100, 200))
    with pytest.raises(ValueError):
        reconcile(answer(changes=[{"id": "M1", "text": "edit"}]), b, (100, 200))
    with pytest.raises(ValueError):
        pixels([0, 5, 50, 2], (100, 200))


def test_images_not_transcriptions():
    b, w = blocks(example(), (100, 200))
    output = reconcile(
        answer(
            base="M",
            changes=[dict(id="M1", type="figure")],
            figures=[dict(box=[200, 100, 700, 500], caption="")],
        ),
        b,
        (100, 200),
    )
    assert output["content_md"] == ""
    assert output["figures"][0]["box"] == [20, 20, 70, 100]


def test_no_billing_fields():
    assert clean({"usage": {"count": 12, "cost_details": {"in": 14}, "price": 99}}) == {
        "usage": {"count": 12}
    }


def test_region_crop_and_models():
    im = Image.new("RGB", (100, 200), "white")
    crop = region(im, [100, 100, 500, 500], scale=1)
    assert crop.size == (40, 80)
    models = load_step1_models()
    assert set(models["ocr_readers"]) == {"chandra", "miner", "paddle", "layout"}
    assert models["vlm_merge"]["model"] == "gpt-6.3-astra"


def test_otsl_spans():
    from step1.s3_ocr_three_readers.lib.otsl_tables import decode

    content = decode("<fcel>A<lcel><fcel>B<nl><ucel><xcel><fcel>C<nl>")
    assert (
        content == '<table><tr><td rowspan="2" colspan="2">A</td><td>B</td></tr><tr><td>C</td></tr></table>'
    )
    with pytest.raises(ValueError):
        decode("<ucel><fcel>D")
