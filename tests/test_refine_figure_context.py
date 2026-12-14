from types import SimpleNamespace
from unittest.mock import patch

import pytest

from eval.core import rows
from infra.refine import figure_context as fc
from infra.refine import lookup


def records():
    return [
        {
            "text": "North",
            "page_id": "a",
            "image_sha256": "a1",
            "crop_status": "partial",
            "box": [1, 2, 3, 4],
        },
        {
            "text": "South",
            "page_id": "b",
            "image_sha256": "b1",
            "crop_status": "complete",
            "box": [1, 2, 3, 4],
        },
        {"text": "", "page_id": "c", "image_sha256": "c1", "crop_status": "complete", "box": [1, 2, 3, 4]},
    ]


@pytest.mark.parametrize("stage", ["s2", "s3"])
def test_open_and_fixed_get_the_same_labels_for_the_same_images(stage, tmp_path):
    runner = fc.Illustrated.__new__(fc.Illustrated)
    runner.workspace = tmp_path
    runner.spec = SimpleNamespace(stage=stage)
    sample = [SimpleNamespace(page_id="a", source_sha256="a1")]
    entries = fc.group(records())
    assert set(entries) == {"a", "b"}
    question = "\n\n# Question\nWhich gate?"
    with (
        patch.object(fc, "catalogue", return_value=entries),
        patch.object(lookup.Lookup, "_compose", return_value=("Context" + question, sample)),
    ):
        prompt, images = runner._compose({})
    assert images is sample
    assert prompt.startswith("Context") and prompt.endswith(question)
    assert "North" in prompt and "South" not in prompt and "partial" in prompt
    extra = tmp_path / "figure-labels.jsonl"
    assert extra.exists() == ("figure-labels.jsonl" in prompt) == (stage == "s3")
    if extra.exists():
        assert rows(extra) == records()[:2]


def test_decline_text_for_another_image():
    sample = [SimpleNamespace(page_id="a", source_sha256="b1")]
    with pytest.raises(ValueError):
        fc.supplement(sample, fc.group(records()), True)
