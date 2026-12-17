"""Synthetic placements, repeated graphic evidence and the two independent RRF votes."""

from copy import deepcopy

import pytest

from step2.s3_figure_search.figure_text_search import combined, graphic_documents, target_coverage
from step2.s4_combined_search.fusion import Hit


@pytest.fixture
def example():
    page = {
        "image_sha256": "same",
        "figures": [{"box": [0, 0, 8, 10], "sha256": "crop"}],
        "layout_json": [
            {"type": "figure_text", "box": [0, 0, 10, 4], "text": "included"},
            {"type": "figure_text", "box": [1, 0, 11, 4], "text": "outside"},
            {"type": "caption", "box": [0, 0, 8, 4], "text": "caption"},
        ],
    }
    pages = {"p": page, "other": deepcopy(page)}
    placements = [
        {
            "id": pid + "_f001",
            "page_id": pid,
            "figure_on_page": 1,
            "image_sha256": "same",
            "box_px": [0, 0, 8, 10],
            "crop_sha256": "crop",
        }
        for pid in pages
    ]
    readings = [
        {
            "crop_sha256": "crop",
            "image_sha256": "same",
            "box_px": [0, 0, 8, 10],
            "retrieval_only": True,
            "status": "partial",
            "regions": [[0, 0, 40, 40, "certain", False], [50, 0, 70, 50, "uncertain", True]],
        }
    ]
    return pages, placements, readings, [{"id": "crop", "text": "certain"}]


def test_both_channels_keep_placements_but_count_question_images_once(example):
    keys, docs = graphic_documents(*example)
    assert set(keys) == {"p_f001", "other_f001"}
    assert docs == {"editor": dict.fromkeys(keys, "included"), "lettering": dict.fromkeys(keys, "certain")}
    regions = [{"page_id": pid, "image_sha256": "same", "box": [0, 0, 16, 10]} for pid in example[0]]
    q = {"question_id": "id", "evidence": regions}
    assert list(target_coverage([q], example[0], docs)) == [
        {
            "question_id": "id",
            "image_sha256": "same",
            "placements": sorted(keys),
            "editor": True,
            "lettering": True,
        }
    ]


@pytest.mark.parametrize("damage", ["duplicate", "geometry", "uncertain", "absent", "extra"])
def test_damage_stops_analysis(example, damage):
    _, placements, readings, strings = example
    if damage == "duplicate":
        placements.append(placements[0])
    elif damage == "geometry":
        readings[0]["box_px"][0] += 1
    elif damage == "uncertain":
        strings[0]["text"] += "\nuncertain"
    elif damage == "absent":
        placements.pop()
    else:
        strings.append({"id": "unused", "text": "extra"})
    with pytest.raises(ValueError):
        graphic_documents(*example)


def test_empty_graphics_do_not_receive_rank_or_invalidate_full_primary_list():
    baseline = [Hit(str(i), str(i), 20 - i) for i in range(12)]
    results = combined(baseline, {"editor": [], "lettering": [baseline[-1]]})
    assert results["editor"] == []
    assert [h.page_id for h in results["frozen+editor"]] == [h.page_id for h in baseline]
    assert results["frozen+lettering"][0].page_id == "11"
    assert results["frozen+lettering"][0].score == pytest.approx(1 / 72 + 1 / 61)
