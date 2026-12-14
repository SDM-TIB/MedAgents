from copy import deepcopy

import pytest

from infra.refine import observations as obs


def case(status="answered", cited=("x",), shown=("x",), answerable=True):
    q = {
        "question_id": "abc",
        "family_id": "f",
        "audience": "expert",
        "answerable": answerable,
        "evidence": [{"page_id": "x"}] if answerable else [],
    }
    r = {
        "question_id": "abc",
        "run_id": "run",
        "claims": [{"text": "sample", "pages": list(cited)}] if status == "answered" else [],
        "status": status,
        "elapsed_seconds": 2,
        "error_type": "timeout" if status == "error" else None,
        "searches_used": 1,
    }
    trace = [
        {"type": "tool_result", "status": "ok", "page_ids": ["y"] * 10 + ["x"], "name": "search_corpus"},
        {
            "type": "tool_result",
            "status": "ok",
            "name": "read_page",
            "images": [{"page_id": p} for p in shown],
        },
        {"type": "final", "source": "loop", **deepcopy(r)},
    ]
    for event in trace:
        event.update({"question_id": "abc", "run_id": "run"})
    return q, r, trace


def test_retrieval_is_separate_from_citation_and_image_access():
    row = obs.observe(*case("answered", ("x", "y"), ("x",)))
    assert not row["first_ten"] and row["first_all"]
    assert row["inspected"] and row["cited"] and not row["exact"]
    assert not row["images_for_citations"] and row["cited_without_image"]
    other = obs.observe(*case("answered", ("y",), ("y",)))
    assert not other["inspected"] and not other["cited"] and other["images_for_citations"]
    assert row["max_reference_rank"] == 11


def test_gaps_errors_and_unlinked_claims():
    data = [
        obs.observe(*case()),
        obs.observe(*case("error")),
        obs.observe(*case("answered", ())),
        obs.observe(*case("insufficient", answerable=False)),
        obs.observe(*case("error", answerable=False)),
    ]
    result = obs.summary(data)
    assert result["images_for_citations"] == [1, 3]
    assert result["abstention"] == [1, 2] and result["decision"] == [3, 5]
    assert result["errors"] == 2


def test_inconsistent_trace_and_pairing_are_rejected():
    q, row, events = case()
    events[-1]["claims"] = []
    with pytest.raises(ValueError):
        obs.observe(q, row, events)
    a = obs.observe(*case())
    with pytest.raises(ValueError):
        obs.compare([a], [{**a, "family_id": "other"}])


def test_actions_and_new_images_exclude_automatic_initial_search():
    q, r, events = case()
    meta = {"question_id": "abc", "run_id": "run"}
    events.extend(
        [
            dict(meta, type="tool_call", client="stage", name="search_corpus"),
            dict(meta, type="tool_call", client="mcp", name="read_page"),
            dict(meta, type="prompt", images=[{"page_id": "y"}]),
        ]
    )
    item = obs.observe(q, r, events)
    assert item["actions"] == {"read_page": 1}
    assert item["extra_image_pages"] == 1 and item["cites_extra_image"]
    assert item["initial_page_ids"] == ["y"] * 10
    out = obs.summary([item])
    assert out["questions_with_tools"] == out["cites_more_images"] == 1
    assert out["questions_with_more_search"] == 0
