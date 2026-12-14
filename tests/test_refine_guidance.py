from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.harness.retrieval import Hit
from infra.refine.guide import FirstSearch, guided
from infra.refine.initial import cached_question


def sample():
    q = {"question_id": "abc", "question": "Which platform?", "audience": "expert"}
    trace = [
        {
            "type": "tool_result",
            "name": "search_corpus",
            "status": "ok",
            "page_ids": list("abcdefghij"),
            "scores": list(range(10, 0, -1)),
            "query": q["question"],
            "question_id": "abc",
        },
        {"type": "final", "claims": ["ignored"]},
    ]
    return q, trace


def test_cache_exact_only():
    q, trace = sample()
    record = cached_question(q, trace)
    fallback = Mock()
    search = FirstSearch(**record, backend=fallback)
    assert search.search(q["question"], 1) == [Hit("a", 10)]
    fallback.search.assert_not_called()
    search.search(q["question"].lower(), 10)
    fallback.search.assert_called_once_with("which platform?", 10)
    assert set(record) == {"query", "ranking"}


@pytest.mark.parametrize(
    "change", [{"reference": "hidden"}, {"family_id": "x"}, {"question": "other"}, {"question_id": "other"}]
)
def test_mixed_inputs(change):
    q, trace = sample()
    with pytest.raises(ValueError):
        cached_question({**q, **change}, trace)


def test_same_sources_and_response_contract():
    page = SimpleNamespace(header=lambda: "page_id: a", content_md="z" * 320 + " platform details")
    q = "Which platform?"
    active = guided(q, "patient", [page])
    passive = guided(q, "patient", [page], agent=False, images=["a"])
    for prompt in active, passive:
        assert "platform details" in prompt and q in prompt and "patient" in prompt
    assert "read_page" in active and "read_page" not in passive
    assert "Image 1: a" in passive and active.endswith(passive.split("Image 1: a\n\n")[1])
