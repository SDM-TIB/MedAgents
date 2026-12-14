import json

import pytest

from infra.refine import trace_audit as traces


def test_subset(tmp_path):
    p = tmp_path / "raw"
    i = "1" * 20
    good = json.dumps({"question_id": i, "example": 1})
    p.write_text(good + '\n{"question_id":"' + ("b" * 20) + '", malformed}\n')
    assert traces.subset(p, [i])[i]["example"] == 1
    with p.open("a") as f:
        f.write(good)
    with pytest.raises(ValueError):
        traces.subset(p, [i])


def test_tracing_distinguishes_hit_delivery_and_support():
    q = {
        "question_id": "id",
        "question": "what?",
        "family_id": "x",
        "answerable": True,
        "audience": "expert",
        "evidence": [{"page_id": "a"}, {"page_id": "b"}],
    }
    trace = [
        {
            "type": "tool_result",
            "name": "search_corpus",
            "status": "ok",
            "page_ids": ["a"],
            "query": "what?",
        },
        {
            "type": "tool_result",
            "name": "search_corpus",
            "status": "ok",
            "page_ids": ["b"],
            "query": "followup",
        },
        {"type": "prompt", "images": [{"page_id": "a"}]},
        {"type": "tool_result", "name": "read_page", "images": [{"page_id": "b"}]},
    ]
    response = {"claims": [{"text": "answer", "pages": ["a", "z"]}]}
    score = {
        "evidence_result": {"atoms": [{"verdict": "supported"}], "unused_citations": {"C1": ["z"]}},
        "judge_errors": {},
        "decision": True,
        "content_pass": True,
        "audience_pass": True,
        "strict": False,
        "evidence_pass": False,
    }
    data = traces.diagnose(q, response, score, trace)
    assert data["ever_complete"] and not data["first_complete"]
    assert data["reference_seen_but_missing"] and data["cited_without_image"]
    assert data["unused_only"] and not data["reference_exact"]
    assert traces.counts([data, {**data, "answerable": False}])["searches"] == 2
