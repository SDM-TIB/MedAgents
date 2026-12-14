"""Audit conditions without running a model or accessing a benchmark file."""

import pytest

from eval.core import sha, write, write_rows
from infra import delivery_audit as audit
from retrieval.records import digest, read

BUDGET = {"search": {"top_k": 10, "calls": 12}, "rag": {"image_pages": 3}}
PAGES = {key: key * 64 for key in "abcd"}
IMAGE = {"page_id": "a", "source_sha256": PAGES["a"]}
ARM = {"run_id": "fixture", "stage": "s2", "images": True, "model": "qwen4"}
ROW = {
    "question_id": "fixture-q",
    "run_id": "fixture",
    "prompt_images": 1,
    "searches_used": 1,
    "trace": "traces/fixture.jsonl",
    "status": "answered",
}


def events():
    header = {k: ROW[k] for k in ("question_id", "run_id")}
    return [
        {
            **header,
            "source": "tools",
            "name": "search_corpus",
            "status": "ok",
            "query": " fiction ",
            "page_ids": ["a"],
            "type": "tool_result",
            "duration_s": 1.3,
        },
        {**header, "source": "loop", "type": "prompt", "images": [dict(IMAGE)]},
    ]


def inspect(items):
    return audit.inspect_trace(items, ROW, ARM, PAGES, BUDGET)


def test_checks_page_id_and_original_image_digest():
    items = events()
    queries, issues = inspect(items)
    assert queries == [(audit.signature("fiction"), ("a",), 1.3)]
    assert not issues
    items[1]["images"][0]["source_sha256"] = PAGES["b"]
    assert inspect(items)[1] == {"wrong_image_source": 1}
    items[1]["images"][0]["page_id"] = "b"
    assert inspect(items)[1] == {"wrong_prompt_pages": 1}


def test_missing_call_and_missing_prompt_are_counted():
    assert inspect([])[1] == {
        "no_prompt": 1,
        "fixed_search_not_delivered_once": 1,
        "prompt_count_mismatch": 1,
    }
    items = events()
    items[0]["status"] = "error"
    assert inspect(items)[1] == {
        "fixed_search_not_delivered_once": 1,
        "search_error": 1,
        "wrong_prompt_pages": 1,
    }


def test_text_control_delivery_and_over_budget():
    items = events()
    items[0]["images"] = [IMAGE]
    _, issues = audit.inspect_trace(
        items, dict(ROW, searches_used=13), dict(ARM, stage="s3", images=False), PAGES, BUDGET
    )
    assert issues == {"tool_image_in_text_control": 1, "budget_overrun": 1, "image_in_text_control": 1}


@pytest.mark.parametrize(
    "changes",
    [
        {"page_ids": ["a", "a"]},
        {"page_ids": ["z"]},
        {"unknown_page_ids": ["z"]},
        {"question_id": "foreign"},
        {"run_id": "foreign"},
    ],
)
def test_bad_delivery_fails_closed(changes):
    items = events()
    items[0].update(changes)
    with pytest.raises(ValueError):
        inspect(items)


def test_comparison_distinguishes_order_membership_and_missing_delivery():
    left = {k: ("q", ("a", "b")) for k in "ABCDE"}
    right = {**left, "B": ("q", ("b", "a")), "C": ("q", ("b", "c")), "D": None, "E": ("query", ("a", "b"))}
    assert audit.compare(left, right)["counts"] == {
        "order_changed": 1,
        "pages_changed": 1,
        "unavailable": 1,
        "identical": 1,
        "query_changed": 1,
    }
    with pytest.raises(ValueError):
        audit.compare({"A": None}, right)


def test_study_uses_sealed_traces_without_a_question_file(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    area = root / "build" / "test-fixture"
    area.mkdir(parents=True)
    (root / "retrieval").mkdir()
    (root / "corpus").mkdir()
    table = root / "corpus/pages.tsv"
    table.write_text("page_id\timage_sha256\na\t" + PAGES["a"] + "\n")
    frozen = root / "retrieval/FROZEN.yaml"
    write(frozen, {"inputs_sha256": {"files": {"corpus/pages.tsv": sha(table)}}})
    lock = sha(frozen)
    plan = {"phase": "test", "question_sha256": "q", "arms": {"open_s2": ARM}, "locks": {"retrieval": lock}}
    write(area / "design.json", plan)
    folder = root / "runs" / ARM["run_id"]
    (folder / "traces").mkdir(parents=True)
    trace = folder / ROW["trace"]
    response = folder / "responses.jsonl"
    write_rows(trace, events())
    write_rows(response, [ROW])
    write(
        folder / "manifest.json",
        {
            **ARM,
            "model": {"name": ARM["model"]},
            "state": "completed",
            "retrieval": {"frozen_sha256": lock},
            "budget": BUDGET,
            "benchmark": {"sha256": "q", "questions": 1},
            "outputs_sha256": {ROW["trace"]: digest(trace), response.name: digest(response)},
        },
    )
    for obj in [audit, audit.record]:
        monkeypatch.setattr(obj, "ROOT", root)
    monkeypatch.setattr(audit, "location", lambda phase: area)
    monkeypatch.setattr(audit.record, "git", lambda *args: "test")
    out = audit.audit("test")
    info = read(out / "audit.json")
    assert info["arms"]["open_s2"]["delivery"]["prompt_images"] == 1
    assert info["arms"]["open_s2"]["issues"] == {}
    assert "fiction" not in (out / "audit.json").read_text()
    trace.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        audit.audit("test")
