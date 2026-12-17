"""Offline checks for the 3B start and paired scoring. Only synthetic data."""

from types import SimpleNamespace

import pytest

from step3.s3_agent_loop import config
from step3.s5_runtime import runtime


def test_initial_evidence(monkeypatch):
    pages = [
        SimpleNamespace(
            page_id=str(i),
            image_path=str(i),
            image_sha256="hash",
            header=lambda: "header",
            content_md=f"body {i}",
        )
        for i in range(10)
    ]
    searches = []

    def retrieve():
        searches.append(1)
        return pages

    run = SimpleNamespace(
        spec=SimpleNamespace(stage="s3"),
        images_enabled=True,
        staged=[],
        q={"question": "A question?"},
        audience="patient",
        delivery_dir=None,
        _retrieve_once=retrieve,
    )
    monkeypatch.setattr(
        runtime.images, "prepare", lambda *args, **kw: SimpleNamespace(page_id=kw["page_id"])
    )
    prompt, attached = runtime.InitialRun._compose(run, config.load_budget())
    assert searches == [1]
    assert [a.page_id for a in attached] == ["0", "1", "2"]
    assert prompt.count("<source rank=") == 10
    assert "body 9" in prompt and "counting against the search budget" in prompt
    pages.pop()
    with pytest.raises(ValueError, match="evidence window"):
        runtime.InitialRun._compose(run, config.load_budget())


def test_paired_denominators():
    a = {"x": {"error_type": "format"}, "y": {"error_type": None}}
    b = {"x": {"error_type": None}, "y": {"error_type": None}}
    correct = {"status": "insufficient", "answerable": False, "correct": True}
    sa = {"x": dict(correct, status="format", correct=False), "y": correct}
    sb = {"y": dict(correct, status="answered", correct=False), "x": correct}
    summary = runtime.quality(a, (a, b), (sa, sb))
    assert summary["correct"] == [1, 1]
    assert summary["correct_valid"] == [1, 0]
    assert summary["improved"] == summary["regressed"] == 1
