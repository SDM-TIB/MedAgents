from unittest.mock import patch

import pytest

from agent.harness import config
from infra.refine import generate, guide


def test_preflight_guards():
    with (
        patch.object(generate.client, "search"),
        patch.object(generate.time, "monotonic", side_effect=[0, 2, 2, 10]),
        pytest.raises(ValueError),
    ):
        generate.preflight(10)


def test_open_requires_private_tunnel(monkeypatch):
    monkeypatch.delenv(generate.session.LOCATOR, raising=False)
    with pytest.raises(ValueError, match="Active Qwen"):
        generate.session.attach(config.load_model("qwen4"))


def test_first_call_uses_standard_budget_and_tools(tmp_path, monkeypatch):
    from agent.harness import loop
    from agent.harness.corpus import Page
    from agent.tools import TOOL_NAMES

    monkeypatch.setenv(generate.client.COMMAND, "false")
    question = {"question_id": "abc", "question": "Which platform?", "audience": "expert"}
    ranking = [(str(i), 1 - i / 10) for i in range(10)]
    spec = generate.spec_for(tmp_path, "open_s3", "s3", config.load_model("qwen4"))
    sample = guide.GuidedRun(spec, question, ranking)

    def page(identifier):
        return Page(
            identifier,
            "work",
            1,
            None,
            "digest",
            1000,
            1200,
            "family",
            "sample",
            "book",
            "en",
            2026,
            content_md="Platform five",
        )

    with patch.object(loop, "Corpus") as db, patch.object(loop, "Sandbox"):
        db.return_value.get_page.side_effect = page
        try:
            text, images, tools = sample._setup()
            assert text.count("Platform five") == 10 and not images
            assert set(tools) == set(TOOL_NAMES)
            assert sample.service.summary()["searches_used"] == 1
            assert sample.service.summary()["search_limit"] == 12
        finally:
            sample._cleanup()
