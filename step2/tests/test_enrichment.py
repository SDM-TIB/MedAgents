"""Network boundary tests using intercepted, synthetic transport only."""

from types import SimpleNamespace

import pytest
import requests

from step2.s2_text_search.contextual_prefix import CONTEXT_MODEL, Job, Response, _remote, jobs
from step2.s4_combined_search.frozen_search import query_language


def test_english_control_and_document_boundaries():
    pages = {
        "a": {
            "doc_id": "left",
            "page_num": 1,
            "content_md": "left",
            "section_path": [],
            "chunks": ["left"],
        },
        "b": {
            "doc_id": "right",
            "page_num": 2,
            "content_md": "right",
            "section_path": [],
            "chunks": ["right"],
        },
    }
    prepared = list(jobs(pages, {"a": "What?", "b": "Welche?"}, {"a": "en", "b": "de"}))
    assert len(prepared) == 3
    assert prepared[0].payload["following_excerpt"] == prepared[1].payload["preceding_excerpt"] == ""
    assert prepared[2].payload == {"question": "Welche?"}
    assert prepared[2].provider == "google"


def test_loopback_never_uses_credentials_or_proxy(monkeypatch):
    def intercept(self, url, *, headers, json, timeout, allow_redirects):
        assert self.trust_env is False and not headers and allow_redirects is False
        assert url == "http://127.0.0.1:8000/v1/chat/completions"
        assert json["model"] == CONTEXT_MODEL and "provider" not in json
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "model": CONTEXT_MODEL,
                "choices": [{"finish_reason": "stop", "message": {"content": '{"outputs":["a"]}'}}],
            },
        )

    monkeypatch.setattr(requests.Session, "post", intercept)
    monkeypatch.setattr("step2.s2_text_search.contextual_prefix._key", lambda *_: pytest.fail("Unexpected credentials"))
    job = Job("context", "a", 1, {}, 8000, "sha")
    assert _remote(None, job) == Response("sha", '{"outputs":["a"]}', CONTEXT_MODEL, "loopback", "stop")
    with pytest.raises(ValueError, match="port"):
        _remote(None, Job("context", "a", 1, {}, "bad"))


def test_live_language_is_overridable():
    assert query_language("Which device?", None) == "en"
    assert query_language("What was recommended?", None) == "en"
    assert query_language("Welche Geräte?", None) == "de"
    assert query_language("Welche Geräte?", "en") == "en"


def test_only_model_text_and_revision_leave_transport(monkeypatch):
    from step2.s2_text_search.contextual_prefix import CONTEXT_RELEASE, OPENROUTER, URL

    def intercept(self, url, *, headers, json, timeout, allow_redirects):
        assert self.trust_env is False and allow_redirects is False
        if url == OPENROUTER:
            assert json["provider"] == {"data_collection": "deny"}
            assert json["reasoning"] == {"enabled": False, "exclude": True}
            assert set(headers) == {"Authorization"}
            fmt = json["response_format"]["json_schema"]["schema"]["properties"]["outputs"]
            assert fmt["minItems"] == fmt["maxItems"] == 1
            reply = {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"outputs":["a"]}'}}],
                "model": CONTEXT_MODEL,
                "usage": {"other_private_field": "ignored"},
            }
        else:
            assert url == URL and set(headers) == {"x-goog-api-key"}
            reply = {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [{"thought": True, "text": "hidden"}, {"text": '{"outputs":["b"]}'}]
                        },
                    }
                ],
                "modelVersion": "test-translation",
            }
        return SimpleNamespace(status_code=200, json=lambda: reply)

    monkeypatch.setattr(requests.Session, "post", intercept)
    monkeypatch.setattr("step2.s2_text_search.contextual_prefix._key", lambda *_: "synthetic")
    assert _remote(None, Job("context", "a", 1, {})) == Response(
        CONTEXT_RELEASE, '{"outputs":["a"]}', CONTEXT_MODEL, None, "stop"
    )
    assert _remote(None, Job("translation", "b", 1, {})) == Response(
        "test-translation", '{"outputs":["b"]}', "test-translation", "google", "stop"
    )
