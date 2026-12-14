"""Routing, privacy and interruption tests. All network traffic stays on loopback."""

import json
import secrets
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

from agent.harness import config
from agent.harness.tracer import Tracer, read_trace
from infra.generation import POLICY, ROUTES, contract, identify, pinned


@pytest.mark.parametrize("route", ROUTES)
def test_routing_is_minimal(route):
    body = {"model": ROUTES[route][0], "input": [{"text": "synthetic input"}], "stream": True}
    assert contract(route, json.dumps(body)) == {**body, "provider": POLICY}
    for change in ({"provider": {"order": []}}, {"model": "unregistered"}, {"plugins": ["web"]}):
        with pytest.raises(ValueError):
            contract(route, json.dumps({**body, **change}))


def test_identity_and_errors():
    meta = {"method": "responses"}
    identify(
        meta,
        {
            "type": "response.completed",
            "response": {
                "id": "gen-test",
                "model": ROUTES["responses"][0],
                "provider": "DeepInfra",
                "output": "private",
            },
        },
    )
    assert meta["terminal"] == "response.completed" and "private" not in str(meta)
    assert meta["reported_provider"] == "DeepInfra"
    for change in ({"provider": "replacement"}, {"model": "other"}):
        with pytest.raises(ValueError):
            identify(meta, change)
    identify(meta, {"type": "response.failed"})
    assert meta["stream_error"]


def test_never_route_astra(monkeypatch):
    state = Path("runs/example/work/Q-5/state")
    monkeypatch.setenv("CARDIOCITE_PROVIDER_PORT", "1234")
    monkeypatch.setenv("CARDIOCITE_PROVIDER_TOKEN", "mock")
    assert not config.endpoint(config.load_model("astra"), state)
    for name in ("qwen4", "inkling2"):
        ep = config.endpoint(config.load_model(name), state)
        assert ep["base_url"] == "http://127.0.0.1:1234/audited/example/Q-5/v1"
        assert ep["api_key_env"] == "CARDIOCITE_PROVIDER_TOKEN"
    monkeypatch.setenv("CARDIOCITE_QWEN4_BASE_URL", "https://invalid.invalid")
    with pytest.raises(config.ConfigError):
        config.endpoint(config.load_model("qwen4"), state)


def test_native_traces_keep_event_only(tmp_path):
    out = tmp_path / "trace.jsonl"
    t = Tracer(out, "run", "q")
    t.emit("adapter", "reasoning", text="unwanted body")
    t.close()
    assert "unwanted body" not in out.read_text()
    assert read_trace(out)[0]["reported"]


def test_ephemeral_authenticated_relay(tmp_path):
    body = {"model": ROUTES["responses"][0], "input": "Never log example content", "stream": True}
    upstream = secrets.token_urlsafe(16)
    with pinned(tmp_path, env={"OPENROUTER_API_KEY": secrets.token_hex(8)}, credential=upstream) as env:
        assert "OPENROUTER_API_KEY" not in env
        base = f"http://127.0.0.1:{env['CARDIOCITE_PROVIDER_PORT']}/audited/r1/Q-1/v1"
        hdr = {"Authorization": f"Bearer {env['CARDIOCITE_PROVIDER_TOKEN']}"}
        assert requests.post(base + "/responses", json=body, timeout=2).status_code == 403
        assert requests.post(base + "/undocumented", headers=hdr, json=body, timeout=2).status_code == 404
        real = requests.Session.post

        def fake(session, url, **kwargs):
            if url.startswith("http://127.0.0.1:"):
                return real(session, url, **kwargs)
            assert kwargs["json"]["provider"] == POLICY
            assert kwargs["allow_redirects"] is False
            assert kwargs["headers"]["Authorization"] == f"Bearer {upstream}"
            assert "Q-1" not in url
            res = requests.Response()
            res.status_code = 200
            res.headers["Content-Type"] = "text/event-stream"
            event = {"type": "response.completed", "response": {"model": body["model"], "output": "OK"}}
            res._content = ("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode()
            res._content_consumed = True
            return res

        # Use Session.post explicitly. The relay is the only outward client.
        with patch.object(requests.Session, "post", fake), requests.Session() as client:
            result = client.post(base + "/responses", json=body, headers=hdr, timeout=3)
            assert result.status_code == 200 and "OK" in result.text
    journal = (tmp_path / "upstream.jsonl").read_text()
    assert not any(
        w in journal for w in (upstream, body["input"], env["CARDIOCITE_PROVIDER_TOKEN"])
    )
    row = json.loads(journal)
    assert row["terminal"] == "response.completed" and row["reported_model"] == body["model"]
    assert row["question_id"] == "Q-1" and "failure" not in row
