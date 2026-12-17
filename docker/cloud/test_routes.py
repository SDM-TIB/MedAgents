"""Offline checks for provider ordering and the evidence boundary."""
import routes


def test_routes(monkeypatch, tmp_path):
    monkeypatch.setenv("CC_MODEL", "primary")
    monkeypatch.setenv("CC_SECONDARY", "secondary")
    monkeypatch.setenv("CC_ROUTER_MODEL", "third")
    monkeypatch.setattr(routes, "KEY", tmp_path / "key")
    monkeypatch.setattr(routes, "_disabled", {})
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    assert [r["model_id"] for r in routes.models("stream")] == ["primary", "secondary"]
    routes.KEY.write_text("fixture")
    calls = []

    def attempt(question, progress, history, video, model):
        calls.append(model["model_id"])
        if model["model_id"] == question:
            return {"status": "insufficient"}
        return {"status": "error", "reason": "provider"}

    assert routes.generate(attempt, "primary", lambda _: None, [], False)["status"] == "insufficient"
    assert calls == ["primary"]
    calls.clear()
    routes.generate(attempt, "third", lambda _: None, [], False)
    assert calls == ["primary", "secondary", "third"]
    monkeypatch.setattr(routes.time, "monotonic", lambda: 10)
    routes.deny("stream", "secondary", 404)
    assert routes.unavailable("stream", "secondary")
    assert not routes.unavailable("generate", "secondary")
    monkeypatch.setattr(routes.time, "monotonic", lambda: 311)
    assert not routes.unavailable("stream", "secondary")
