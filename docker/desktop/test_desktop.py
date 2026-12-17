"""Offline desktop checks, without weights or credentials."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "runtime"))
from start import recommend
from agent.tools.service import ToolContext, ToolService


def test_recommendations():
    assert "dflash2" in recommend("Darwin", "arm64", 64)
    assert "q4_K_M" in recommend("Windows", "AMD64", 64)
    assert recommend("Windows", "AMD64", 16) == "qwen3.5:9b"
    assert recommend("Darwin", "arm64", 8) == "qwen3.5:4b"


def test_skill_activity(tmp_path):
    ctx = ToolContext(corpus=None, retrieval=None, sandbox=None, budget={}, images_enabled=True,
                      workspace=tmp_path, delivery_dir=tmp_path, tracer=None)
    events = []
    ctx.progress = events.append
    service = ToolService(ctx)
    name = "writing-for-experts"
    skill = Path(".agents/skills", name, "SKILL.md")
    (tmp_path / skill).parent.mkdir(parents=True)
    (tmp_path / skill).write_text("private contents")
    service.call("bash", {"command": "cat " + str(skill.as_posix())})
    service.call("bash", {"command": "false"})
    assert events == [{"tool": "skill", "name": name}]


def test_provider_choice():
    from start import api_options, ROUTER
    assert api_options(None, "vendor/vision")[0:3] == (ROUTER, "vendor/vision", "OPENROUTER_API_KEY")
    assert api_options("https://example.org/v1/", "model-2") == (
        "https://example.org/v1", "model-2", "CC_API_KEY", False)
    assert api_options("http://localhost:9000/v1", "local") == (
        "http://host.docker.internal:9000/v1", "local", "CC_API_KEY", True)
    import pytest
    for url in ("http://example.org", "https://user:pass@example.org", "https://example.org/?key=x"):
        with pytest.raises(SystemExit):
            api_options(url, "model")
