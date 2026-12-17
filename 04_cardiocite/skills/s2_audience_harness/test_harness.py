"""Synthetic checks for discovery, activation, isolation and score denominators."""

import json
from types import SimpleNamespace

import pytest

from step4.s1_skill_generation.generate import generate
from step4.s2_audience_harness.harness import SKILLS, activate, discover, request, score


def call(name):
    return {"id": "x", "function": {"name": "load_skill", "arguments": json.dumps({"name": name})}}


def test_only_metadata_then_one_body():
    catalog = discover(SKILLS)
    data = request("Synthetic wording", list(catalog.values()))
    assert data["messages"][1]["content"] == "Synthetic wording"
    for name, skill in catalog.items():
        assert skill.description in data["messages"][0]["content"]
        assert skill.file.read_text() not in data["messages"][0]["content"]
        selected, packet = activate({"tool_calls": [call(name)]}, catalog)
        assert selected == name and packet["content"] == skill.file.read_text()
    assert activate({"tool_calls": [call("../other")]}, catalog) == ("invalid", None)
    assert activate({"tool_calls": [call(k) for k in catalog]}, catalog) == ("ambiguous", None)
    assert activate({}, catalog) == ("missing", None)


def test_missing_is_a_failure():
    result = score(
        {"a": {"audience": "expert"}, "b": {"audience": "patient"}},
        {"a": {"selection": "writing-for-experts"}, "b": {"selection": "missing"}},
    )
    assert result["accuracy"] == result["coverage"] == result["macro_f1"] == 0.5


def test_regeneration_is_separate(tmp_path):
    packages = {k: s.file.read_text() for k, s in discover(SKILLS).items()}
    client = SimpleNamespace(
        model="fixture", complete=lambda *a, **kw: {"message": {"content": json.dumps(packages)}}
    )
    dest = tmp_path / "candidate"
    generate(client, dest)
    assert discover(dest / ".agents/skills").keys() == packages.keys()
    with pytest.raises(FileExistsError):
        generate(client, dest)


def test_render_adapter_keeps_historical_config_unchanged(tmp_path):
    from step3.s3_agent_loop.loop import RunSpec
    from step4.s2_audience_harness.render import render_from_research

    spec = RunSpec("sample", tmp_path, "render", {}, {})
    run = render_from_research(
        spec, {"question_id": "synthetic", "question": "Which?", "audience": "expert"}, {}
    )
    assert run.spec.skills_dir == SKILLS and run.spec.skills_mode == "auto"
    assert spec.skills_mode == "off" and spec.skills_dir != SKILLS
