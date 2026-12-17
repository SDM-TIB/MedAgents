"""Offline checks for screen identity and response manifest validation."""

import json

import pytest

from step3.s1_model_selection import screen_dev
from study_support.s3_scoring import core


def test_exact_candidate_set():
    with pytest.raises(ValueError, match="exactly one"):
        screen_dev._pairs(["qwen4=a", "qwen4=b", "lfm3=c"], "--response")
    with pytest.raises(ValueError, match="exactly one"):
        screen_dev._pairs(["qwen4=a", "inkling2=b", "astra=c"], "--response")


def test_ids_reject_duplicates():
    assert screen_dev._ids([{"question_id": "b"}, {"question_id": "a"}]) == ["a", "b"]
    with pytest.raises(ValueError, match="duplicate"):
        screen_dev._ids([{"question_id": "a"}, {"question_id": "a"}])


def test_generation_requires_complete_unlimited_and_exact_responses(tmp_path, monkeypatch):
    frozen = tmp_path / "step2/s4_combined_search/FROZEN.yaml"
    frozen.parent.mkdir(parents=True)
    frozen.write_text("{}")
    monkeypatch.setattr(screen_dev.config, "REPO_ROOT", tmp_path)
    dev = tmp_path / "step1/s6_question_set/dev.jsonl"
    dev.parent.mkdir(parents=True)
    dev.write_text('{"question_id":"q"}\n')
    run = tmp_path / "runs/q"
    run.mkdir(parents=True)
    response = run / "responses.jsonl"
    response.write_text(json.dumps({"question_id": "q", "model": "qwen4", "stage": "s3"}) + "\n")
    monkeypatch.setattr(screen_dev.config, "load_model", lambda _: {"_sha256": "model"})
    budget = {"x": 1}
    manifest = {
        "run_id": "q",
        "state": "completed",
        "started": "2026-01-01T00:00:00+00:00",
        "finished": "2026-01-01T00:01:00+00:00",
        "git": {"commit": "commit", "dirty_agent_or_protocols": False},
        "stage": "s3",
        "images": True,
        "skills_mode": "off",
        "skills": [],
        "model": {"name": "qwen4"},
        "model_file": {"sha256": "model"},
        "benchmark": {"path": str(dev), "sha256": core.sha(dev), "questions": 1},
        "extra": {"argv": []},
        "source_responses": None,
        "outputs_sha256": {"responses.jsonl": core.sha(response)},
        "aborted": [],
        "budget": budget,
        "budget_sha256": screen_dev.config.canonical_sha256(budget),
        "seed": 0,
        "corpus": {},
        "retrieval": {
            "frozen_sha256": core.sha(frozen),
            "command": "python -m step2 search --query {query} --k {k}",
            "mode": "oneshot",
        },
        "prompts_sha256": "prompt",
    }
    path = run / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert screen_dev._generation("qwen4", response, ["q"], "commit")["responses_sha256"] == core.sha(
        response
    )
    manifest["extra"]["argv"] = ["--limit=1"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Limited"):
        screen_dev._generation("qwen4", response, ["q"], "commit")
    manifest["extra"]["argv"] = []
    manifest["state"] = "interrupted"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incomplete"):
        screen_dev._generation("qwen4", response, ["q"], "commit")


def test_local_port_only_normalized_for_p2():
    method = lambda command: screen_dev._search_method({"command": command, "mode": "server"})
    a = method("python -m step2 serve --local-port 1234")
    b = method("python -m step2 serve --local-port=5678")
    assert a == b
    assert a != method("python -m step2 serve --local-port 5678 --worker")
    assert method("python other.py --local-port 1234") != method("python other.py --local-port 5678")
    with pytest.raises(ValueError, match="port"):
        method("python -m step2 serve --local-port invalid")


def test_git_clean_state_required(monkeypatch):
    monkeypatch.setattr(
        screen_dev.config, "git_commit", lambda: {"commit": "abc", "dirty_agent_or_protocols": False}
    )
    assert screen_dev._head() == "abc"
    monkeypatch.setattr(
        screen_dev.config, "git_commit", lambda: {"commit": "abc", "dirty_agent_or_protocols": True}
    )
    with pytest.raises(ValueError, match="dirty"):
        screen_dev._head()

