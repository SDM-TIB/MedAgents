"""Local administrative plan validation with synthetic file hashes only."""

import pytest

from eval import core


@pytest.fixture
def design(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    lock = tmp_path / "benchmark/LOCK.sha256"
    lock.parent.mkdir()
    lock.write_text("synthetic\n")
    response = tmp_path / "response"
    response.write_text("data\n")
    plan = {
        "protocol_sha256": core.sha(core.PROTOCOL),
        "lock_sha256": core.sha(lock),
        "judge_provider": "gemma-openrouter",
        "judge_fallback": "gemma-vllm",
        "arms": {"a": core.sha(response), "b": "b" * 64},
        "comparisons": {"pair": {"baseline": "a", "candidate": "b", "skills": True}},
    }
    return plan, tmp_path / "plan.json", response


@pytest.mark.parametrize(
    "issue",
    [
        "wrong_arm",
        "wrong_hash",
        "placeholder",
        "duplicate_digest",
        "bad_id",
        "unknown_arm",
        "same_arm",
        "wrong_type",
        "wrong_direction",
        "duplicate_comparison",
        "missing_field",
    ],
)
def test_invalid_plan_does_not_consume_first_reservation(design, issue):
    plan, path, response = design
    pair = plan["comparisons"]["pair"]
    if issue == "wrong_hash":
        plan["arms"]["a"] = "e" * 64
    if issue == "placeholder":
        plan["arms"]["b"] = None
    if issue == "duplicate_digest":
        plan["arms"]["b"] = plan["arms"]["a"]
    if issue == "bad_id":
        plan["arms"]["../outside"] = "d" * 64
    if issue == "unknown_arm":
        pair["candidate"] = "outsider"
    if issue == "same_arm":
        pair["baseline"] = "b"
    if issue == "wrong_type":
        pair["skills"] = 1
    if issue == "duplicate_comparison":
        plan["comparisons"]["copy"] = pair
    if issue == "missing_field":
        del pair["skills"]
    core.write(path, plan)
    with pytest.raises(ValueError):
        if issue == "wrong_direction":
            expected = dict(pair, baseline="b", candidate="a")
            core.reserve_test(path, "pair", "compare", expected, provider="gemma-openrouter")
        else:
            arm = "other" if issue == "wrong_arm" else "a"
            core.reserve_test(path, arm, "score", response, provider="gemma-openrouter")
    assert not (core.ROOT / "build/eval-seals").exists()


def test_complete_plan_is_pinned_byte_for_byte_only_once(design):
    plan, path, response = design
    core.write(path, plan)
    provider = plan["judge_provider"]
    checked, digest, registration = core.validate_test_plan(path, provider=provider)
    assert checked == plan and digest == core.sha(path)
    assert not (core.ROOT / "build/eval-seals").exists()
    assert core.reserve_test(path, "a", "score", response, provider=provider) == registration
    with pytest.raises(FileExistsError):
        core.reserve_test(path, "a", "score", response, provider=provider)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="different hash"):
        core.reserve_test(path, "pair", "compare", plan["comparisons"]["pair"], provider=provider)
    seals = core.ROOT / "build/eval-seals" / plan["lock_sha256"]
    assert {p.name for p in seals.iterdir()} == {"plan.sha256", "score-a.json"}
