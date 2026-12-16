"""The stored study maps match the working tree and the study content is unchanged."""

from step3 import study_map


def test_maps_are_current_and_study_content_is_identical():
    study_map.check()
    for name in ("P3", "P4"):
        states = [row[4] for row in study_map.rows(name)]
        assert "ported" in states and "identical" in states


def test_prompts_and_skills_are_byte_identical_to_the_study():
    fixed = {row[0]: row[4] for name in ("P3", "P4") for row in study_map.rows(name)}
    for path in (
        "agent/harness/prompts.py",
        "agent/harness/budget.yaml",
        "agent/models/qwen4.yaml",
        "agent/.agents/skills/writing-for-experts/SKILL.md",
        "agent/.agents/skills/writing-for-patients/SKILL.md",
    ):
        assert fixed[path] == "identical"
