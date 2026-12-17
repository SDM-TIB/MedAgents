"""Recreate candidate packages through an injected Chat Completions client."""

import json
from pathlib import Path

from step4.s1_skills.skills import AUDIENCE_SKILL, parse_skill

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "models.json").read_text())
SKILLS = ROOT / ".agents/skills"


def generate(client, output):
    """Write a fresh candidate directory, never replace the study packages."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    cfg = MODELS["skill_generation"]
    prompt = (ROOT / "prompt.md").read_text()
    response = client.complete(
        [{"role": "user", "content": prompt}],
        temperature=cfg["temperature_for_regeneration"],
        max_tokens=cfg["max_tokens"],
    )
    (output / "generation.json").write_text(
        json.dumps(
            {"prompt": prompt, "response": response, "config": cfg, "requested_model": client.model},
            indent=2,
        )
    )
    candidates = json.loads(response["message"]["content"])
    if set(candidates) != set(AUDIENCE_SKILL.values()):
        raise ValueError("Expected exactly two packages")
    for name in AUDIENCE_SKILL.values():
        folder = output / ".agents/skills" / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(candidates[name])
        parse_skill(folder)
        if not candidates[name].split("---", 2)[-1].strip():
            raise ValueError("Missing instructions")
