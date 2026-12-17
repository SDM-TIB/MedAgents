"""Load distinct runtime instructions from the packaged Markdown file."""
from pathlib import Path


def load_prompts(path):
    sections = {}
    for block in path.read_text(encoding="utf-8").split("\n## ")[1:]:
        name, _, body = block.partition("\n")
        if name in sections or not body.strip():
            raise ValueError(f"Duplicate or empty prompt section: {name}")
        sections[name] = body.strip()
    if sections.keys() != {"Persona", "Guideline research", "Writing skill selection", "Chat routing"}:
        raise ValueError("Check the four section headings in AGENTS.md")
    persona = sections["Persona"]
    return (persona + "\n" + sections["Guideline research"],
            persona + "\n\n" + sections["Chat routing"],
            sections["Writing skill selection"])


SYSTEM, PLAN, INSTRUCTION = load_prompts(Path(__file__).with_name("AGENTS.md"))
