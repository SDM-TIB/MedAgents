"""Bind the executable P3–P5 design. Verification never opens benchmark data.

The list of runtime files is explicit where a directory contains both analysis
and execution code. An empty or partial existing lock is never replaced.
"""

from __future__ import annotations

import argparse

from eval import core

ROOT = core.ROOT
SHARED = {"pyproject.toml", "uv.lock", "infra/record.py", "infra/vast.py"}
CONTROLLER = {
    "infra/study_design.py",
    "infra/study_run.py",
    "infra/study_eval.py",
    "infra/study_session.py",
}


def runtime(directory: str) -> set[str]:
    folder = ROOT / directory
    keep = {".py", ".mjs", ".json", ".sh", ".yaml", ".lock", ".txt", ".in"}
    return {
        p.relative_to(ROOT).as_posix()
        for p in folder.rglob("*")
        if p.suffix in keep
        and not {"tests", "__pycache__", "node_modules"}.intersection(p.parts)
        and not p.name.startswith("test_")
        and p.name != "SELECTED.yaml"
    }


def inventory() -> dict[str, set[str]]:
    generators = (
        runtime("agent/harness")
        | runtime("agent/models")
        | runtime("agent/stages")
        | runtime("agent/tools")
    )
    writing = {
        "agent/.agents/skills/writing-for-experts/SKILL.md",
        "agent/.agents/skills/writing-for-patients/SKILL.md",
        "agent/.agents/skills/audience_adapter.py",
        "agent/harness/skills.py",
        "agent/harness/loop.py",
        "agent/harness/prompts.py",
        "agent/stages/render.py",
        "agent/tools/render.py",
    }
    evaluator = {p.relative_to(ROOT).as_posix() for p in core.program_files()}
    return {
        "P3": SHARED
        | CONTROLLER
        | generators
        | runtime("infra/lfm")
        | {
            "protocols/P3.md",
            "protocols/P3-selection.md",
            "agent/screen_dev.py",
            "infra/vision.py",
            "infra/generation.py",
        },
        "P4": writing | {"protocols/P4.md"},
        "P5": SHARED | CONTROLLER | evaluator | runtime("infra/gemma") | runtime("infra/lfm"),
    }


def contents(paths: set[str]) -> str:
    lines = []
    for path in sorted(paths):
        file = ROOT / path
        core.require(file.resolve() == file and file.is_file(), f"Missing or linked file {path}")
        lines.append(f"{core.sha(file)}  {path}\n")
    return "".join(lines)


def verify(*, create: bool = False) -> None:
    planned = {ROOT / f"protocols/{name}.sha256": contents(paths) for name, paths in inventory().items()}
    if create:
        core.require(not any(p.exists() or p.is_symlink() for p in planned), "Existing lock")
        for path, data in planned.items():
            with path.open("x", encoding="utf-8") as output:
                output.write(data)
    for path, data in planned.items():
        core.require(not path.is_symlink() and path.read_bytes() == data.encode(), f"Changed {path.name}")
        print(path.name, len(data.splitlines()), core.sha(path))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--create", action="store_true", help="first registration in a new study only")
    verify(create=cli.parse_args().create)
