"""Compatibility with the measured skill protocol, without invoking a shell."""

import shlex
from . import ToolResult

NAME = "bash"
NAMES = ("writing-for-experts", "writing-for-patients")


def spec(ctx):
    return {
        "name": NAME,
        "description": "Read one writing skill with cat .agents/skills/<name>/SKILL.md. No other commands.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    }


def run(ctx, arguments):
    try:
        cmd = shlex.split(str(arguments.get("command", "")))
    except ValueError:
        cmd = []
    for name in NAMES:
        rel = f".agents/skills/{name}/SKILL.md"
        path = ctx.workspace / rel
        if len(cmd) == 2 and cmd[0] == "cat" and cmd[1] in (rel, "./" + rel, str(path)):
            return ToolResult(
                path.read_text() + "\n[exit status 0]",
                meta={"skill_access": [{"skill": name, "file": "SKILL.md"}]},
            )
    return ToolResult(
        "Only cat .agents/skills/<name>/SKILL.md is supported. Use read_page to crop images.",
        status="refused",
    )
