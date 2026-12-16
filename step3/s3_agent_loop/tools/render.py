"""P4 file reads exposed through each native harness's existing bash tool name."""

import hashlib
import shlex

from step3.s3_agent_loop.tools import ToolResult


def spec(ctx):
    return {
        "name": "bash",
        "description": "Read one installed writing skill. Only the listed cat commands are available.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "enum": [f"cat {s.file.relative_to(ctx.workspace)}" for s in ctx.render_skills],
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    }


def run(ctx, arguments):
    """Resolve only a staged, hash-checked file. No model-supplied command is executed."""
    refused = ToolResult("Only cat of a single installed SKILL.md is permitted.", status="refused")
    if set(arguments) != {"command"} or not isinstance(arguments["command"], str):
        return refused
    try:
        words = shlex.split(arguments["command"])
    except ValueError:
        return refused
    if len(words) != 2 or words[0] != "cat":
        return refused
    for skill in ctx.render_skills:
        path = skill.file
        if words[1] not in (str(path), str(path.relative_to(ctx.workspace))):
            continue
        if path.resolve() != path or not path.is_file():
            return refused
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != skill.sha256:
            return ToolResult("Changed skill file.", status="error")
        return ToolResult(
            data.decode("utf-8"),
            meta={
                "skill_access": [{"skill": skill.name, "file": "SKILL.md"}],
                "skill_sha256": skill.sha256,
            },
        )
    return refused
