"""bash: shell and Python in the isolated question workspace, with native image return."""
from __future__ import annotations

from step3.s3_agent_loop import images as imaging
from step3.s3_agent_loop.tools import ToolResult

NAME = "bash"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}


def spec(ctx) -> dict:
    cfg = ctx.budget["bash"]
    properties = {
        "command": {"type": "string",
                    "description": "Shell command, run with bash in the workspace directory. "
                                   "Use `python - <<'EOF' ... EOF` or `python -c` for Python."},
        "timeout_s": {"type": "integer", "minimum": 1, "maximum": cfg["max_timeout_s"],
                      "description": f"Time limit of the command in seconds. Default {cfg['default_timeout_s']}."},
    }
    description = (
        "Run a shell command in an isolated workspace (bash, coreutils, Python 3 with Pillow and NumPy; "
        "no network; files outside the workspace do not exist). Returns the combined standard output and "
        "error and the exit status. Files persist between calls."
    )
    if ctx.images_enabled:
        properties["attach_images"] = {
            "type": "array", "items": {"type": "string"}, "maxItems": cfg["max_attached_images"],
            "description": "Paths of image files in the workspace to attach to the result after the command "
                           "has run, for example a crop you just wrote. You then see these images.",
        }
        description += (
            " Page images fetched with read_page are in pages/. Crop, enlarge or enhance them with Python "
            "and list the resulting files in attach_images to look at them."
        )
    return {
        "name": NAME,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": ["command"],
                       "additionalProperties": False},
    }


def run(ctx, arguments: dict) -> ToolResult:
    command = arguments.get("command")
    if not isinstance(command, str) or not command.strip():
        return ToolResult("bash needs a non-empty 'command' string.", status="error")
    cfg = ctx.budget["bash"]
    try:
        timeout = int(arguments.get("timeout_s") or cfg["default_timeout_s"])
    except (TypeError, ValueError):
        return ToolResult("'timeout_s' must be an integer.", status="error")
    timeout = max(1, min(cfg["max_timeout_s"], timeout))
    # Never let one command outlive the wall-clock limit of the question.
    remaining = ctx.remaining_s()
    if remaining is not None:
        timeout = max(1, min(timeout, int(remaining)))

    ctx.skill_watcher.drain()  # discard accesses that happened outside a command
    result = ctx.sandbox.run(command, timeout, cfg["max_output_chars"])
    loaded = ctx.skill_watcher.drain()

    meta: dict = {"exit_code": result.exit_code, "timed_out": result.timed_out,
                  "command_duration_s": round(result.duration_s, 3), "skill_access": []}
    for skill, path in loaded:
        meta["skill_access"].append({"skill": skill.name, "file": str(path.relative_to(skill.directory))})

    if result.timed_out:
        text = f"{result.output}\n[command stopped after {timeout} s time limit]"
        status = "error"
    else:
        text = f"{result.output}\n[exit status {result.exit_code}]"
        status = "ok"

    delivered = []
    attach = arguments.get("attach_images") or []
    if attach and not ctx.images_enabled:
        text += "\n[attach_images ignored: images are not available in this run]"
    elif attach:
        if not isinstance(attach, list):
            attach = [attach]
        for raw in attach[: cfg["max_attached_images"]]:
            path = ctx.sandbox.resolve_inside(str(raw))
            if path is None or path.suffix.lower() not in IMAGE_SUFFIXES:
                text += f"\n[not attached: {raw} is not an image file inside the workspace]"
                continue
            try:
                delivered.append(imaging.prepare(path, ctx.delivery_dir, ctx.budget["images"]["max_side_px"],
                                                 kind="workspace", fmt=ctx.budget["images"]["format"]))
                text += f"\n[attached: {raw}, {delivered[-1].width} x {delivered[-1].height} px]"
            except Exception as exc:  # unreadable or corrupt image written by the model
                text += f"\n[not attached: {raw} could not be read as an image ({exc})]"
        if len(attach) > cfg["max_attached_images"]:
            text += f"\n[only the first {cfg['max_attached_images']} images were attached]"
    return ToolResult(text.strip("\n"), images=delivered, status=status, meta=meta)
