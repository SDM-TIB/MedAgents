"""Adapter interface between the harness loop and one native agent harness."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from step3.s3_agent_loop.config import REPO_ROOT
from step3.s3_agent_loop.tools import SERVER_NAME, TOOL_NAMES

MCP_SERVER_SCRIPT = REPO_ROOT / "step3" / "s3_agent_loop" / "tools" / "mcp_server.py"

Emit = Callable[..., None]


@dataclass
class Job:
    """One model invocation. Carries no reference answer and no benchmark metadata."""
    prompt: str
    images: list                     # list[images.Delivered] attached to the prompt, in order
    workspace: Path                  # working directory of the harness and root of the sandbox
    state_dir: Path                  # private scratch space of the adapter, outside the workspace
    socket_path: str | None          # tool service socket; None when no tool is enabled
    tools: tuple[str, ...]           # enabled shared tools (subset of TOOL_NAMES)
    skills: list                     # list[skills.Skill] staged in the workspace
    model: dict                      # parsed step3/s1_model_selection/<name>.yaml
    budget: dict
    seed: int | None = None


@dataclass
class Launch:
    argv: list[str]
    env: dict[str, str]
    cwd: str
    stdin: str | None = None
    # argv as written to the trace. Defaults to argv; adapters replace entries that are long or private.
    argv_logged: list[str] | None = None


@dataclass
class AdapterResult:
    final_text: str = ""
    error: str | None = None          # harness or provider error message
    error_type: str | None = None     # provider_error | harness_error
    usage: dict = field(default_factory=dict)
    model_reported: str | None = None  # model or provider identity as reported by the endpoint


class Adapter:
    name = "base"

    def launch(self, job: Job) -> Launch:
        raise NotImplementedError

    def handle_line(self, line: str, emit: Emit) -> None:
        """Consume one line of the harness's standard output."""
        raise NotImplementedError

    def result(self) -> AdapterResult:
        raise NotImplementedError

    def versions(self) -> dict:
        """Versions of the harness runtime, for the run manifest."""
        return {}


def mcp_command(job: Job) -> tuple[str, list[str]]:
    """Command that starts the MCP front end of the tool service for this job."""
    return sys.executable, [str(MCP_SERVER_SCRIPT), "--socket", str(job.socket_path)]


def canonical_tool(name: str) -> tuple[str, bool]:
    """Map a harness tool name to the shared tool name; second value is True for a foreign tool."""
    short = name or ""
    for prefix in (f"mcp__{SERVER_NAME}__", f"{SERVER_NAME}__", f"{SERVER_NAME}."):
        if short.startswith(prefix):
            short = short[len(prefix):]
    return short, short not in TOOL_NAMES


def tool_timeout_s(budget: dict) -> int:
    """Upper bound of one tool call, given to harnesses that enforce a tool timeout."""
    return int(max(budget["bash"]["max_timeout_s"], budget["search"]["timeout_s"]) + 60)
