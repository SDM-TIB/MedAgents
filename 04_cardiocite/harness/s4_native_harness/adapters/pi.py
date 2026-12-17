"""Pi harness (``pi`` coding agent) for LFM3-VL.

Pi runs once per question in print mode with its JSON event stream::

    pi --print --mode json --agent-dir <private dir> --no-session ...

Configuration is written to a private agent directory per question, so nothing
from ``~/.pi`` reaches a run:

* ``models.json``  the OpenAI-compatible endpoint that serves the model
* ``mcp.json``     the ``cardiocite`` tool server with ``direct`` exposure, so the
  three tools are declared to the model like built-in tools

Pi's own tools (read, bash, edit, write, grep, find, ls, codemode,
tool_search), context files, prompt templates and discovered skills (including
Pi's built-in system skills) are switched off. Pi's MCP support is itself a
built-in extension, so ``--no-extensions`` is used only in stages without
tools; user extensions cannot load in any stage because the agent directory is
private and project-local files are not trusted (``--no-approve``).

Skills staged in the workspace are listed in the system prompt with Pi's own
skills section (see :func:`pi_skills_section`).
"""
from __future__ import annotations

import json
import subprocess

from step3.s3_agent_loop import config
from step3.s3_agent_loop.tools import SERVER_NAME
from step3.s4_native_harness.adapters.base import (
    Adapter,
    AdapterResult,
    Emit,
    Job,
    Launch,
    canonical_tool,
    mcp_command,
    tool_timeout_s,
)

PI_BINARY = config.NODE_MODULES / ".bin" / "pi"
TOKEN_KEYS = {"input": "input_tokens", "output": "output_tokens", "cacheRead": "cached_input_tokens",
              "cacheWrite": "cache_write_input_tokens", "totalTokens": "total_tokens"}


def _xml(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
            .replace("'", "&apos;"))


def pi_skills_section(skills) -> str:
    """The skills section of Pi's system prompt, as Pi writes it for a bash reader.

    Pi 1.10.0 adds this section itself only when its built-in ``read`` or
    ``bash`` tool is active (``core/system-prompt.js``). Both are switched off
    here because they would read the host file system, so the adapter appends
    the section with the wording of Pi's ``formatSkillsForPrompt(skills, "bash")``.
    """
    lines = [
        "The following skills provide specialized instructions for specific tasks.",
        "Use bash to load a skill's file when the task matches its description.",
        "Resolve relative paths against the skill's directory (parent of SKILL.md). Use absolute paths in tool calls.",
        "",
        "<available_skills>",
    ]
    for skill in skills:
        lines += ["  <skill>", f"    <name>{_xml(skill.name)}</name>",
                  f"    <description>{_xml(skill.description)}</description>",
                  f"    <location>{_xml(str(skill.file))}</location>", "  </skill>"]
    lines.append("</available_skills>")
    return "\n".join(lines)


class PiAdapter(Adapter):
    name = "pi"

    def __init__(self) -> None:
        self._final: str | None = None
        self._error: str | None = None
        self._usage: dict[str, int] = {}
        self._settled = False
        self._model_reported: str | None = None

    def launch(self, job: Job) -> Launch:
        if not PI_BINARY.exists():
            raise FileNotFoundError(f"pi is not installed in {config.NODE_MODULES}")
        model = job.model
        ep = config.endpoint(model)
        pi_cfg = model.get("pi") or {}
        provider = ep.get("provider", "endpoint")
        model_id = ep.get("model_id", model["model_id"])
        key_env = ep.get("api_key_env")
        key = config.secret(key_env) if key_env else None

        agent_dir = job.state_dir / "pi-agent"
        agent_dir.mkdir(parents=True, exist_ok=True)
        sampling = dict(pi_cfg.get("sampling") or {})
        if job.seed is not None:
            sampling.setdefault("seed", job.seed)
        entry = {
            "id": model_id, "name": model["name"],
            "input": ["text", "image"] if model.get("vision", True) else ["text"],
            "reasoning": bool(pi_cfg.get("reasoning", False)),
            "contextWindow": int(pi_cfg.get("context_window", 128000)),
            "maxTokens": int(pi_cfg.get("max_tokens", 16384)),
            # Pi requires the field; zero keeps monetary values out of its event stream.
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        }
        if sampling:
            entry["samplingParams"] = sampling
        if pi_cfg.get("compat"):
            entry["compat"] = pi_cfg["compat"]
        provider_cfg = {"baseUrl": ep["base_url"], "api": ep.get("api", "openai-completions"),
                        # "$NAME" is resolved by Pi from the environment; the key is not written to disk.
                        "apiKey": f"${key_env}" if key else "none", "models": [entry]}
        (agent_dir / "models.json").write_text(json.dumps({"providers": {provider: provider_cfg}}, indent=1))
        (agent_dir / "settings.json").write_text(json.dumps({"quietStartup": True}, indent=1))

        argv = [str(PI_BINARY), "--print", "--mode", "json", "--agent-dir", str(agent_dir), "--no-session",
                "--no-context-files", "--no-prompt-templates", "--no-themes", "--no-skills",
                "--offline", "--no-approve", "--provider", provider, "--model", model_id]
        if pi_cfg.get("thinking"):
            argv += ["--thinking", str(pi_cfg["thinking"])]
        if job.tools:
            command, args = mcp_command(job)
            (agent_dir / "mcp.json").write_text(json.dumps({
                "autoEnableCodemode": False,
                "mcpServers": {SERVER_NAME: {"command": command, "args": args, "exposure": "direct",
                                             "timeout": tool_timeout_s(job.budget)}},
            }, indent=1))
            argv += ["--no-builtin-tools", "--tools", ",".join(f"mcp__{SERVER_NAME}__{t}" for t in job.tools)]
        else:
            argv += ["--no-tools", "--no-mcp", "--no-extensions"]
        if job.skills:
            argv += ["--append-system-prompt", pi_skills_section(job.skills)]
        for image in job.images:
            argv.append(f"@{image.path}")

        env = config.base_env()
        env["PI_OFFLINE"] = "1"
        if key:
            env[key_env] = key
        # The prompt goes to standard input; Pi prepends piped input to the first prompt.
        return Launch(argv=argv, env=env, cwd=str(job.workspace), stdin=job.prompt)

    def handle_line(self, line: str, emit: Emit) -> None:
        line = line.strip()
        if not line.startswith("{"):
            return
        try:
            event = json.loads(line)
        except ValueError:
            return
        kind = event.get("type")
        if kind == "message_end":
            message = event.get("message") or {}
            if message.get("role") != "assistant":
                return
            texts, thoughts = [], []
            for block in message.get("content") or []:
                if block.get("type") == "text":
                    texts.append(block.get("text") or "")
                elif block.get("type") == "thinking":
                    thoughts.append(block.get("thinking") or block.get("text") or "")
            if thoughts:
                emit("reasoning", text="\n".join(thoughts))
            text = "".join(texts)
            if text.strip():
                self._final = text
                emit("model_message", text=text, stop_reason=message.get("stopReason"))
            if message.get("stopReason") in ("error", "aborted"):
                self._error = str(message.get("errorMessage") or message.get("stopReason"))
                emit("error", where="pi_message", message=self._error)
            usage = message.get("usage") or {}
            for src, dst in TOKEN_KEYS.items():
                if isinstance(usage.get(src), (int, float)):
                    self._usage[dst] = self._usage.get(dst, 0) + int(usage[src])
            if message.get("model"):
                self._model_reported = str(message.get("model"))
        elif kind == "tool_execution_end":
            name, foreign = canonical_tool(event.get("toolName") or "")
            emit("native_tool_call", name=name, call_id=event.get("toolCallId"),
                 status="failed" if event.get("isError") else "completed", foreign=foreign)
        elif kind == "tool_execution_start":
            name, foreign = canonical_tool(event.get("toolName") or "")
            if foreign:
                emit("native_tool_call", name=name, arguments=event.get("args"), call_id=event.get("toolCallId"),
                     status="started", foreign=True)
        elif kind == "agent_settled":
            self._settled = True
            if self._usage:
                emit("usage", **self._usage)
        elif kind == "compaction_start":
            emit("error", where="pi_compaction", message=f"context compaction started ({event.get('reason')})")

    def result(self) -> AdapterResult:
        if self._error:
            return AdapterResult(final_text=self._final or "", error=self._error, error_type="provider_error",
                                 usage=self._usage, model_reported=self._model_reported)
        if not self._settled and self._final is None:
            return AdapterResult(error="pi ended without an assistant message", error_type="harness_error",
                                 usage=self._usage)
        return AdapterResult(final_text=self._final or "", usage=self._usage, model_reported=self._model_reported)

    def versions(self) -> dict:
        try:
            out = subprocess.run([str(PI_BINARY), "--version"], capture_output=True, text=True, timeout=30,
                                 env={**config.base_env(), "PI_OFFLINE": "1"})
            return {"pi": (out.stdout or out.stderr).strip().splitlines()[-1]}
        except (OSError, subprocess.TimeoutExpired, IndexError):
            return {"pi": None}
