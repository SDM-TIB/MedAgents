"""Codex harness: GPT-6.3 Astra through the installed CLI, Inkling 2 Mini through the Codex SDK.

Both use the same ``codex`` binary and therefore the same agent loop and the
same JSONL event stream; only authentication and model provider differ.

``codex_cli`` (Astra)
    ``/usr/bin/codex exec --json`` with the existing ChatGPT login in
    ``$CODEX_HOME``. No API key is read, set or passed. ``--ignore-user-config``
    keeps the user's personal configuration (MCP servers, model, sandbox mode)
    out of the run; ``--ephemeral`` leaves no session files behind. Skills
    installed in the user's Codex home are disabled one by one.

``codex_sdk`` (Inkling)
    ``@openai/codex-sdk`` driven by ``codex_sdk_runner.mjs``, with an empty
    private ``CODEX_HOME`` and an OpenAI-compatible provider whose key is taken
    from the environment variable named in the model file.

Common settings: sandbox ``read-only``, approvals ``never``, web search off,
no project instructions, and every built-in tool feature disabled, so the only
tools are those of the ``cardiocite`` MCP server.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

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

WORKSPACE_MARKER = ".cardiocite-workspace"

# Built-in capabilities that would give a model a way around the shared tools.
DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "view_image", "apps", "plugins", "memories", "image_generation", "goals",
    "multi_agent", "multi_agent_v2", "browser_use", "browser_use_external", "computer_use", "sleep_tool",
    "tool_suggest", "skill_mcp_dependency_install", "shell_snapshot",
)


def toml(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(toml(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k} = {toml(v)}" for k, v in value.items()) + "}"
    raise TypeError(f"cannot express {type(value).__name__} as TOML")


def common_overrides(job: Job, extra_disabled_skills: list[str] = ()) -> list[str]:
    """``key=value`` configuration overrides shared by both Codex adapters."""
    model = job.model
    pairs: list[tuple[str, object]] = [
        ("approval_policy", "never"),
        ("web_search", "disabled"),
        ("project_doc_max_bytes", 0),
        ("project_root_markers", [WORKSPACE_MARKER]),
        ("hide_agent_reasoning", True),
        # Skills: only those staged in the workspace, listed with name and description as the
        # Agent Skills format intends (this Codex version lists names only by default and ships
        # its own system skills).
        ("skills.bundled.enabled", False),
        ("features.omit_skill_descriptions", False),
    ]
    if model.get("reasoning_effort"):
        pairs.append(("model_reasoning_effort", model["reasoning_effort"]))
    for feature in DISABLED_FEATURES:
        pairs.append((f"features.{feature}", False))
    for key, value in (model.get("codex_config") or {}).items():
        pairs.append((key, value))
    if job.tools:
        command, args = mcp_command(job)
        prefix = f"mcp_servers.{SERVER_NAME}"
        pairs += [
            (f"{prefix}.command", command),
            (f"{prefix}.args", args),
            (f"{prefix}.startup_timeout_sec", 60),
            (f"{prefix}.tool_timeout_sec", tool_timeout_s(job.budget)),
            (f"{prefix}.enabled_tools", list(job.tools)),
            (f"{prefix}.default_tools_approval_mode", "approve"),
        ]
    if extra_disabled_skills:
        pairs.append(("skills.config", [{"path": p, "enabled": False} for p in extra_disabled_skills]))
    return [f"{key}={toml(value)}" for key, value in pairs]


def user_skill_paths(codex_home: Path) -> list[str]:
    """SKILL.md files installed in a Codex home; they must not reach a study run."""
    root = codex_home / "skills"
    if not root.is_dir():
        return []
    return sorted(str(p) for p in root.rglob("SKILL.md"))


class _CodexEvents(Adapter):
    """Parser of the ``codex exec --json`` event stream (identical for CLI and SDK)."""

    def __init__(self) -> None:
        self._messages: list[str] = []
        self._final: str | None = None
        self._error: str | None = None
        self._usage: dict = {}
        self._turn_completed = False

    def handle_line(self, line: str, emit: Emit) -> None:
        line = line.strip()
        if not line.startswith("{"):
            return
        try:
            event = json.loads(line)
        except ValueError:
            return
        kind = event.get("type")
        if kind == "runner.error":          # emitted by codex_sdk_runner.mjs
            self._error = str(event.get("message"))
            emit("error", where="codex_sdk_runner", message=self._error)
        elif kind in ("item.completed", "item.started"):
            item = event.get("item") or {}
            itype = item.get("type")
            if kind == "item.started":
                return
            if itype == "agent_message":
                text = item.get("text") or ""
                self._messages.append(text)
                if item.get("phase") in (None, "final_answer"):
                    self._final = text
                emit("model_message", text=text, phase=item.get("phase"))
            elif itype == "reasoning":
                emit("reasoning", text=item.get("text") or "")
            elif itype == "mcp_tool_call":
                name, foreign = canonical_tool(item.get("tool") or "")
                foreign = foreign or item.get("server") != SERVER_NAME
                emit("native_tool_call", name=name, arguments=item.get("arguments"), status=item.get("status"),
                     call_id=item.get("id"), server=item.get("server"), foreign=foreign,
                     error=(item.get("error") or {}).get("message"))
            elif itype in ("command_execution", "file_change", "web_search"):
                # Must not happen: the corresponding features are disabled.
                emit("native_tool_call", name=itype, arguments={k: v for k, v in item.items()
                                                                if k in ("command", "changes", "query")},
                     status=item.get("status"), call_id=item.get("id"), foreign=True)
            elif itype == "error":
                emit("error", where="codex_item", message=item.get("message"))
            elif itype not in ("todo_list", None):
                # Any other item (for example a sub-agent call) is a harness capability outside
                # the shared tools; it is recorded so that it cannot go unnoticed.
                emit("native_tool_call", name=str(itype), arguments={k: v for k, v in item.items()
                                                                     if k not in ("id", "type")},
                     status=item.get("status"), call_id=item.get("id"), foreign=True)
        elif kind == "turn.completed":
            self._turn_completed = True
            usage = event.get("usage") or {}
            self._usage = {k: v for k, v in usage.items() if isinstance(v, (int, float))}
            emit("usage", **self._usage)
        elif kind == "turn.failed":
            self._error = str((event.get("error") or {}).get("message"))
            emit("error", where="codex_turn", message=self._error)
        elif kind == "error":
            message = str(event.get("message"))
            # Codex reports transient reconnects as errors and then continues.
            if not self._turn_completed:
                self._error = message
            emit("error", where="codex_stream", message=message)

    def result(self) -> AdapterResult:
        final = self._final if self._final is not None else (self._messages[-1] if self._messages else "")
        if self._turn_completed:
            return AdapterResult(final_text=final, usage=self._usage)
        return AdapterResult(final_text=final, error=self._error or "codex ended without completing the turn",
                             error_type="provider_error" if self._error else "harness_error", usage=self._usage)


def _codex_version(binary: str) -> str | None:
    try:
        return subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


class CodexCliAdapter(_CodexEvents):
    name = "codex_cli"

    def launch(self, job: Job) -> Launch:
        model = job.model
        binary = model.get("codex_binary", "/usr/bin/codex")
        if not Path(binary).is_file():
            raise FileNotFoundError(f"codex binary not found: {binary}")
        (job.workspace / WORKSPACE_MARKER).touch()
        env = config.base_env()
        codex_home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
        if "CODEX_HOME" in os.environ:
            env["CODEX_HOME"] = os.environ["CODEX_HOME"]
        argv = [binary, "exec", "--json", "--ignore-user-config", "--ignore-rules", "--ephemeral",
                "--skip-git-repo-check", "--color", "never", "--sandbox", "read-only",
                "--cd", str(job.workspace), "--model", model["model_id"]]
        for override in common_overrides(job, user_skill_paths(codex_home)):
            argv += ["-c", override]
        for image in job.images:
            argv += ["--image", image.path]
        argv.append("-")  # prompt on standard input
        self._binary = binary
        return Launch(argv=argv, env=env, cwd=str(job.workspace), stdin=job.prompt)

    def versions(self) -> dict:
        return {"codex": _codex_version(getattr(self, "_binary", "/usr/bin/codex"))}


class CodexSdkAdapter(_CodexEvents):
    name = "codex_sdk"
    RUNNER = Path(__file__).with_name("codex_sdk_runner.mjs")

    def launch(self, job: Job) -> Launch:
        model = job.model
        ep = config.endpoint(model, job.state_dir)
        key_env = ep.get("api_key_env")
        key = config.secret(key_env) if key_env else None
        if key_env and not key:
            raise RuntimeError(f"credential {key_env} is not available for model {model['name']}")
        node = shutil.which("node")
        if not node:
            raise FileNotFoundError("node is not installed")
        binary = model.get("codex_binary", "/usr/bin/codex")
        (job.workspace / WORKSPACE_MARKER).touch()
        codex_home = job.state_dir / "codex-home"
        codex_home.mkdir(parents=True, exist_ok=True)
        provider = ep.get("provider", "endpoint")
        provider_cfg = {"name": provider, "base_url": ep["base_url"], "wire_api": ep.get("wire_api", "responses")}
        if key_env:
            provider_cfg["env_key"] = key_env
        overrides = common_overrides(job) + [
            f"model_provider={toml(provider)}",
            f"model_providers.{provider}={toml(provider_cfg)}",
        ]
        env = config.base_env()
        env["CODEX_HOME"] = str(codex_home)
        if key_env:
            env[key_env] = key
        request = {
            "nodeModules": str(config.NODE_MODULES),
            "codexPath": binary,
            "model": ep.get("model_id", model["model_id"]),
            "workingDirectory": str(job.workspace),
            "configOverrides": overrides,
            "prompt": job.prompt,
            "images": [image.path for image in job.images],
        }
        self._binary = binary
        return Launch(argv=[node, str(self.RUNNER)], env=env, cwd=str(job.workspace), stdin=json.dumps(request))

    def versions(self) -> dict:
        sdk = None
        try:
            sdk = json.loads((config.NODE_MODULES / "@openai" / "codex-sdk" / "package.json").read_text())["version"]
        except (OSError, ValueError, KeyError):
            pass
        return {"codex": _codex_version(getattr(self, "_binary", "/usr/bin/codex")), "codex_sdk": sdk}
