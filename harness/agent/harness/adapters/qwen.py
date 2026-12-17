"""Qwen-Agent harness for Qwen4-35B-A3B.

The agent runs in a child process (``qwen_runner.py``) so that the wall-clock
limit can stop it and so that the provider key lives only in that process.
The runner uses Qwen-Agent's own function-calling agent and tool-call template
and registers the three shared tools as native ``BaseTool`` classes; images
come back from a tool as native ``ContentItem(image=...)`` results.

Qwen-Agent has no Agent Skills mechanism. The adapter therefore adds the
catalogue of staged skills (name, description, file location) to the system
message, which is the integration the Agent Skills specification describes
for clients; the model loads a skill by reading its file with the bash tool,
exactly as in the other harnesses.
"""
from __future__ import annotations

import json
import sys
from importlib import metadata

from .. import config, skills as skills_mod
from .base import Adapter, AdapterResult, Emit, Job, Launch, canonical_tool


class QwenAgentAdapter(Adapter):
    name = "qwen_agent"

    def __init__(self) -> None:
        self._final: str | None = None
        self._error: str | None = None
        self._done = False
        self._usage: dict = {}

    def launch(self, job: Job) -> Launch:
        model = job.model
        ep = config.endpoint(model, job.state_dir)
        key_env = ep.get("api_key_env")
        key = config.secret(key_env) if key_env else None
        if key_env and not key and "openrouter" in ep.get("base_url", ""):
            raise RuntimeError(f"credential {key_env} is not available for model {model['name']}")
        qa = model.get("qwen_agent") or {}
        request = {
            "model": ep.get("model_id", model["model_id"]),
            "base_url": ep["base_url"],
            "api_key_env": key_env if key else None,
            "generate_cfg": dict(qa.get("generate_cfg") or {}),
            "fncall_prompt_type": qa.get("fncall_prompt_type", "nous"),
            "use_raw_api": bool(qa.get("use_raw_api", False)),
            "vision": bool(model.get("vision", True)),
            "socket": job.socket_path,
            "tools": list(job.tools),
            "prompt": job.prompt,
            "images": [image.path for image in job.images],
            "system_suffix": skills_mod.catalogue_xml(job.skills),
            "seed": job.seed,
        }
        env = config.base_env()
        env["PYTHONPATH"] = str(config.REPO_ROOT)
        env["PYTHONUNBUFFERED"] = "1"
        # Qwen-Agent stops an agent after 20 model calls by default. The harness has no step limit,
        # so the built-in limit is lifted; the wall-clock limit of the loop is the only cut-off.
        env["QWEN_AGENT_MAX_LLM_CALL_PER_RUN"] = "1000000"
        env["QWEN_AGENT_DEFAULT_WORKSPACE"] = str(job.state_dir / "qwen-agent")
        if key:
            env[key_env] = key
        return Launch(argv=[sys.executable, "-m", "agent.harness.adapters.qwen_runner"], env=env,
                      cwd=str(job.workspace), stdin=json.dumps(request))

    def handle_line(self, line: str, emit: Emit) -> None:
        line = line.strip()
        if not line.startswith("{"):
            return
        try:
            event = json.loads(line)
        except ValueError:
            return
        kind = event.get("type")
        if kind == "live_claims" and hasattr(self, "publish"):
            self.publish(event["claims"])
        elif kind == "assistant":
            if event.get("reasoning"):
                emit("reasoning", text=event["reasoning"])
            if (event.get("text") or "").strip():
                emit("model_message", text=event["text"])
            call = event.get("function_call")
            if call:
                name, foreign = canonical_tool(call.get("name") or "")
                emit("native_tool_call", name=name, arguments=call.get("arguments"), status="requested",
                     foreign=foreign)
        elif kind == "done":
            self._done = True
            self._final = event.get("final_text") or ""
        elif kind == "error":
            self._error = str(event.get("message"))
            emit("error", where="qwen_agent", message=self._error)

    def result(self) -> AdapterResult:
        if self._error:
            return AdapterResult(final_text=self._final or "", error=self._error, error_type="provider_error")
        if not self._done:
            return AdapterResult(error="qwen-agent ended without a final message", error_type="harness_error")
        return AdapterResult(final_text=self._final or "")

    def versions(self) -> dict:
        try:
            return {"qwen_agent": metadata.version("qwen-agent")}
        except metadata.PackageNotFoundError:
            return {"qwen_agent": None}
