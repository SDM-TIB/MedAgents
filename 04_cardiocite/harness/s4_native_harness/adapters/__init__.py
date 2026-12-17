"""Native harness adapters.

Each adapter starts one model in the harness it was built for and translates
that harness's own event stream into the unified trace. Adapters add no agent
logic: the loop, tool calling and context handling are the harness's own.

==========  ===========================  =====================================
harness     runtime                      tools reach the model through
==========  ===========================  =====================================
codex_cli   installed ``codex`` binary   MCP server ``cardiocite`` (stdio)
codex_sdk   ``@openai/codex-sdk``        MCP server ``cardiocite`` (stdio)
pi          ``pi`` coding agent          MCP server ``cardiocite`` (stdio, direct exposure)
qwen_agent  ``qwen_agent`` (Python)      native ``BaseTool`` classes
==========  ===========================  =====================================

The harnesses' own file, shell, web and image tools are switched off in every
case, so that a model can only act through the three shared tools.
"""
from __future__ import annotations

from step3.s4_native_harness.adapters.base import Adapter, AdapterResult, Job, Launch


def get_adapter(harness: str) -> Adapter:
    if harness == "codex_cli":
        from step3.s4_native_harness.adapters.codex import CodexCliAdapter
        return CodexCliAdapter()
    if harness == "codex_sdk":
        from step3.s4_native_harness.adapters.codex import CodexSdkAdapter
        return CodexSdkAdapter()
    if harness == "pi":
        from step3.s4_native_harness.adapters.pi import PiAdapter
        return PiAdapter()
    if harness == "qwen_agent":
        from step3.s4_native_harness.adapters.qwen import QwenAgentAdapter
        return QwenAgentAdapter()
    raise ValueError(f"unknown harness: {harness}")


__all__ = ["Adapter", "AdapterResult", "Job", "Launch", "get_adapter"]
