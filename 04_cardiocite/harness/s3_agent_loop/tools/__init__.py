"""The three shared tools of the CardioCite agent: search_corpus, read_page, bash.

One implementation serves every harness. The tools run inside the tool service
of the harness loop (:mod:`step3.s3_agent_loop.tools.service`); harnesses reach it through
thin front ends that add no behaviour of their own:

* :mod:`step3.s3_agent_loop.tools.mcp_server`   stdio MCP server (Codex, Pi)
* :mod:`step3.s4_native_harness.adapters.qwen_runner`   native Qwen-Agent tool classes
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SERVER_NAME = "cardiocite"
TOOL_NAMES = ("search_corpus", "read_page", "bash")


@dataclass
class ToolResult:
    text: str
    images: list = field(default_factory=list)      # list[step3.s3_agent_loop.images.Delivered]
    status: str = "ok"                              # ok | error | refused
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def is_error(self) -> bool:
        return self.status != "ok"
