"""Qwen-Agent child for vLLM. Preserve tool calls split across server events."""

from __future__ import annotations

import json
import logging
import math
import sys
from contextlib import contextmanager
from urllib.parse import urlsplit

from agent.harness.adapters.qwen_runner import build_tools, emit, text_of
from infra.refine.qwen.worker import MODEL


def complete_fields(stream):
    """The first tool event may name the function before sending any argument bytes."""
    for chunk in stream:
        for choice in chunk.choices:
            for call in choice.delta.tool_calls or ():
                if call.function and call.function.name and call.function.arguments is None:
                    call.function.arguments = ""
        yield chunk


def backend(request):
    from qwen_agent.llm.qwenvl_oai import QwenVLChatAtOAI

    class VllmQwen(QwenVLChatAtOAI):
        def __init__(self, config):
            super().__init__(config)
            send = self._chat_complete_create

            def stream(*args, **kwargs):
                reply = send(*args, **kwargs)
                return complete_fields(reply) if kwargs.get("stream") else reply

            self._chat_complete_create = stream

        @staticmethod
        def _conv_qwen_agent_messages_to_oai(messages):
            converted = QwenVLChatAtOAI._conv_qwen_agent_messages_to_oai(messages)
            for message in converted:
                if message.get("role") == "tool":
                    message["tool_call_id"] = message.get("id") or "1"
            return converted

    url = urlsplit(request["base_url"])
    if (
        request["model"] != MODEL
        or not url.port
        or request["base_url"] != f"http://127.0.0.1:{url.port}/v1"
        or request.get("api_key_env")
        or not request["use_raw_api"]
    ):
        raise ValueError("Expected the private Qwen endpoint with native function calls")
    cfg = {
        **request["generate_cfg"],
        "fncall_prompt_type": request["fncall_prompt_type"],
        "use_raw_api": True,
        "seed": request["seed"],
    }
    return VllmQwen(
        {"model": MODEL, "model_server": request["base_url"], "api_key": "EMPTY", "generate_cfg": cfg}
    )


@contextmanager
def no_round_cap():
    """Let the harness wall clock bound the native loop in this one-question process."""
    from qwen_agent.agents import fncall_agent

    previous = fncall_agent.MAX_LLM_CALL_PER_RUN
    fncall_agent.MAX_LLM_CALL_PER_RUN = math.inf
    try:
        yield
    finally:
        fncall_agent.MAX_LLM_CALL_PER_RUN = previous


def run(request, tools):
    from qwen_agent.agents import FnCallAgent
    from qwen_agent.llm.schema import ContentItem, Message

    system = "You are a helpful assistant."
    if request["system_suffix"]:
        system += "\n\n" + request["system_suffix"]
    agent = FnCallAgent(llm=backend(request), function_list=tools, system_message=system)
    parts = [ContentItem(text=request["prompt"]), *(ContentItem(image=p) for p in request["images"])]
    with no_round_cap():
        response = agent.run_nonstream(messages=[Message(role="user", content=parts)])
    final = ""
    for msg in response:
        if msg.role != "assistant":
            continue
        call = msg.function_call.model_dump() if msg.function_call else None
        text = text_of(msg.content)
        emit({"type": "assistant", "text": text, "function_call": call})
        if not call and text.strip():
            final = text
    return final


def main():
    logging.disable(logging.WARNING)
    request = json.load(sys.stdin)
    try:
        tools = build_tools(request["socket"], request["tools"]) if request["tools"] else []
        final = run(request, tools)
    except Exception as exc:  # noqa: BLE001 - report SDK errors across the child process boundary
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1
    emit({"type": "done", "final_text": final})
    return 0


if __name__ == "__main__":
    sys.exit(main())
