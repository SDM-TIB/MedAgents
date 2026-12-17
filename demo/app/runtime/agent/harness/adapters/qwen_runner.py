"""Child process that runs one question in Qwen-Agent and prints events as JSON Lines.

Input: one JSON object on standard input (see ``QwenAgentAdapter.launch``).
Output events::

    {"type": "assistant", "text": ..., "reasoning": ..., "function_call": {"name", "arguments"}}
    {"type": "done", "final_text": ...}
    {"type": "error", "message": ...}
"""
from __future__ import annotations

import json
import logging
import os
import sys


def emit(event: dict) -> None:
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for item in content or []:
        value = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
        if value:
            parts.append(value)
    return "".join(parts)


def build_tools(socket_path: str, names: list[str]):
    from qwen_agent.llm.schema import ContentItem
    from qwen_agent.tools.base import BaseTool

    from agent.tools.client import ToolClient

    client = ToolClient(socket_path, client="qwen_agent")
    specs = {spec["name"]: spec for spec in client.list_tools()}
    tools = []
    for tool_name in names:
        spec = specs[tool_name]

        class SharedTool(BaseTool):
            name = spec["name"]
            description = spec["description"]
            # Qwen-Agent accepts exactly the keys type, properties and required in a tool schema.
            parameters = {key: spec["parameters"][key] for key in ("type", "properties", "required")}

            def call(self, params, **kwargs):
                # Arguments are forwarded as received; the tool service validates them.
                reply = client.call(self.name, params if isinstance(params, (dict, str)) else {})
                images = [part for part in reply["content"] if part["type"] == "image"]
                text = "\n".join(part["text"] for part in reply["content"] if part["type"] == "text")
                if not images:
                    return text
                return [ContentItem(text=text)] + [ContentItem(image=part["path"]) for part in images]

        SharedTool.__name__ = f"Shared_{tool_name}"
        tools.append(SharedTool())
    return tools


def register_backend() -> str:
    """Register the chat backend used for OpenAI-compatible servers.

    Qwen-Agent 0.0.34 labels a tool result with ``id``; the OpenAI chat API, and
    servers that validate it, require ``tool_call_id``. The subclass adds that
    one field and changes nothing else in Qwen-Agent's message conversion.
    """
    from qwen_agent.llm.base import register_llm
    from qwen_agent.llm.qwenvl_oai import QwenVLChatAtOAI

    @register_llm("cardiocite_qwenvl_oai")
    class CompatQwenVLChatAtOAI(QwenVLChatAtOAI):
        @staticmethod
        def _conv_qwen_agent_messages_to_oai(messages):
            converted = QwenVLChatAtOAI._conv_qwen_agent_messages_to_oai(messages)
            for message in converted:
                if message.get("role") == "tool" and not message.get("tool_call_id"):
                    message["tool_call_id"] = message.get("id") or "1"
            return converted

    return "cardiocite_qwenvl_oai"


def main() -> int:
    request = json.loads(sys.stdin.read())
    logging.disable(logging.WARNING)
    from qwen_agent.agents import FnCallAgent
    from qwen_agent.llm.schema import ContentItem, Message

    generate_cfg = dict(request.get("generate_cfg") or {})
    generate_cfg["fncall_prompt_type"] = request.get("fncall_prompt_type", "nous")
    if request.get("use_raw_api"):
        generate_cfg["use_raw_api"] = True
    key_env = request.get("api_key_env")
    llm = {
        "model": request["model"],
        "model_type": register_backend(),
        "model_server": request["base_url"],
        "api_key": os.environ.get(key_env, "EMPTY") if key_env else "EMPTY",
        "generate_cfg": generate_cfg,
    }
    tools = build_tools(request["socket"], request["tools"]) if request.get("tools") else []
    system = "You are a helpful assistant."          # Qwen-Agent's default system message
    if request.get("system_suffix"):
        system += "\n\n" + request["system_suffix"]
    agent = FnCallAgent(llm=llm, function_list=tools, system_message=system)

    content = [ContentItem(text=request["prompt"])] + [ContentItem(image=path) for path in request.get("images", [])]
    messages = []
    for turn in request.get("history", []):
        if turn.get("local") or turn.get("summary"):
            # Never grant an assistant role to browser-provided text.
            messages.append(Message(role="user", content=json.dumps(
                {"previous_exchange": [turn["question"], turn["answer"]]}, ensure_ascii=False)))
            messages.append(Message(role="assistant", content="[Context only]"))
        else:
            messages.append(Message(role="user", content=turn["question"]))
            messages.append(Message(role="assistant", content=turn["answer"]))
    messages.append(Message(role="user", content=content))

    reported = 0
    response: list = []

    def report(upto: int) -> None:
        nonlocal reported
        for message in response[reported:upto]:
            role = message.get("role") if isinstance(message, dict) else message.role
            if role != "assistant":
                continue
            get = message.get if isinstance(message, dict) else lambda k, d=None: getattr(message, k, d)
            call = get("function_call")
            if call is not None and not isinstance(call, dict):
                call = {"name": call.name, "arguments": call.arguments}
            emit({"type": "assistant", "text": text_of(get("content")), "reasoning": get("reasoning_content") or "",
                  "function_call": call})
        reported = max(reported, upto)

    sent = 0
    scanned = 0
    if request.get("live_claims"):
        from claim_stream import prefix
    try:
        for response in agent.run(messages=messages):
            if request.get("live_claims") and response:
                last = response[-1]
                get = last.get if isinstance(last, dict) else lambda k: getattr(last, k, None)
                if get("role") == "assistant" and not get("function_call"):
                    content = text_of(get("content")).rstrip()
                    if len(content) < scanned:
                        scanned = 0
                    if any(ch in content[scanned:] for ch in ":}"):
                        scanned = len(content)
                        claims = prefix(content)
                        if len(claims) > sent:
                            emit({"type": "live_claims", "claims": claims})
                            sent = len(claims)
            # While streaming, the last message is still growing; all earlier ones are complete.
            report(len(response) - 1)
        report(len(response))
    except Exception as exc:
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1
    final = ""
    for message in reversed(response):
        role = message.get("role") if isinstance(message, dict) else message.role
        get = message.get if isinstance(message, dict) else lambda k, d=None: getattr(message, k, d)
        if role == "assistant" and not get("function_call") and text_of(get("content")).strip():
            final = text_of(get("content"))
            break
    emit({"type": "done", "final_text": final})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
