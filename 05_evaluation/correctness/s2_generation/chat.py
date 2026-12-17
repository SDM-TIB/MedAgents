"""Optional Chat Completions transport. Runs in the Step 3 time-limited child."""

import base64
import json
import sys
from pathlib import Path

from core.llm import ChatClient
from step3.s3_agent_loop.tools.client import ToolClient
from step3.s4_native_harness.adapters.qwen import QwenAgentAdapter
from step3.s4_native_harness.adapters.qwen_runner import emit


class ChatAdapter(QwenAgentAdapter):
    """Reuse the child envelope and event format, without starting Qwen-Agent."""

    def launch(self, job):
        launch = super().launch(job)
        launch.argv[-1] = "step5.s2_generation.chat"
        launch.stdin = json.dumps(dict(json.loads(launch.stdin), effort=job.model.get("reasoning_effort")))
        return launch


def image(path):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


def converse(request, client, service):
    tools = [
        {"type": "function", "function": t} for t in service.list_tools() if t["name"] in request["tools"]
    ]
    messages = [
        {"role": "system", "content": "You are a helpful assistant.\n\n" + request["system_suffix"]},
        {
            "role": "user",
            "content": [{"type": "text", "text": request["prompt"]}, *map(image, request["images"])],
        },
    ]
    while True:
        reply = client.complete(messages, tools=tools)
        msg = reply["message"]
        messages.append(msg)
        emit({"type": "assistant", "text": msg.get("content")})
        if not msg.get("tool_calls"):
            emit({"type": "done", "final_text": msg.get("content")})
            return
        # Complete every outstanding tool call before sending multimodal follow-ups.
        attachments = []
        for call in msg["tool_calls"]:
            fn = call["function"]
            emit({"type": "assistant", "function_call": fn})
            result = service.call(fn["name"], json.loads(fn["arguments"]))["content"]
            text = "\n".join(p["text"] for p in result if p["type"] == "text")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
            for part in result:
                if part["type"] == "image":
                    attachments.extend(
                        [{"type": "text", "text": "Image for " + call["id"]}, image(part["path"])]
                    )
        if attachments:
            messages.append({"role": "user", "content": attachments})


if __name__ == "__main__":
    req = json.load(sys.stdin)
    service = ToolClient(req["socket"], client="chat")
    try:
        client = ChatClient(
            req["model"], endpoint=req["base_url"], key_env=req["api_key_env"], effort=req["effort"]
        )
        converse(req, client, service)
    except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
        emit({"type": "error", "message": type(exc).__name__})
    finally:
        service.close()
