"""Optional synthetic streaming image/tool round-trip. No benchmark material."""

import base64
import io
import json
from urllib.parse import urlsplit

import requests

from infra import record

TOOL = {
    "type": "function",
    "function": {
        "name": "record_color",
        "description": "Record the observed color of the square in the image.",
        "parameters": {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red", "blue", "green"]}},
            "required": ["color"],
            "additionalProperties": False,
        },
    },
}


def _request(model):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (384, 384), "white")
    ImageDraw.Draw(image).rectangle((48, 48, 335, 335), fill="red")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": uri}},
                    {
                        "type": "text",
                        "text": "Call record_color once for the square in the image. "
                        "After the tool replies, respond with only the receipt code it returns.",
                    },
                ],
            }
        ],
        "tools": [TOOL],
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 128,
        "stream": True,
    }


def _stream(response, out, model):
    tool_id = name = arguments = answer = ""
    for line in response.iter_lines():
        if line == b"data: [DONE]":
            return tool_id, name, arguments, answer
        if not line.startswith(b"data: "):
            continue
        chunk = json.loads(line[6:])
        if chunk.get("model") != model or "error" in chunk:
            raise RuntimeError("Unexpected model or stream error")
        for choice in chunk["choices"]:
            delta = choice.get("delta") or {}
            answer += delta.get("content") or ""
            calls = delta.get("tool_calls") or []
            for item in calls:
                if item["index"] != 0:
                    raise RuntimeError("Multiple tool calls during the single-call probe")
                tool_id += item.get("id") or ""
                function = item.get("function") or {}
                name += function.get("name") or ""
                arguments += function.get("arguments") or ""
            event = {
                "id": chunk["id"],
                "model": model,
                "finish_reason": choice.get("finish_reason"),
                "content": delta.get("content"),
                "tool_calls": calls,
            }
            out.write(json.dumps(event) + "\n")
    raise RuntimeError("Incomplete event stream")


def probe(server, *, timeout):
    url = urlsplit(server.url)
    if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port or url.path != "/v1":
        raise ValueError("The synthetic probe requires a private LFM tunnel")
    folder = server.run_dir / "probe"
    folder.mkdir(mode=0o700, exist_ok=False)
    payload = _request(server.model_id)
    with requests.Session() as session:
        session.trust_env = False
        for turn in (1, 2):
            record.write(folder / f"request-{turn}.json", payload)
            with session.post(
                server.url + "/chat/completions",
                json=payload,
                stream=True,
                timeout=(5, timeout),
                allow_redirects=False,
            ) as response:
                response.raise_for_status()
                with (folder / f"stream-{turn}.jsonl").open("x") as out:
                    call_id, name, args, answer = _stream(response, out, server.model_id)
            if turn == 1:
                if not call_id or name != "record_color" or json.loads(args) != {"color": "red"}:
                    raise RuntimeError("Incorrect image/tool response in the LFM probe")
                payload["messages"].extend(
                    [
                        {
                            "role": "assistant",
                            "content": answer,
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "id": call_id,
                                    "function": {"name": name, "arguments": args},
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": call_id, "content": '{"receipt":"CC739"}'},
                    ]
                )
            elif call_id or name or args or answer.strip() != "CC739":
                raise RuntimeError("Incorrect LFM tool-result round-trip")
    result = {"model": server.model_id, "tool": "record_color", "color": "red", "receipt": answer.strip()}
    record.write(folder / "verified.json", result)
    return result
