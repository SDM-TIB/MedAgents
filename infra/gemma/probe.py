"""Independent synthetic two-image check of the P5 JSON schema transport."""

import base64
import io
import json

import requests

from infra import record


def _image(color, fmt):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (384, 384), "white")
    ImageDraw.Draw(image).rectangle((48, 48, 335, 335), fill=color)
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, lossless=True)
    uri = f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": uri}}


def _request(model, seed):
    color = {"type": "string", "enum": ["green", "blue", "red"]}
    schema = {
        "type": "object",
        "properties": {"first": color, "second": color},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    return {
        "model": model,
        "temperature": 0,
        "seed": seed,
        "max_tokens": 128,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "include_reasoning": False,
        "messages": [
            {"role": "system", "content": "Report only the observed colors in the specified JSON object."},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Each image shows a square. Set first to the first square's color "
                        "and second to the second square's color. Use blue, green or red.",
                    },
                    _image("red", "PNG"),
                    _image("blue", "WEBP"),
                ],
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "assessment", "strict": True, "schema": schema},
        },
    }


def probe(server, *, timeout):
    folder = server.run_dir / "probe"
    folder.mkdir(mode=0o700, exist_ok=False)
    payload = _request(server.model_id, server.seed)
    record.write(folder / "request.json", payload)
    with requests.Session() as session:
        session.trust_env = False
        try:
            response = session.post(
                server.url + "/chat/completions",
                headers=server._headers(),
                json=payload,
                timeout=(5, timeout),
                allow_redirects=False,
            )
        except requests.RequestException:
            raise RuntimeError("Synthetic judge request failed") from None
        if response.status_code != 200:
            raise RuntimeError(f"Synthetic judge HTTP status {response.status_code}")
        result = response.json()
    if result.get("model") != server.model_id or len(result.get("choices", [])) != 1:
        raise RuntimeError("Unexpected response model or cardinality")
    choice = result["choices"][0]
    answer = json.loads(choice["message"]["content"])
    if choice.get("finish_reason") != "stop" or answer != {"first": "red", "second": "blue"}:
        raise RuntimeError("Judge image order or schema probe failed")
    summary = {"synthetic": True, "model": server.model_id, "answer": answer, "finish_reason": "stop"}
    record.write(folder / "verified.json", summary)
    return summary
