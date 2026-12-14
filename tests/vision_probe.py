"""Finite provider compatibility check using only synthetic text and a synthetic image."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infra.record import run
from infra.vision import Client, model_info, obj, picture, text
from PIL import Image, ImageDraw


def probe():
    model = "qwen/qwen4-35b-a3b"
    client = Client(model)
    with run(
        "vision-probe", [__file__, "infra/vision.py"], {"temperature": 0}, {model: model_info(model)}
    ) as r:
        page = Image.new("RGB", (460, 215), "white")
        ImageDraw.Draw(page).text((40, 90), "Sample 289", fill="black", font_size=44)
        data = [
            text(
                "Reply with a JSON object with key sample whose value is the exact text printed in the image. No other keys."
            ),
            picture(page),
        ]
        res = client.call(
            r,
            "probe",
            [{"role": "user", "content": data}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "crop",
                        "description": "Optional zoom.",
                        "parameters": {
                            "type": "object",
                            "properties": {"box": {"type": "array", "items": {"type": "integer"}}},
                            "required": ["box"],
                        },
                    },
                }
            ],
            max_tokens=260,
        )
        print(obj(res["message"]["content"]) == {"sample": "Sample 289"})


if __name__ == "__main__":
    probe()
