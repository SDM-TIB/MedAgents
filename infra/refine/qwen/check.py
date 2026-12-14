"""Check the real SDK's streaming tools and return of an unseen synthetic image."""

from pathlib import Path
from typing import ClassVar

from PIL import Image, ImageDraw

from agent.harness import config
from eval.core import SEED, require
from infra import record
from infra.refine.qwen import native, session


def main():
    from qwen_agent.llm.schema import ContentItem
    from qwen_agent.tools.base import BaseTool

    model = config.load_model("qwen4")
    inputs = session.attach(model)
    prompt = (
        "Use the fetch_sheet tool with sheet number 7. Check the image that the tool returns. "
        "Reply with just the lower-case English word for the color of the circle in that image."
    )
    with record.run(
        "refine-native-probe",
        [*inputs, Path(__file__), Path(native.__file__)],
        {"scope": "synthetic", "prompt": prompt},
        {"model": model},
    ) as folder:
        path = folder / "shape.png"
        img = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(img).ellipse((64, 64, 448, 448), fill="blue")
        img.save(path)
        captured = []

        class Fetch(BaseTool):
            name = "fetch_sheet"
            description = "Read the sheet with the requested number as an image."
            parameters: ClassVar[dict] = {
                "type": "object",
                "properties": {"sheet": {"type": "integer"}},
                "required": ["sheet"],
            }

            def call(self, params, **kwargs):
                args = self._verify_json_format_args(params)
                captured.append(args)
                return [ContentItem(text="Requested sheet"), ContentItem(image=str(path))]

        request = {
            "system_suffix": "",
            "prompt": prompt,
            "images": [],
            "model": model["model_id"],
            "base_url": model["endpoint"]["base_url"],
            "seed": SEED,
            **model["qwen_agent"],
        }
        answer = native.run(request, [Fetch()])
        record.write(folder / "observed.json", {"calls": captured, "response": answer})
        require(
            captured == [{"sheet": 7}] and answer.strip().lower().strip(".") == "blue", "Round trip failed"
        )
        print("Native tool and image round trip verified", flush=True)


if __name__ == "__main__":
    main()
