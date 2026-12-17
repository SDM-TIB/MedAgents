"""Local GPU inference engines for the three pinned OCR readers (Chandra, MinerU, PaddleOCR-VL).

Model repositories and commit revisions are loaded from step1/models.json.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import time
from pathlib import Path

from PIL import Image


def load_ocr_models(path: Path | None = None) -> dict[str, dict[str, str]]:
    """Read pinned OCR model repos and revisions from step1/models.json."""
    target = path or (Path(__file__).resolve().parents[2] / "models.json")
    data = json.loads(target.read_text(encoding="utf-8"))
    return data["ocr_readers"] if "ocr_readers" in data else data


def download_model(name: str, models: dict[str, dict[str, str]]) -> str:
    """Download the pinned Hugging Face snapshot for one OCR model."""
    from huggingface_hub import snapshot_download

    spec = models[name]
    repo = spec["repo"] if isinstance(spec, dict) else spec[0]
    revision = spec["revision"] if isinstance(spec, dict) else spec[1]
    return snapshot_download(
        repo_id=repo,
        revision=revision,
        allow_patterns=["*.json", "*.model", "*.jinja", "*.safetensors", "*.txt"],
    )


def build_engine(name: str, models: dict[str, dict[str, str]]):
    """Instantiate one local vLLM OCR reader for batched page inference."""
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    model_dir = download_model(name, models)
    opts = dict(
        model=model_dir,
        dtype="bfloat16",
        seed=20261213,
        max_num_seqs=72,
        limit_mm_per_prompt={"image": 1, "video": 0},
        gpu_memory_utilization=0.84,
        max_model_len=18000 if name == "chandra" else 8192 if name == "miner" else 12288,
        max_num_batched_tokens=12288,
        disable_log_stats=True,
    )

    if name == "miner":
        from mineru_vl_utils import MinerUClient, MinerULogitsProcessor

        llm = LLM(**opts, logits_processors=[MinerULogitsProcessor])
        client = MinerUClient(
            backend="vllm-engine", vllm_llm=llm, image_analysis=True, use_tqdm=False, batch_size=256
        )
        return client.batch_two_step_extract

    processor = AutoProcessor.from_pretrained(model_dir)
    llm = LLM(**opts)

    def generate(images, prompts):
        jobs = []
        for im, prompt in zip(images, prompts, strict=True):
            rendered = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            jobs.append({"prompt": rendered, "multi_modal_data": {"image": im}})
        sampling = SamplingParams(temperature=0, max_tokens=12384 if name == "chandra" else 6144, seed=20261213)
        results = llm.generate(jobs, sampling, use_tqdm=False)
        return [{"text": r.outputs[0].text, "finish": r.outputs[0].finish_reason} for r in results]

    if name == "chandra":
        from chandra.model.util import scale_to_fit
        from chandra.prompts import OCR_LAYOUT_PROMPT

        return lambda images: generate([scale_to_fit(im) for im in images], [OCR_LAYOUT_PROMPT] * len(images))

    # PaddleOCR-VL-1.6 with PP-DocLayoutV3 region detection
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    layout_dir = download_model("layout", models)
    detector = AutoModelForObjectDetection.from_pretrained(layout_dir).cuda().eval()
    image_processor = AutoImageProcessor.from_pretrained(layout_dir)

    def extract_paddle(images):
        pages, crops, prompts, targets = [], [], [], []
        for start in range(0, len(images), 6):
            batch = images[start : start + 6]
            with torch.inference_mode():
                out = detector(**image_processor(images=batch, return_tensors="pt").to("cuda"))
                boxes = image_processor.post_process_object_detection(
                    out, target_sizes=[im.size[::-1] for im in batch], threshold=0.45
                )
            for im, pred in zip(batch, boxes, strict=True):
                page_blocks = []
                pages.append(page_blocks)
                for label, box, score in zip(
                    pred["labels"].tolist(), pred["boxes"].tolist(), pred["scores"].tolist(), strict=True
                ):
                    kind = detector.config.id2label[label]
                    x, y, u, v = [max(0, min(round(k), cap)) for k, cap in zip(box, im.size * 2)]
                    if u <= x or v <= y:
                        continue
                    page_blocks.append({"type": kind, "box": [x, y, u, v], "score": round(score, 5)})
                if not page_blocks:
                    page_blocks.append({"type": "whole_page_fallback", "box": [0, 0, *im.size]})
                for block in page_blocks:
                    kind = block["type"]
                    if kind in {"image", "figure", "header_image", "footer_image"}:
                        continue
                    patch = im.crop(block["box"])
                    if min(patch.size) < 4:
                        continue
                    if min(patch.size) < 32:
                        patch = patch.resize(tuple(round(i * 32 / min(patch.size)) for i in patch.size))
                    prompt = {
                        "table": "Table Recognition:",
                        "display_formula": "Formula Recognition:",
                        "formula": "Formula Recognition:",
                        "chart": "Chart Recognition:",
                        "seal": "Seal Recognition:",
                    }.get(kind, "OCR:")
                    crops.append(patch)
                    prompts.append(prompt)
                    targets.append(block)
        for start in range(0, len(targets), 192):
            preds = generate(crops[start : start + 192], prompts[start : start + 192])
            for block, pred in zip(targets[start : start + 192], preds, strict=True):
                block.update(pred)
        return pages

    return extract_paddle


def main(reader: str, images_dir: Path | None = None, models_path: Path | None = None) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required to run OCR readers.")
    print("OCR device:", torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)

    models = load_ocr_models(models_path)
    paths = sorted((images_dir or Path("images")).glob("*.webp"))
    if not paths:
        raise FileNotFoundError("No .webp page images found.")

    predict = build_engine(reader, models)
    batch_sizes = {"miner": 24, "paddle": 24, "chandra": 128}
    n = 0
    while n < len(paths):
        size = 4 if n == 0 else batch_sizes[reader]
        batch = paths[n : n + size]
        for p in batch:
            if hashlib.sha256(p.read_bytes()).hexdigest() != p.stem:
                raise ValueError(f"Image hash mismatch: {p.name}")
        images = [Image.open(p).convert("RGB") for p in batch]
        t0 = time.monotonic()
        results = predict(images)
        for p, im, result in zip(batch, images, results, strict=True):
            row = {"model": reader, "image_sha256": p.stem, "size": list(im.size), "result": result}
            print("OCR_ROW " + base64.b64encode(json.dumps(row, ensure_ascii=False).encode()).decode(), flush=True)
        n += len(batch)
        print("OCR batch", reader, n, len(paths), round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    reader_arg = sys.argv[1]
    models_arg = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    main(reader_arg, models_path=models_arg)
