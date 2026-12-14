"""Compare archived requests with an unpacked software distribution, with no inference.

Run under the clean distribution environment, with -I -B. No access to credentials
is needed. No model is loaded, no HTTP transport is instantiated. An instruction
match applies to the submitted payload only, not to provider-internal processing.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SOURCES = (BUILD / "astra-native-v1/sources").resolve()
EDIT = (BUILD / "astra-native-v1/publication").resolve()
RETAIN = (BUILD / "astra-native-v1/publication-v1.1").resolve()
CAPTION = (BUILD / "caption-edition/initial").resolve()


def verify(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


@lru_cache
def registry(folder):
    record = read(folder / "manifest.json")
    verify(record["run_id"] == folder.name, "run identity")
    return record


def artifact(folder, file):
    path = folder / file
    verify(sha(path) == registry(folder)["outputs_sha256"][file], f"artifact {file}")
    return path


def local(run):
    verify(re.fullmatch(r"[a-zA-Z0-9._-]{8,100}", run), "run name")
    return ROOT / "runs" / run


def same_request(folder, name, prompt, images):
    req = read(artifact(folder, name))
    verify(
        req["prompt"] == prompt and req["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest(),
        f"request text {name}",
    )
    verify(req["images"] == images, f"request images {name}")
    verify(req["model"] == "gpt-6.3-astra" and req["effort"] == "low", "reported model and effort")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def source_records(package):
    import pymupdf
    from bs4 import MarkupResemblesLocatorWarning

    from PIL import Image
    from corpus.pipeline.blocks import CHANNELS, blocks, reconcile
    from corpus.pipeline.blocks import compact as alternatives
    from corpus.pipeline.inputs import words
    from corpus.pipeline.layout import export_page
    from corpus.pipeline.merge import ExactHeading, page_prompt, project

    warnings.simplefilter("ignore", MarkupResemblesLocatorWarning)
    methods = package / "corpus/pipeline"
    main = methods / "merge.txt"
    schema = methods / "schema-example.txt"
    verify(main.read_bytes() == (ROOT / "corpus/native/instruction.txt").read_bytes(), "merge template")
    verify(schema.read_bytes() == artifact(SOURCES, "schema.txt").read_bytes(), "schema attachment")
    prefix = main.read_text() + "\n\n" + schema.read_text()
    inventory = {r["image_sha256"]: r for r in read(artifact(SOURCES, "inventory.json"))}
    models = read(methods / "models.json")
    stats = Counter()
    placements = defaultdict(list)
    for record, placement in zip(
        rows(artifact(RETAIN, "page_ocr.jsonl")), rows(artifact(RETAIN, "placements.jsonl")), strict=True
    ):
        verify(record["page_id"] == placement["page_id"], "placement binding")
        placements[placement["source_image"]].append(record)
    for entry in rows(artifact(EDIT, "lineage.jsonl")):
        image = entry["image_sha256"]
        row = inventory.pop(image)
        study = local(entry["editor_run"])
        runtime = read(artifact(study, f"{image}/runtime.json"))
        verify(entry["inputs"] == runtime["input_digests"], "request bindings")
        doc = artifact(SOURCES, f"packets/{image}/page.pdf")
        w = artifact(SOURCES, f"packets/{image}/words.json")
        verify(
            sha(ROOT / row["image_relpath"]) == image == entry["inputs"]["page.webp"]
            and sha(doc) == entry["inputs"]["page.pdf"]
            and sha(w) == entry["inputs"]["words.json"],
            "page sources",
        )
        embedded = read(w)
        with pymupdf.open(doc) as pdf:
            verify(len(pdf) == 1 and words(pdf[0]) == embedded, "word extraction")
        native = [[*(round(a) for a in b[:4]), b[4]] for b in embedded]
        stats["with_words" if native else "no_words"] += 1
        readings = {}
        size = (int(row["width_px"]), int(row["height_px"]))
        for channel in CHANNELS.values():
            path = BUILD / "ocr" / channel / (image + ".json")
            verify(sha(path) == entry["inputs"][channel + ".json"], "raw reading digest")
            r = read(path)
            run = registry(local(r["run_id"]))
            verify(
                r["model"] == channel
                and r["revision"] == models[channel][1]
                and r["image_sha256"] == image
                and tuple(r["size"]) == size
                and run["models"][channel] == models[channel],
                "OCR binding",
            )
            for filename in ("gpu_ocr.py", "models.json"):
                verify(
                    run["inputs_sha256"]["corpus/pipeline/" + filename] == sha(methods / filename),
                    "OCR method",
                )
            if channel == "paddle":
                verify(run["models"]["layout"] == models["layout"], "layout weights")
            readings[channel] = r
            stats[channel] += 1
        options, _ = blocks(readings, size)
        prompt = (
            prefix
            + "\n\n[PAGE DATA]\nImage 1 = page.webp. The original page.pdf is available in your tool workspace."
            + "\nPDF words with positions (full precision and line/block indices in words.json):\n"
            + compact(native)
            + "\nOCR alternatives (complete original records also available in the tool workspace):\n"
            + compact(alternatives(options))
            + "\n[END PAGE DATA]\nReturn the eight-field program or request a tool."
        )
        verify(page_prompt(embedded, options) == prompt, "portable page prompt")
        images = [image]
        same_request(study, f"{image}/turn-0-request.json", prompt, images)
        verify(entry["repairs"] == 0, "unexpected repair")
        for turn in range(sum(entry["tools"].values())):
            receipt = read(artifact(study, f"{image}/tool-{turn}.json"))
            raw = read(artifact(study, f"{image}/turn-{turn}-response.json"))["text"]
            verify(json.loads(raw) == receipt["request"], "tool binding")
            prompt += (
                "\n[YOUR TOOL REQUEST]\n"
                + raw
                + "\n[TOOL DATA]\n"
                + receipt["receipt"]
                + "\n[END TOOL DATA]\n"
            )
            if receipt["image_sha256"]:
                images.append(sha(artifact(study, f"{image}/detail-{turn}.png")))
                verify(images[-1] == receipt["image_sha256"], "tool image")
            same_request(study, f"{image}/turn-{turn + 1}-request.json", prompt, images)
            stats["page_detail_requests"] += 1
        decision = read(artifact(study, f"{image}/decision.json"))
        final = read(artifact(study, f"{image}/turn-{sum(entry['tools'].values())}-response.json"))
        verify(json.loads(final["text"]) == decision, "accepted page program")
        data = reconcile(decision, options, size)
        if data["figures"]:
            with Image.open(ROOT / row["image_relpath"]) as src:
                rgb = src.convert("RGB")
                for i, fig in enumerate(data["figures"], 1):
                    output = io.BytesIO()
                    rgb.crop(fig["box"]).save(output, format="PNG")
                    # Rebase only the directory name to the study mounting point.
                    path = f"build/figures/astra-native-v1/{image}-{i:03}.png"
                    digest = hashlib.sha256(output.getvalue()).hexdigest()
                    verify(digest == sha(ROOT / path), "reconstructed crop")
                    fig.update(file=path, sha256=digest)
                    stats["identical_crops"] += 1
        for expected in placements.pop(image):
            page = dict(page_id=expected["page_id"], image_sha256=image)
            first, idx = export_page(page, data, ExactHeading())
            result, _, _ = project(first, idx, data["layout_json"], decision["changes"])
            verify(result == expected, "page export " + expected["page_id"])
            stats["identical_placements"] += 1
        stats["pages"] += 1
    verify(not inventory and stats["pages"] == 2392, "page coverage")
    verify(not placements and stats["identical_placements"] == 2415, "all placements")
    verify(stats["identical_crops"] == 625, "all crops")
    return stats


def figure_records(package):
    from corpus.pipeline.captions import enriched, validate

    methods = package / "corpus/pipeline"
    instruction = (methods / "caption.txt").read_text()
    verify(instruction == (ROOT / "corpus/pipeline/caption.txt").read_text(), "caption template")
    stream = iter(rows(artifact(CAPTION, "lineage.jsonl")))
    stats = Counter()
    for before, after in zip(
        rows(artifact(RETAIN, "page_ocr.jsonl")), rows(artifact(CAPTION, "page_ocr.jsonl")), strict=True
    ):
        verify({**after, "figures": before["figures"]} == before, "source text stability")
        for i, (old, now) in enumerate(zip(before["figures"], after["figures"], strict=True), 1):
            entry = next(stream)
            item = entry["item"]
            verify(item == before["page_id"] + f"_f{i:03d}", "placement")
            packet = entry["packet"]["packet"]
            verify(sha(ROOT / entry["packet"]["pdf"]) == packet["document_sha256"], "document binding")
            images = [sha(ROOT / entry["packet"][k]) for k in ("page", "figure")]
            verify(images == [packet["image_sha256"], packet["crop_sha256"]], "images")
            prompt = (
                instruction
                + "\n\n[SOURCE PACKET]\n"
                + json.dumps(packet, ensure_ascii=False, sort_keys=True)
            )
            folder = local(entry["run"])
            seen = {packet["page"]}
            for turn, digest in enumerate(entry["response_sha256"]):
                same_request(folder, f"{item}/turn-{turn}-request.json", prompt, images)
                reply = artifact(folder, f"{item}/turn-{turn}-response.json")
                verify(sha(reply) == digest, "response binding")
                result = json.loads(read(reply)["text"])
                if turn + 1 < len(entry["response_sha256"]):
                    verify(result["tool"] == "pdf_page", "detail request")
                    seen.add(result["page"])
                    images.append(sha(artifact(folder, f"{item}/detail-{turn}.png")))
                    prompt += (
                        "\n[READ-ONLY PDF TOOL] Image " + str(len(images)) + " = " + json.dumps(result)
                    )
                    stats["caption_detail_requests"] += 1
            verify(validate(result, packet, seen) == entry["decision"], "final decision")
            verify(enriched(old, result, packet, "gpt-6.3-astra") == now, "figure equality")
            stats["figures"] += 1
            stats[result["action"]] += 1
    verify(next(stream, None) is None and stats["figures"] == 631, "figure coverage")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    package = args.package.resolve(strict=True)
    verify(sys.flags.isolated and sys.flags.dont_write_bytecode, "run with -I -B")
    sys.path.insert(0, str(package))
    import corpus.pipeline.blocks as unit

    verify(Path(unit.__file__).resolve().is_relative_to(package), "package namespace")
    stats = source_records(package) + figure_records(package)
    print(
        json.dumps(
            {"counts": stats, "passed": True, "manifest": sha(package / "manifest.sha256")}, sort_keys=True
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    main()
