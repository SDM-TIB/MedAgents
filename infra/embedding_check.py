"""Finite synthetic CUDA integration test of both frozen image and text encoders."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

from infra import record, vast
from infra.retrieval_gpu.artifacts import Job
from infra.retrieval_gpu.bundle import Batch, worker_files
from infra.retrieval_gpu.run import _execute, provenance_files
from infra.retrieval_gpu.transport import Remote
from retrieval.adapter import gpu_jobs, MODELS
from retrieval.records import encode, ROOT, require


def fixture(folder):
    index = folder / "synthetic"
    index.mkdir(mode=0o700)
    files, items = {}, {}
    samples = [["A red square", "red"], ["A blue circle", "blue"]]
    docs = {"image": [], "text": []}
    queries = []
    for i, (statement, color) in enumerate(samples):
        path = index / (color + ".webp")
        img = Image.new("RGB", [(1100, 1560), (870, 524)][i], "white")
        draw = ImageDraw.Draw(img)
        (draw.rectangle if not i else draw.ellipse)((120, 110, 510, 500), fill=color)
        img.save(path, lossless=True)
        name = path.relative_to(ROOT).as_posix()
        files[name] = path
        for kind in docs:
            key = f"{kind}-{i}"
            docs[kind].append({"id": key, kind: name if kind == "image" else statement})
            items[key] = {"unit": "image" if kind == "image" else "page", "asset_sha256": record.sha(path)}
        queries.append({"id": f"example-{i}", "text": f"Which shape is {color}?"})
    for key, rows in {**docs, "queries": queries}.items():
        target = index / f"{key}.jsonl"
        target.write_text("".join(encode(r) + "\n" for r in rows))
        files[target.relative_to(ROOT).as_posix()] = target
    return Batch(index, files, items, queries, docs, gpu_jobs(index.relative_to(ROOT)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("both", *MODELS), default="both")
    parser.add_argument("--skip", nargs="*", type=int, default=[])
    args = parser.parse_args()
    models = [m for m in MODELS if args.model in ("both", m)]
    code = worker_files(ROOT)
    with record.run(
        "emb-integration",
        [Path(__file__), *provenance_files(), *code.values()],
        {"synthetic": True, "models": models, "seconds": 3000, "skip": args.skip},
        {model: MODELS[model].hf_revision for model in models},
    ) as folder:
        batch = fixture(folder)
        jobs = [Job(batch, m, k) for m in models for k in ("image", "text")]
        shadow = folder / "download"
        shadow.mkdir()
        (batch.index / "gpu").mkdir()
        for name in ("queries.jsonl", "image.jsonl", "text.jsonl"):
            os.link(batch.index / name, shadow / name)
        files = dict(batch.files)
        for key, path in code.items():
            dest = folder / "code" / key
            if key == "uv":
                files[key] = path
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            files[key] = dest
        record.write(folder / "jobs.json", {job.name: job.command for job in jobs})
        with vast.lease(folder, "embed-test", seconds=3000, disk=137, mem=45000, skip=args.skip) as ssh:
            remote = Remote(ssh, folder)
            remote.bootstrap(files)
            for job in jobs:
                _execute(remote, job, shadow, folder)
        result = {job.name: job.publish(shadow) for job in jobs}
        require(len(result) == len(jobs), "missing validation")
        record.write(folder / "checks.json", result)


if __name__ == "__main__":
    main()
