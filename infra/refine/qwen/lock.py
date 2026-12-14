"""Freeze the official multimodal FP8 snapshot without downloading model weights here."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import requests

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
ROOT = "https://huggingface.co"


def entry(file):
    name = file["rfilename"]
    if "lfs" in file:
        digest = file["lfs"]["sha256"]
    else:
        response = requests.get(f"{ROOT}/{MODEL}/resolve/{REVISION}/{name}", timeout=45)
        response.raise_for_status()
        if len(response.content) != file["size"]:
            raise ValueError("Unexpected snapshot file length")
        digest = sha256(response.content).hexdigest()
    return name, {"bytes": file["size"], "sha256": digest}


def freeze():
    response = requests.get(f"{ROOT}/api/models/{MODEL}/revision/{REVISION}?blobs=true", timeout=30)
    response.raise_for_status()
    model = response.json()
    if model["sha"] != REVISION or model["pipeline_tag"] != "image-text-to-text":
        raise ValueError("Wrong revision or modality")
    files = [
        f
        for f in model["siblings"]
        if "/" not in f["rfilename"] and f["rfilename"].endswith((".safetensors", ".json", ".py", ".model"))
    ]
    with ThreadPoolExecutor(5) as pool:
        result = {"repo_id": MODEL, "revision": REVISION, "files": dict(pool.map(entry, files))}
    with Path(__file__).with_name("checkpoint.json").open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    freeze()
