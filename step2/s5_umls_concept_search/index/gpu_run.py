"""S2 · Slides 16–19 · UMLS index · The one GPU stage of the index on a local CUDA device.

Recognition with MedExtractor Liquid on all corpus windows and BioELX vectors for all names
and mentions (worker.py). The licensed vocabulary stays out of the work folder: only packed
name tokens, anonymous window texts and the pinned model files enter it.

  python -m step2.s5_umls_concept_search.index.gpu_run --prepare-only   # build and check job.json
  python -m step2.s5_umls_concept_search.index.gpu_run --run            # run once, then assemble.py
"""

import os
import shutil
import subprocess
import sys
import time

from step2.s5_umls_concept_search.index.common import (
    BASE,
    MODELS,
    PROTOCOL,
    PROTOCOL_SHA256,
    SEED,
    TMP,
    WORK,
    A,
    I,
    digest,
    load,
    require,
    save,
    stage,
)

RAW = ("pilot.json", "ner.jsonl", "terms.jsonl", "mentions.f16.npy", "top_ids.npy", "top_scores.npy", "kb.f16.npy")
MODEL_SHA256 = {
    "bioelx/model.safetensors": "2a44ef52ae02aa8beef86ea7efaffaba26f6e39f5dbc16dd302144daebfac713",
    "liquid/model.safetensors": "8353df7a52778d96170a90f0f14520bc3c08c7814c2ad477db8aed51da4708cc",
}


def make_job(run):
    require(digest(PROTOCOL) == PROTOCOL_SHA256, "protocol")
    files = {n: BASE / n for n in ("setup.sh", "worker.py", "embeddings.py", "recognize.py")}
    files.update({"kb.npy": TMP / "kb.npy", "windows.jsonl": TMP / "windows.jsonl"})
    for folder in ("liquid", "bioelx"):
        names = ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"]
        if folder == "liquid":
            names += [
                "configuration_medextractor.py",
                "modeling_lfm2_bidirectional.py",
                "modeling_medextractor.py",
                "special_tokens_map.json",
            ]
        for f in names:
            files[f"{folder}/{f}"] = I / folder / f
    require(all(p.is_file() and not p.is_symlink() for p in files.values()), "payload")
    hashes = {n: digest(p) for n, p in files.items()}
    manifest = load(A / "source-manifest.json")
    packed = load(TMP / "kb.json")
    require(
        hashes["kb.npy"] == packed["sha256"] and hashes["windows.jsonl"] == manifest["hashes"]["windows.jsonl"],
        "prepared inputs",
    )
    require(all(hashes[k] == v for k, v in MODEL_SHA256.items()), "models")
    cfg = {
        "hashes": hashes,
        "seed": SEED,
        "revisions": MODELS,
        "aliases": packed["rows"],
        "windows": manifest["counts"]["unique_windows"],
        "protocol": digest(PROTOCOL),
    }
    save(run / "job.json", cfg)
    files["job.json"] = run / "job.json"
    return cfg, files


def execute(run, cfg, files):
    """Copy the job into a private work folder, install the pinned environment, run, verify."""
    work = run / "workspace"
    work.mkdir(mode=0o700)
    for name, path in files.items():
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    with (run / "packages.log").open("x") as log:
        require(subprocess.run(["bash", "setup.sh", "setup"], cwd=work, stdout=log, stderr=log).returncode == 0, "setup")
    with (run / "progress.jsonl").open("x") as out, (run / "worker.log").open("x") as err:
        code = subprocess.run(["bash", "setup.sh", "run"], cwd=work, stdout=out, stderr=err).returncode
    meta = load(work / "output/worker.json")
    require(code == 0 and meta["abort"] is None and meta["input"] == cfg, "worker failed")
    require(set(meta["outputs"]) == set(RAW), "artifact list")
    result = run / "result"
    result.mkdir(mode=0o700)
    for name in RAW:
        shutil.copyfile(work / "output" / name, result / name)
        require(digest(result / name) == meta["outputs"][name]["sha256"], "checksum " + name)
    shutil.copyfile(work / "output/worker.json", result / "worker.json")
    shutil.rmtree(work)
    return meta


def main():
    os.umask(0o077)
    run = WORK / time.strftime("gpu-%Y%m%dT%H%M%SZ", time.gmtime())
    run.mkdir(mode=0o700)
    with stage("gpu", {"run": run.name, "device_count": 1}) as log:
        cfg, files = make_job(run)
        log["inputs"].update(cfg["hashes"])
        log["payload_bytes"] = sum(p.stat().st_size for p in files.values())
        if "--prepare-only" in sys.argv:
            return
        require(sys.argv[1:] == ["--run"] and not (WORK / "gpu.json").exists(), "explicit single run required")
        meta = execute(run, cfg, files)
        log["outputs"] = {name: x["sha256"] for name, x in meta["outputs"].items()}
    save(WORK / "gpu.json", {"lease": run.name, "manifest": digest(run / "result/worker.json")})


if __name__ == "__main__":
    main()
