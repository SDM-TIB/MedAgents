"""S2 · Slides 16–19 · UMLS index · Private, finite GPU worker. Runs without any credentials or access to the project repository."""

import gc
import hashlib
import json
import platform
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

if __package__:
    from step2.s5_umls_concept_search.index.embeddings import (
        BATCH,
        BLOCK,
        QB,
        TOP,
        embed,
        load_model,
        pack,
        search,
        tokenizer,
    )
    from step2.s5_umls_concept_search.index.recognize import EXAMPLES, FIELDS, THRESHOLD, extractor, predict
else:  # On the worker the three files lie next to each other without a package.
    from embeddings import BATCH, BLOCK, QB, TOP, embed, load_model, pack, search, tokenizer
    from recognize import EXAMPLES, FIELDS, THRESHOLD, extractor, predict

START = time.monotonic()
OUT = Path("output")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def log(stage, **info):
    print(
        json.dumps(dict(stage=stage, t=round(time.monotonic() - START, 2), **info), allow_nan=False),
        flush=True,
    )


def write(name, value):
    with (OUT / name).open("x") as out:
        print(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2), file=out)


def check(test, msg):
    if not test:
        raise ValueError(msg)


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def stamp():
    return datetime.now(UTC).isoformat()


def validate_inputs(cfg):
    for path, h in cfg["hashes"].items():
        check(sha(path) == h, "Checksum error: " + path)
    check(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Device")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    log(
        "verified",
        gpu=torch.cuda.get_device_name(),
        vram=torch.cuda.get_device_properties(0).total_memory,
    )


def pilot(liquid, bio, token, kb):
    labels = predict(liquid, [s for lang, s in EXAMPLES], batch=8)
    for n, name in [
        (0, "atrial fibrillation"),
        (1, "vorhofflimmern"),
        (4, "heart failure"),
        (5, "herzinsuffizienz"),
    ]:
        check(any(EXAMPLES[n][1][a:b].lower() == name for a, b, *_ in labels[n]), "synthetic mention check")
    check(not any(labels[-2:]), "synthetic negative")
    hdr, lines = liquid._schema_tokens(FIELDS)
    budget = liquid.config.max_input_tokens - 1 - len(hdr) - sum(map(len, lines))
    check(budget >= 1300, "Liquid budget")
    examples = [
        "heart failure",
        "herzinsuffizienz",
        "hypertension",
        "ecg",
        "atrial fibrillation",
        "vorhofflimmern",
    ]
    inp, _t = pack(token, examples)
    probe = embed(bio, inp)
    matrix = (probe.float() @ probe.float().T).cpu().numpy()
    check(
        matrix[0, 1] > 0.8 and matrix[0, 1] > matrix[0, 2] and matrix[4, 5] > matrix[4, 2],
        "synthetic translation",
    )
    small = embed(bio, np.concatenate([inp, kb[:4096]]))
    i, v = search(probe, small)
    check((i[:, 0] == np.arange(len(probe))).all() and (v[:, 0] > 0.995).all(), "identity")
    check(
        np.allclose((probe.float() @ small.float().T).topk(TOP).values.cpu().numpy(), v, atol=0.00005),
        "search",
    )
    write(
        "pilot.json",
        {
            "examples": EXAMPLES,
            "spans": labels,
            "link_examples": examples,
            "cosines": matrix.tolist(),
            "top": i.tolist(),
            "scores": v.tolist(),
            "window_capacity": budget,
            "passed": True,
        },
    )
    log("pilot_passed", capacity=budget, examples=len(labels))


def ner(liquid, inputs):
    result = [None] * len(inputs)
    terms = set()
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
    spans = 0
    for s in range(0, len(inputs), 1024):
        idx = order[s : s + 1024]
        batch = [inputs[i] for i in idx]
        data = predict(liquid, batch, batch=32 if len(batch[-1]) <= 1800 else 12)
        for i, row in zip(idx, data, strict=True):
            result[i] = row
            spans += len(row)
            terms.update(inputs[i][a:b].strip().lower() for a, b, _, _ in row)
        if s % 5120 == 0 or s + 1024 >= len(order):
            log("ner", windows=min(s + 1024, len(inputs)), spans=spans, unique=len(terms))
    check(None not in result and terms and "" not in terms, "window coverage")
    with (OUT / "ner.jsonl").open("x") as out:
        for i, r in enumerate(result):
            print(json.dumps([i, r], separators=(",", ":"), allow_nan=False), file=out)
    return sorted(terms), spans


def save_kb(emb):
    dst = OUT / "kb.f16.npy"
    check(not dst.exists(), "matrix path")
    arr = np.lib.format.open_memmap(dst, mode="w+", dtype="<f2", shape=tuple(emb.shape))
    for s in range(0, len(arr), BLOCK):
        arr[s : s + BLOCK] = emb[s : s + BLOCK].cpu().numpy()
    arr.flush()
    del arr
    log("vectors_saved", size=dst.stat().st_size)


def main():
    OUT.mkdir(mode=0o700)
    cfg = json.loads(Path("job.json").read_bytes())
    meta = {
        "start": stamp(),
        "abort": None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "n_threads": torch.get_num_threads(),
        "input": cfg,
        "fields": FIELDS,
        "list_threshold": THRESHOLD,
        "aliases_per_span": TOP,
        "parameters": {
            "kb_batch": BATCH,
            "search_batch": QB,
            "block": BLOCK,
            "liquid": "bf16",
            "bioelx": "bf16",
            "vectors": "fp16",
            "dots": "fp32",
        },
    }
    try:
        validate_inputs(cfg)
        packed = np.load("kb.npy", mmap_mode="r", allow_pickle=False)
        check(packed.shape == (cfg["aliases"], 25) and packed.dtype == np.int32, "kb")
        liquid = extractor("liquid", "cuda")
        token = tokenizer("bioelx")
        bio = load_model(Path("bioelx"), "cuda")
        pilot(liquid, bio, token, packed)
        with open("windows.jsonl") as f:
            inputs = [json.loads(line) for line in f]
        check(
            len(inputs) == cfg["windows"] and all(isinstance(s, str) and s.strip() for s in inputs),
            "windows",
        )
        strings, count = ner(liquid, inputs)
        del liquid, inputs
        clear()
        ids, truncated = pack(token, strings)
        with (OUT / "terms.jsonl").open("x") as out:
            for i, (name, flag) in enumerate(zip(strings, truncated, strict=True)):
                print(json.dumps([i, name, flag], ensure_ascii=False), file=out)
        query = embed(bio, ids)
        np.save(OUT / "mentions.f16.npy", query.cpu().numpy(), allow_pickle=False)
        meta.update(spans=count, terms=len(strings), mentions_truncated=sum(truncated))
        log("mentions_encoded", n=len(strings), mentions_truncated=sum(truncated))
        em = embed(bio, packed, progress=lambda **kw: log("embed", **kw))
        del bio
        clear()
        save_kb(em)
        ix, scores = search(query, em, progress=lambda **kw: log("search", **kw))
        np.save(OUT / "top_ids.npy", ix, allow_pickle=False)
        np.save(OUT / "top_scores.npy", scores, allow_pickle=False)
        meta["peak_vram_bytes"] = torch.cuda.max_memory_allocated()
        meta["outputs"] = {
            p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(OUT.iterdir())
        }
    except BaseException as e:
        meta["abort"] = type(e).__name__
        raise
    finally:
        meta.update(end=stamp(), seconds=round(time.monotonic() - START, 3))
        write("worker.json", meta)
    log("results_ready")


if __name__ == "__main__":
    main()
