"""S2 · Slides 16–19 · UMLS index · Private question-side extraction for later use. Returns CUIs and provenance, never ranks pages."""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from step2.s5_umls_concept_search.index.linking import Decision, Vocabulary, connect, decide
from step2.s5_umls_concept_search.index.recognize import FIELDS, THRESHOLD, extractor, predict
from step2.s5_umls_concept_search.index.texts import splitter, windows


def read(p):
    return json.loads(p.read_bytes())


def checked(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Checksum failed for {path.name}")
    return path


def validate_requests(items):
    ids = set()
    for x in items:
        if not isinstance(x, dict) or set(x) != {"id", "text"}:
            raise ValueError("Each request must have only id and text. Remove any metadata first.")
        if not isinstance(x["id"], str) or not x["id"].strip() or x["id"] in ids:
            raise ValueError("Each id must be unique and nonempty")
        if not isinstance(x["text"], str):
            raise TypeError("Plain text expected")
        ids.add(x["id"])


def locate(root):
    root = Path(root).resolve(strict=True)
    if (root / "index.sqlite").is_file():
        a = root
        root = gpu = a / "Daten"
        manifest = read(a / "index.json")["metadata"]["worker_manifest"]
    else:
        pointer = read(root / "gpu.json")
        if Path(pointer["lease"]).name != pointer["lease"]:
            raise ValueError("Invalid run folder")
        gpu = root / pointer["lease"] / "result"
        manifest = pointer["manifest"]
        a = root / "artifacts"
    worker = read(checked(gpu / "worker.json", manifest))
    idx = read(a / "index.json")
    meta = idx["metadata"]
    if worker["abort"] or meta["worker_manifest"] != manifest or meta["role"] != "search_only":
        raise ValueError("Incompatible editions")
    if [list(f) for f in FIELDS] != worker["fields"] or worker["list_threshold"] != THRESHOLD:
        raise ValueError("Schema mismatch")
    return root, a, gpu, worker, idx


def detect(root, worker, items, device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA device")
    torch.manual_seed(worker["input"]["seed"])
    for k, h in worker["input"]["hashes"].items():
        if k.startswith("liquid/"):
            checked(root / "inputs" / k, h)
    src = root / "inputs/liquid"
    tok = splitter(src / "tokenizer.json")
    tasks = []
    parts = {}
    for i, x in enumerate(items):
        if not x["text"].strip():
            continue
        for start, end, _ in windows(tok, x["text"]):
            s = x["text"][start:end]
            if s not in parts:
                parts[s] = len(parts)
            tasks.append((i, start, parts[s]))
    if not tasks:
        return [{} for x in items]
    liquid = extractor(src, device)
    raw = []
    texts = list(parts)
    for s in range(0, len(parts), 128):
        raw.extend(predict(liquid, texts[s : s + 128], batch=8 if device == "cpu" else 24))
    del liquid
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    result = [{} for x in items]
    for i, start, j in tasks:
        for a, b, label, score in raw[j]:
            entry = result[i].setdefault((a + start, b + start), {})
            entry[label] = max(entry.get(label, 0), score)
    return result


def lookup(root, a, gpu, worker, idx, names, device, candidates):
    result = {}
    unknown = []
    with contextlib.closing(connect(checked(a / "index.sqlite", idx["sha256"]))) as db:
        for name in sorted(names):
            r = db.execute(
                "select tid,reason,cui,alias_id,score,margin from term where surface=?", (name,)
            ).fetchone()
            if r is None:
                unknown.append(name)
                continue
            tid, *decision = r
            data = dict(**asdict(Decision(*decision)), source="cached")
            if candidates:
                data["candidates"] = [
                    {"alias_id": i, "score": s, "active": c.split(",") if c else []}
                    for i, s, c in db.execute(
                        "select alias_id,score,active from match_candidates where tid=? order by rank",
                        (tid,),
                    )
                ]
            result[name] = data
    if unknown:
        result.update(fresh(root, a, gpu, worker, idx, unknown, device, candidates))
    return result


def fresh(root, a, gpu, worker, idx, names, device, candidates):
    import numpy as np

    from step2.s5_umls_concept_search.index.embeddings import embed, load_model, pack, search, tokenizer

    for k, h in worker["input"]["hashes"].items():
        if k.startswith("bioelx/"):
            checked(root / "inputs" / k, h)
    src = root / "inputs/bioelx"
    token = tokenizer(src)
    ids, flags = pack(token, names)
    model = load_model(src, device)
    vectors = embed(model, ids, 64 if device == "cpu" else 1536)
    del model
    gc.collect()
    matrix = checked(gpu / "kb.f16.npy", worker["outputs"]["kb.f16.npy"]["sha256"])
    kb = np.load(matrix, mmap_mode="r", allow_pickle=False)
    if kb.shape != (worker["input"]["aliases"], 1024) or kb.dtype != np.float16:
        raise ValueError("Bad vocabulary shape")
    indices, scores = search(vectors, kb)
    result = {}
    aliases = checked((gpu if gpu == root else a) / "aliases.sqlite", idx["metadata"]["aliases"]["sha256"])
    with contextlib.closing(Vocabulary(aliases, src / "tokenizer.json")) as v:
        for name, truncated, ix, values in zip(names, flags, indices, scores, strict=True):
            neighbors = [(v.alias(int(i)), float(s)) for i, s in zip(ix, values, strict=True)]
            d = decide(name, truncated, neighbors, v.exact(name), v.truncated)
            data = dict(**asdict(d), source="computed")
            if candidates:
                data["candidates"] = [
                    {"alias_id": alias.id, "score": s, "active": list(alias.active)}
                    for alias, s in neighbors
                ]
            result[name] = data
    return result


def link_texts(run, items, *, device="cpu", candidates=False):
    """Take a finite batch of plain strings in id/text records. The only required study input is the frozen index."""
    if device not in {"cpu", "cuda"}:
        raise ValueError("Expected cpu or cuda")
    validate_requests(items)
    if not items:
        return []
    root, a, gpu, worker, idx = locate(run)
    spans = detect(root, worker, items, device)
    seen = {
        x["text"][start:end].strip().lower()
        for x, row in zip(items, spans, strict=True)
        for start, end in row
    }
    links = lookup(root, a, gpu, worker, idx, seen, device, candidates)
    out = []
    for x, row in zip(items, spans, strict=True):
        mentions = []
        for (start, end), fields in sorted(row.items()):
            surface = x["text"][start:end]
            d = links[surface.strip().lower()]
            mentions.append(dict(start=start, end=end, text=surface, labels=fields, **d))
        out.append(
            {
                "id": x["id"],
                "cuis": sorted({m["cui"] for m in mentions if m["cui"]}),
                "mentions": mentions,
                "index_sha256": idx["sha256"],
                "device": device,
                "precision": "bf16" if device == "cuda" else "fp32",
            }
        )
    return out


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--candidates", action="store_true")
    args = parser.parse_args()
    items = [json.loads(line) for line in sys.stdin if line.strip()]
    for row in link_texts(args.run, items, device=args.device, candidates=args.candidates):
        print(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
