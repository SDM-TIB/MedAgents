"""Resumable worker output with private attempts and atomic final directories."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retrieval.adapter import MODELS, check_worker, model_fields, split_hits, validate_fields
from retrieval.gpu.storage import read_ids_jsonl, validate_dense_vectors, verify_index_dir, verify_shard
from retrieval.records import encode, read, require, rows, verify

from .bundle import Batch
from .transport import regular

MIB = 1024**2


@dataclass
class Shard:
    role: str
    number: int
    start: int
    ids: list[str]
    sha: str


def _shards(data, kind):
    for role, records in (("document", data.records[kind]), ("query", data.queries)):
        width = len(records) if role == "query" else (128 if kind == "image" else 512)
        for i, start in enumerate(range(0, len(records), width)):
            digest = hashlib.sha256()
            ids = []
            for row in records[start : start + width]:
                ids.append(row["id"])
                if "image" in row:
                    row = {**row, "image_sha256": data.items[row["id"]]["asset_sha256"]}
                digest.update((encode(row) + "\n").encode())
            yield f"shards/{role}/shard_{i:05d}", Shard(role, i, start, ids, digest.hexdigest())


def _private(path):
    require(path.resolve() == path, "Unsafe recovery directory")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


class Job:
    def __init__(self, data: Batch, family: str, kind: str):
        self.data, self.family, self.kind = data, family, kind
        self.name = f"{family}-{kind}"
        self.spec = MODELS[family]
        self.command = data.commands[self.name]
        self.target = data.index / "gpu" / self.name
        self.cache = data.index / "gpu" / ".resume" / self.name
        self.shards = dict(_shards(data, kind))
        self.vector = "embeddings.npy" if family == "dense" else "tokens.npy"
        self.common = ["ids.jsonl"] + (["offsets.npy"] if family == "late" else [])
        self.members = [*self.common, self.vector, "shard_meta.json"]
        self.resumed = set()

    def verify_complete(self, base: Path):
        folder = base / "gpu" / self.name
        require(folder.resolve() == folder, "Unexpected result directory")
        sources = check_worker(base, self.family, self.kind, self.data.items, self.data.queries)
        for part in ("corpus", "queries"):
            info = verify_index_dir(folder / part, check_arrays=False)
            selection = [key for key, shard in self.shards.items() if shard.role == info["role"]]
            validate_fields(
                info,
                {
                    "normalized": True,
                    "num_shards": len(selection),
                    "embedding_dim": self.spec.embedding_dim,
                    "schema_version": "cardiocite-embed-index-v1",
                },
            )
            _storage(folder / part, self.spec, info, info["num_items"], check_values=True)
        require(
            read_ids_jsonl(folder / "queries/ids.jsonl") == [q["id"] for q in self.data.queries],
            "Mismatched query order",
        )
        ids = {row["id"] for row in self.data.records[self.kind]}
        remaining = {q["id"] for q in self.data.queries}
        for row in rows(folder / "rankings.jsonl"):
            require(row["query_id"] in remaining, "Unexpected query in downloaded ranking")
            remaining.remove(row["query_id"])
            validate_fields(
                row,
                {
                    **model_fields(self.spec),
                    "modality": self.kind,
                    "total_candidates": len(ids),
                    "top_k": len(ids),
                },
            )
            split_hits(row["hits"], ids, self.family, self.kind, self.data.items)
        require(not remaining, "Missing query in downloaded ranking")
        for path in self.shards:
            self._verify_shard(folder, path)
        return sources

    def _verify_shard(self, base, name):
        shard = self.shards[name]
        path = base / name
        require(path.resolve() == path, "Indirect shard directory")
        for member in self.members:
            regular(path / member, path)
        meta = verify_shard(
            path,
            expected_spec=self.spec,
            expected_role=shard.role,
            expected_modality="text" if shard.role == "query" else self.kind,
            expected_storage_dtype=self.spec.default_storage_dtype,
            expected_count=len(shard.ids),
            expected_input_slice_sha256=shard.sha,
            check_arrays=False,
        )
        validate_fields(
            meta,
            {
                "schema_version": "cardiocite-embed-shard-v1",
                "mode": self.spec.mode,
                "similarity_fn": self.spec.similarity_fn,
                "shard_index": shard.number,
                "start_row": shard.start,
                "end_row": shard.start + len(shard.ids),
                "inference_dtype": self.spec.default_inference_dtype,
            },
        )
        require(read_ids_jsonl(path / "ids.jsonl") == shard.ids, "Mismatched shard IDs")
        _storage(path, self.spec, meta, len(shard.ids))

    def resume_files(self, root):
        files = {}
        for name in self.shards:
            if (self.cache / name).exists():
                self._verify_shard(self.cache, name)
                self.resumed.add(name)
                for member in self.members:
                    destination = self.target.relative_to(root) / name / member
                    files[str(destination)] = self.cache / name / member
        return files

    def expected(self):
        plan = {
            "manifest.json": 4 * MIB,
            "rankings.jsonl": max(
                4 * MIB, len(self.data.queries) * len(self.data.records[self.kind]) * 1024
            ),
        }
        for part in ("corpus", "queries"):
            for name in [*self.common, "index_meta.json"]:
                plan[f"{part}/{name}"] = 64 * MIB
        for path, shard in self.shards.items():
            if path in self.resumed:
                continue
            for name in self.members:
                limit = 4 * MIB
                if name == self.vector:
                    max_rows = 1 if self.family == "dense" else 16384
                    limit += len(shard.ids) * max_rows * self.spec.embedding_dim * 4
                plan[f"{path}/{name}"] = limit
        return plan

    def accept(self, stage: Path, name: str):
        if name.endswith("/shard_meta.json"):
            key = str(Path(name).parent)
            self._verify_shard(stage, key)
            target = self.cache / key
            _private(target.parent)
            require(not target.exists(), "Refusing to overwrite cached shard")
            (stage / key).rename(target)

    def publish(self, shadow: Path):
        stage = shadow / "gpu" / self.name
        for key in self.shards:
            source = self.cache / key
            destination = stage / key
            destination.mkdir(mode=0o700, parents=True, exist_ok=False)
            for name in self.members:
                os.link(source / name, destination / name)
        for part, role in (("corpus", "document"), ("queries", "query")):
            arrays = [stage / name / self.vector for name, spec in self.shards.items() if spec.role == role]
            _rebuild(arrays, stage / part, self.vector, self.spec)
        result = self.verify_complete(shadow)
        require(not self.target.exists(), "Refusing to replace completed job")
        stage.rename(self.target)
        return result


def _storage(path, spec, meta, count, *, check_values=False):
    """Bounded local consistency checks only. The worker does all encoding and scoring."""
    dense = spec.family == "dense"
    vectors = np.load(
        path / ("embeddings.npy" if dense else "tokens.npy"), mmap_mode="r", allow_pickle=False
    )
    length = count if dense else meta["total_tokens"]
    require(
        vectors.shape == (length, spec.embedding_dim) and vectors.dtype == spec.default_storage_dtype,
        "Inconsistent stored matrix",
    )
    if not dense:
        offsets = np.load(path / "offsets.npy", mmap_mode="r", allow_pickle=False)
        require(
            offsets.dtype == np.int64
            and offsets.shape == (count + 1,)
            and offsets[0] == 0
            and offsets[-1] == length
            and (offsets[1:] >= offsets[:-1]).all(),
            "Inconsistent token offsets",
        )
    if check_values:
        width = max(1, (8 * MIB) // (4 * spec.embedding_dim))
        for start in range(0, length, width):
            block = vectors[start : start + width]
            validate_dense_vectors(block, len(block), spec.embedding_dim, norm_tol=1e-2 if dense else 2e-2)


def _rebuild(shards, folder, filename, spec):
    """Recreate one merged matrix on disk. No model evaluation or similarity arithmetic."""
    desc = read(folder / "index_meta.json")
    validate_fields(
        desc,
        {
            **model_fields(spec),
            "storage_dtype": spec.default_storage_dtype,
            "embedding_dim": spec.embedding_dim,
        },
    )
    arrays = [np.load(path, mmap_mode="r", allow_pickle=False) for path in shards]
    target = folder / filename
    require(not target.exists(), "Matrix already exists")
    for arr in arrays:
        require(
            arr.ndim == 2
            and arr.shape[1] == spec.embedding_dim
            and arr.dtype == spec.default_storage_dtype,
            "Invalid shard shape or precision",
        )
    length = sum(a.shape[0] for a in arrays)
    require(
        length == desc["num_items" if spec.family == "dense" else "total_tokens"], "Matrix length changed"
    )
    result = np.lib.format.open_memmap(
        target, mode="w+", dtype=spec.default_storage_dtype, shape=(length, spec.embedding_dim)
    )
    start = 0
    for arr in arrays:
        result[start : start + len(arr)] = arr
        start += len(arr)
    result.flush()
    del result
    verify(target, desc[target.stem + "_sha256"])
