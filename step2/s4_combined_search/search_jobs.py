"""S2 · Slides 16–20 · Contract between the four CUDA jobs, development scoring and live search."""

import math
from hashlib import sha256
from pathlib import Path

from step2.s1_search_models.bm25 import BM25
from step2.s1_search_models.embedding_worker.models import MODEL_REGISTRY
from step2.s4_combined_search.fusion import collapse
from step2.s4_combined_search.metrics import LEXICAL, NEURAL
from step2.shared.corpus import IMAGE, TEXT
from step2.shared.records import SEED, digest, encode, read, require, rows, verify

MODELS = {spec.family: spec for spec in MODEL_REGISTRY.values()}
MODALITIES = {"text": TEXT, "image": IMAGE}
ATTENTION = "sdpa"


def gpu_jobs(index: Path) -> dict:
    """Commands run by an authorized finite worker. No scheduler or rental calls."""
    commands = {}
    for family, spec in MODELS.items():
        for modality in MODALITIES:
            name = family + "-" + modality
            commands[name] = [
                "python3",
                "-m",
                "step2.s1_search_models.embedding_worker.worker",
                "run",
                "--model",
                spec.key,
                "--modality",
                modality,
                "--corpus",
                str(index / f"{modality}.jsonl"),
                "--queries",
                str(index / "queries.jsonl"),
                "--image-root",
                ".",
                "--output-dir",
                str(index / "gpu" / name),
                "--seed",
                str(SEED),
                "--query-batch-size",
                "1",
                "--top-k",
                "0",
                "--attn",
                ATTENTION,
            ]
    return commands


def model_fields(spec):
    return {
        "model_key": spec.key,
        "hf_repo_id": spec.hf_repo_id,
        "hf_revision": spec.hf_revision,
        "similarity_fn": spec.similarity_fn,
    }


def validate_fields(record, expected):
    for key, value in expected.items():
        require(record.get(key) == value, f"GPU artifact mismatch in {key}")


def _check_images(index, folder, count, items):
    """Match the worker's per-shard digest, including image bytes behind paths."""
    images = list(rows(index / "image.jsonl"))
    start = 0
    for i in range(count):
        meta = read(folder / "shards" / "document" / f"shard_{i:05d}" / "shard_meta.json")
        end = meta["end_row"]
        require(start < end <= len(images), "Invalid image shard boundary")
        stream = sha256()
        for row in images[start:end]:
            data = {**row, "image_sha256": items[row["id"]]["asset_sha256"]}
            stream.update((encode(data) + "\n").encode())
        validate_fields(
            meta,
            {
                "status": "complete",
                "modality": "image",
                "shard_index": i,
                "start_row": start,
                "count": end - start,
                "input_slice_sha256": stream.hexdigest(),
            },
        )
        start = end
    require(start == len(images), "Missing image shards")


def _ids(index, modality):
    return [row["id"] for row in rows(index / f"{modality}.jsonl")]


def _verify_vectors(folder: Path, meta: dict):
    paths = ["ids.jsonl"]
    paths += ["embeddings.npy"] if meta["family"] == "dense" else ["tokens.npy", "offsets.npy"]
    for name in paths:
        verify(folder / name, meta[name.split(".")[0] + "_sha256"])


def check_worker(index: Path, family: str, modality: str, items: dict, queries: dict) -> dict:
    spec = MODELS[family]
    folder = index / "gpu" / (family + "-" + modality)
    manifest = read(folder / "manifest.json")
    validate_fields(
        manifest, {"schema_version": "cardiocite-embed-manifest-v1", "status": "completed", "aborts": []}
    )
    require(str(manifest["hardware"]["device"]).startswith("cuda"), "Missing CUDA run record")
    validate_fields(manifest["parameters"], {"seed": SEED, "top_k": 0, "query_batch_size": 1})
    model = {
        **model_fields(spec),
        "family": family,
        "storage_dtype": spec.default_storage_dtype,
        "inference_dtype": spec.default_inference_dtype,
    }
    validate_fields(manifest["model"], {**model, "mode": spec.mode, "attn_implementation": ATTENTION})
    require(
        manifest["model"].get("image_longest_edge") in (None, spec.default_image_longest_edge),
        "Non-default image resizing",
    )
    corpus_hash = digest(index / f"{modality}.jsonl")
    query_hash = digest(index / "queries.jsonl")
    ids = _ids(index, modality)
    require(
        set(ids) == {key for key, item in items.items() if item["unit"] in MODALITIES[modality]},
        "Inconsistent unit map",
    )
    validate_fields(
        manifest["inputs"],
        {
            "modality": modality,
            "corpus_sha256": corpus_hash,
            "query_sha256": query_hash,
            "corpus_count": len(ids),
            "query_count": len(queries),
        },
    )
    artifacts = manifest["artifacts"]
    verify(folder / "rankings.jsonl", artifacts["rankings_jsonl_sha256"])
    corpus = folder / "corpus"
    verify(corpus / "index_meta.json", artifacts["corpus_index_meta_sha256"])
    verify(folder / "queries" / "index_meta.json", artifacts["query_index_meta_sha256"])
    meta = read(corpus / "index_meta.json")
    validate_fields(
        meta,
        {
            **model,
            "role": "document",
            "modality": modality,
            "num_items": len(ids),
            "source_jsonl_sha256": corpus_hash,
        },
    )
    validate_fields(
        read(folder / "queries" / "index_meta.json"),
        {
            **model,
            "role": "query",
            "modality": "text",
            "num_items": len(queries),
            "source_jsonl_sha256": query_hash,
        },
    )
    _verify_vectors(corpus, meta)
    require([x["id"] for x in rows(corpus / "ids.jsonl")] == ids, "GPU item order changed")
    if modality == "image":
        _check_images(index, folder, meta["num_shards"], items)
    return {
        "manifest": digest(folder / "manifest.json"),
        "corpus": artifacts["corpus_index_meta_sha256"],
        "rankings": artifacts["rankings_jsonl_sha256"],
        "revision": spec.hf_revision,
    }


def split_hits(hits, ids: set[str], family: str, modality: str, items: dict) -> dict:
    """Partition a full list without making the units compete for a top-k budget."""
    require(len(hits) == len(ids), "Truncated rankings")
    remaining = set(ids)
    previous = math.inf
    scores = {family + "_" + unit: {} for unit in MODALITIES[modality]}
    for rank, hit in enumerate(hits, 1):
        key, value = hit["id"], hit["score"]
        require(hit["rank"] == rank and key in remaining, "Invalid rank, duplicated or unknown item")
        require(
            type(value) in (float, int) and math.isfinite(value) and previous >= value,
            "Invalid or unsorted score",
        )
        remaining.remove(key)
        previous = value
        if family == "late" and value == -1e9:  # no token vectors
            continue
        scores[family + "_" + items[key]["unit"]][key] = value
    return scores


def neural_rankings(index: Path, items: dict, queries: dict) -> tuple[dict, dict]:
    rankings = {name: {} for name in NEURAL}
    sources = {}
    for family, spec in MODELS.items():
        for modality in MODALITIES:
            name = family + "-" + modality
            sources[name] = check_worker(index, family, modality, items, queries)
            ids = set(_ids(index, modality))
            remaining = set(queries)
            for record in rows(index / "gpu" / name / "rankings.jsonl"):
                qid = record["query_id"]
                require(qid in remaining, "Unexpected or repeated query")
                remaining.remove(qid)
                validate_fields(
                    record,
                    {
                        **model_fields(spec),
                        "modality": modality,
                        "total_candidates": len(ids),
                        "top_k": len(ids),
                    },
                )
                for method, scores in split_hits(record["hits"], ids, family, modality, items).items():
                    rankings[method][qid] = collapse(scores, items)
            require(not remaining, "Missing GPU rankings")
    return rankings, sources


def lexical_files(channels):
    return {
        "text_en.jsonl" if method.startswith("bm25_en_") else "text.jsonl"
        for method in channels
        if method in LEXICAL
    }


def lexical_indices(index, items, channels=LEXICAL):
    documents = {method: {} for method in channels if method in LEXICAL}
    for path in sorted(lexical_files(channels)):
        prefix = "bm25_en_" if path == "text_en.jsonl" else "bm25_"
        for record in rows(index / path):
            key = record["id"]
            method = prefix + items[key]["unit"]
            if method in documents:
                require(key not in documents[method], "Repeated lexical item")
                documents[method][key] = record["text"]
    for method, entries in documents.items():
        unit = method.split("_")[-1]
        require(
            set(entries) == {k for k, item in items.items() if item["unit"] == unit},
            "Incomplete lexical index",
        )
    return {method: BM25(records) for method, records in documents.items()}


def lexical_rankings(indices, items, query, translated, channels=LEXICAL):
    rankings = {}
    for method in channels:
        if method in LEXICAL:
            text = (
                query + "\n" + translated
                if method.startswith("bm25_en_") and translated != query
                else query
            )
            rankings[method] = collapse(indices[method].score(text), items)
    return rankings


class LiveGPU:
    """Load each index once. Share the query encoder across modalities of a model."""

    def __init__(self, index, sources, channels, items):
        self.items = items
        self.channels = channels
        self.indices = {}
        try:
            for name in channels:
                if name not in NEURAL:
                    continue
                family, unit = name.split("_")
                modality = "image" if unit in IMAGE else "text"
                key = family + "-" + modality
                if key in self.indices:
                    continue
                path = index / "gpu" / key / "corpus"
                verify(path / "index_meta.json", sources[key]["corpus"])
                if modality == "image":
                    from step2.s3_figure_search.image_embedding_channel import (
                        ImageEmbeddingChannel as Channel,
                    )
                else:
                    from step2.s2_text_search.text_embedding_channel import TextEmbeddingChannel as Channel
                channel = Channel(path, device="cuda:0", attn_implementation=ATTENTION)
                self.indices[key] = channel
                validate_fields(channel.index_meta, {**model_fields(MODELS[family]), "modality": modality})
        except BaseException:
            self.close()
            raise

    def close(self):
        for channel in self.indices.values():
            channel.close()
        self.indices.clear()

    def rankings(self, query):
        vectors, rankings = {}, {}
        for key, channel in self.indices.items():
            family, modality = key.split("-")
            if family not in vectors:
                vector = channel.encode_query(query)
                # Reproduce the worker's query storage precision before float32 scoring.
                vectors[family] = vector.astype(MODELS[family].default_storage_dtype)
            hits = channel.search_by_vector(vectors[family], top_k=0, use_cuda=True)
            scores = split_hits(
                [hit.to_dict() for hit in hits], set(channel.ids), family, modality, self.items
            )
            for name in self.channels:
                if name in scores:
                    rankings[name] = collapse(scores[name], self.items)
        return rankings
