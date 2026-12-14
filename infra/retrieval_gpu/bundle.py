"""Build allowlists from frozen metadata. The host never traverses a question set."""

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from retrieval.adapter import MODALITIES, MODELS, gpu_jobs, lexical_files, model_fields, validate_fields
from retrieval.corpus import IMAGE
from retrieval.live import _configuration
from retrieval.metrics import NEURAL
from retrieval.records import checked_dir, code_hashes, read, require, rows, verify

from .transport import HERE, regular, safe_name

_SOURCES = tuple(
    "retrieval/" + relative + ".py"
    for relative in (
        "__init__",
        "__main__",
        "adapter",
        "corpus",
        "enrichment",
        "live",
        "metrics",
        "pipeline",
        "partial",
        "records",
        "translation",
        "channels/__init__",
        "channels/bm25",
        "channels/fusion",
        "channels/image_emb",
        "channels/text_emb",
        "gpu/__init__",
        "gpu/backends",
        "gpu/cuda_utils",
        "gpu/io_schema",
        "gpu/models",
        "gpu/scoring",
        "gpu/storage",
        "gpu/worker",
    )
)


def worker_files(root: Path) -> dict[str, Path]:
    uv = shutil.which("uv")
    require(uv, "Local uv executable unavailable")
    files = {name: root / name for name in (*_SOURCES, "retrieval/gpu/requirements.lock.txt")}
    pinned = code_hashes()
    require(set(pinned) == set(_SOURCES), "Worker source inventory changed")
    for name, path in files.items():
        regular(path, root / "retrieval")
        require(path.resolve() == path, "Indirect worker source")
        if name in pinned:
            verify(path, pinned[name])
    files.update(
        {
            "uv": Path(uv).resolve(),
            "infra/retrieval_gpu/worker.sh": HERE / "worker.sh",
            "infra/retrieval_gpu/stream.py": HERE / "stream.py",
        }
    )
    return files


def _index(root, path):
    directory = checked_dir(root, path, "build")
    require(re.fullmatch(r"search-prepare-[a-zA-Z0-9-]+", directory.name), "Not a prepared index")
    return directory


def _input(index, name, expected):
    path = index / name
    regular(path, index)
    verify(path, expected[name])
    return path


def _records(path, kind):
    records = list(rows(path))
    ids = set()
    for row in records:
        require(
            set(row) == {"id", kind} and all(isinstance(s, str) and s.strip() for s in row.values()),
            "Unexpected input fields",
        )
        require(row["id"] not in ids, "Repeated input ID")
        ids.add(row["id"])
    require(ids, "Empty input")
    return records


@dataclass
class Batch:
    index: Path
    files: dict[str, Path]
    items: dict
    queries: list
    records: dict[str, list]
    commands: dict[str, list]


def approved_image(name: str, item: dict) -> bool:
    """The native edition stores lossless crops under their source image hash."""
    if name.startswith("build/figures/astra-native-v1/"):
        match = re.fullmatch(r"build/figures/astra-native-v1/([0-9a-f]{64})-([0-9]{3})\.png", name)
        return bool(
            match and item["unit"] == "crop" and match[1] == item["image_sha256"] and int(match[2]) > 0
        )
    return bool(
        re.fullmatch(
            r"(?:data/images|build/(?:figures|corpus/(?:images|figures)))/"
            r"[A-Za-z0-9_-]+\.(?:webp|png|jpg|jpeg)",
            name,
        )
    )


def batch(root: Path, search: Path, modalities) -> Batch:
    index = _index(root, search)
    relative = index.relative_to(root)
    prepared = root / "runs" / index.name
    manifest = read(prepared / "manifest.json")
    validate_fields(manifest, {"run_id": index.name, "phase": "prepare", "abort": None})
    meta = read(_input(index, "index.json", manifest["outputs_sha256"]))
    validate_fields(meta, {"schema": "cardiocite-p2-index-v1", "run_id": index.name})
    require(meta["source"]["code"] == code_hashes(), "Preparation code changed")
    hashes = meta["files"]
    commands = read(_input(index, "gpu_jobs.json", hashes))
    require(commands == gpu_jobs(relative), "GPU arguments differ from the preregistered jobs")
    items = read(_input(index, "items.json", hashes))
    query_path = _input(index, "queries.jsonl", hashes)
    queries = _records(query_path, "text")
    files = {str(relative / "queries.jsonl"): query_path}
    records = {}
    for kind in modalities:
        require(kind in MODALITIES, "Unknown modality")
        filename = f"{kind}.jsonl"
        path = _input(index, filename, hashes)
        files[str(relative / filename)] = path
        records[kind] = _records(path, kind)
        require(
            {r["id"] for r in records[kind]}
            == {key for key, item in items.items() if item["unit"] in MODALITIES[kind]},
            "Unit map changed",
        )
        if kind == "image":
            for row in records[kind]:
                name = row["image"]
                safe_name(name)
                require(approved_image(name, items[row["id"]]), "Unapproved image name")
                image = root / name
                regular(image, root / ("data/images" if name.startswith("data/") else "build"))
                require(
                    image.parent.resolve()
                    == (root / ("data" if name.startswith("data/") else "build")).resolve()
                    / Path(name).parent.relative_to(Path(name).parts[0]),
                    "Indirect image directory",
                )
                verify(image, items[row["id"]]["asset_sha256"])
                files[name] = image
    return Batch(index, files, items, queries, records, commands)


@dataclass
class Live:
    frozen: dict
    files: dict[str, Path]
    models: set[str]
    pages: dict[str, str]


def live_files(root: Path) -> Live:
    regular(root / "retrieval/FROZEN.yaml", root / "retrieval")
    index, meta, frozen = _configuration(root, worker=False)
    require(index == _index(root, index), "Invalid frozen index")
    names = {"index.json": frozen["index_sha256"], "items.json": meta["files"]["items.json"]}
    for filename in lexical_files(frozen["channels"]):
        names[filename] = meta["files"][filename]
    files = {"retrieval/FROZEN.yaml": root / "retrieval/FROZEN.yaml"}
    for name in names:
        files[str(index.relative_to(root) / name)] = _input(index, name, names)
    items = read(index / "items.json")
    pages = {item["page_id"]: item["image_sha256"] for item in items.values()}
    require(
        pages and all(pages[item["page_id"]] == item["image_sha256"] for item in items.values()),
        "Inconsistent page map",
    )
    models = set()
    for method in set(frozen["channels"]) & set(NEURAL):
        family, unit = method.split("_")
        models.add(family)
        kind = "image" if unit in IMAGE else "text"
        key = family + "-" + kind
        corpus = index / "gpu" / key / "corpus"
        require(corpus.resolve() == corpus, "Indirect live index")
        require(
            frozen["parameters"]["models"][family] == MODELS[family].hf_revision,
            "Changed live model revision",
        )
        fingerprint = frozen["gpu"][key]["corpus"]
        header = _input(corpus, "index_meta.json", {"index_meta.json": fingerprint})
        desc = read(header)
        validate_fields(
            desc,
            {
                **model_fields(MODELS[family]),
                "role": "document",
                "modality": kind,
                "family": family,
                "source_jsonl_sha256": meta["files"][kind + ".jsonl"],
            },
        )
        files[str(header.relative_to(root))] = header
        vectors = ["embeddings.npy"] if family == "dense" else ["tokens.npy", "offsets.npy"]
        for filename in ["ids.jsonl", *vectors]:
            path = _input(corpus, filename, {filename: desc[Path(filename).stem + "_sha256"]})
            files[str(path.relative_to(root))] = path
    return Live(frozen, files, models, pages)
