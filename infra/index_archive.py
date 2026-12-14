"""Retain both completed neural indices independently of the working build tree.

These private snapshots are local on the study host. They contain embeddings,
OCR units, development queries and rankings. Never include them in a release.
No inference, credentials, connection or GPU service is needed to restore.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
from pathlib import Path

from retrieval.adapter import MODALITIES, MODELS, check_worker, gpu_jobs
from retrieval.gpu.storage import verify_index_dir
from retrieval.records import digest, read, require, rows, stamp, verify

from . import record
from .retrieval_gpu.artifacts import Job
from .retrieval_gpu.bundle import Batch

FROZEN = "retrieval/FROZEN.yaml"
TOP = frozenset(
    {
        "text.jsonl",
        "image.jsonl",
        "text_en.jsonl",
        "translations.json",
        "queries.jsonl",
        "items.json",
        "gpu_jobs.json",
    }
)
VERSION = "cardiocite-index-archive-1"


def registration(root: Path) -> dict:
    item = root / FROZEN
    require(item.resolve() == item, "Indirect freeze path")
    lock = read(item)
    expected = lock.pop("integrity_sha256")
    require(
        expected == stamp(lock) and lock["schema"] == "cardiocite-p2-freeze-v1" and lock["phase"] == "dev",
        "Invalid retrieval freeze",
    )
    require(re.fullmatch(r"build/search-prepare-[a-zA-Z0-9-]+", lock["index"]), "Invalid index name")
    require(set(lock["gpu"]) == {f"{f}-{m}" for f in MODELS for m in MODALITIES}, "Incomplete GPU results")
    return lock


def ordinary(base: Path, relative: str) -> Path:
    item = base / relative
    require(
        item.is_relative_to(base) and item.resolve() == item and item.is_file(),
        f"Missing or indirect archive member {relative}",
    )
    return item


def inventory(base: Path, lock: dict) -> dict[str, Path]:
    """Derive exact filenames from registered job dimensions, never recursive globs."""
    require(base.resolve() == base and base.is_dir(), "Missing or indirect index")
    head = ordinary(base, "index.json")
    verify(head, lock["index_sha256"])
    meta = read(head)
    require(
        set(meta["files"]) == TOP and meta["run_id"] == Path(lock["index"]).name,
        "Unexpected preparation inventory",
    )
    files = {"index.json": head}
    for name in sorted(TOP):
        files[name] = ordinary(base, name)
        verify(files[name], meta["files"][name])
    jobs = read(files["gpu_jobs.json"])
    require(jobs == gpu_jobs(Path(lock["index"])), "Unregistered worker commands")
    data = Batch(
        base,
        {},
        read(files["items.json"]),
        list(rows(files["queries.jsonl"])),
        {mode: list(rows(files[mode + ".jsonl"])) for mode in MODALITIES},
        jobs,
    )
    for family in MODELS:
        for mode in MODALITIES:
            job = Job(data, family, mode)
            # The download stream carries shards. The controller also assembled
            # two complete arrays for search and recorded both array digests.
            names = set(job.expected()) | {f"{part}/{job.vector}" for part in ("corpus", "queries")}
            for name in sorted(names):
                relative = f"gpu/{job.name}/{name}"
                files[relative] = ordinary(base, relative)
            require(
                check_worker(base, family, mode, data.items, data.queries) == lock["gpu"][job.name],
                "Index does not belong to this freeze",
            )
            for part in ("corpus", "queries"):
                verify_index_dir(job.target / part, check_arrays=False)
            for shard in job.shards:
                job._verify_shard(job.target, shard)
    return files


def copy_members(files: dict[str, Path], dest: Path, expected: dict[str, str]):
    """Copy bytes to independent inodes, checking both the input and the result."""
    require(set(files) == set(expected), "Archive membership differs")
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for relative, source in files.items():
        path = dest / relative
        require(path.resolve() == path and path.is_relative_to(dest), "Unsafe destination")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with source.open("rb") as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        path.chmod(0o400)
        require(not source.samefile(path), "Snapshot aliases live data")
        verify(path, expected[relative])


def create(root: Path):
    lock = registration(root)
    source = root / lock["index"]
    files = inventory(source, lock)
    options = {"schema": VERSION, "index": lock["index"], "hardware": os.uname().machine}
    require((root / "runs").resolve() == root / "runs", "Indirect runs directory")
    with record.run(
        "index-snapshot",
        [Path(__file__), root / FROZEN, *files.values()],
        options,
        lock["parameters"]["models"],
    ) as folder:
        start = read(folder / "start.json")
        hashes = {name: start["inputs_sha256"][str(path.relative_to(root))] for name, path in files.items()}
        copy_members(files, folder / "index", hashes)
        verify(root / FROZEN, start["inputs_sha256"][FROZEN])
    return folder


def checked(root: Path, folder: Path) -> tuple[dict, dict, dict]:
    folder = root / folder
    require(
        folder.resolve() == folder
        and folder.parent == root / "runs"
        and re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-index-snapshot-[0-9a-f]{10}", folder.name),
        "Use an index snapshot in runs",
    )
    meta = read(ordinary(folder, "manifest.json"))
    lock = registration(root)
    require(
        meta["run_id"] == folder.name
        and meta["abort"] is None
        and meta["parameters"]["schema"] == VERSION
        and meta["parameters"]["index"] == lock["index"]
        and meta["inputs_sha256"][FROZEN] == digest(root / FROZEN),
        "Wrong or incomplete snapshot",
    )
    verify(ordinary(folder, "start.json"), meta["outputs_sha256"]["start.json"])
    start = read(folder / "start.json")
    require(all(meta[k] == v for k, v in start.items()), "Snapshot start changed")
    files = inventory(folder / "index", lock)
    hashes = {name: meta["inputs_sha256"][lock["index"] + "/" + name] for name in files}
    require(
        meta["outputs_sha256"]
        == {
            "start.json": digest(folder / "start.json"),
            **{"index/" + name: h for name, h in hashes.items()},
        },
        "Inconsistent archive digests",
    )
    for name, item in files.items():
        verify(item, hashes[name])
    return lock, files, hashes


def restore(root: Path, folder: Path, *, rehearse: bool):
    """Test a restore in private scratch space, or publish only into a missing location."""
    lock, files, hashes = checked(root, folder)
    dest = root / lock["index"]
    base = root / "build"
    require(base.resolve() == base, "Indirect build directory")
    if not rehearse:
        require(not dest.exists() and not dest.is_symlink(), "Refusing to overwrite an existing index")
    base.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix=".restore-") as work:
        staging = Path(work) / dest.name
        copy_members(files, staging, hashes)
        require(
            set(inventory(staging, lock)) == set(files) and registration(root) == lock,
            "Restore verification failed",
        )
        if not rehearse:
            require(not dest.exists() and not dest.is_symlink(), "Destination changed during restore")
            staging.rename(dest)
    return {
        "index": lock["index"],
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files.values()),
        "restored": not rehearse,
    }


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    modes.add_parser("create")
    for mode in ("rehearse", "restore"):
        modes.add_parser(mode).add_argument("snapshot", type=Path)
    args = cli.parse_args()
    if args.action == "create":
        create(record.ROOT)
    else:
        print(restore(record.ROOT, args.snapshot, rehearse=args.action == "rehearse"))


if __name__ == "__main__":
    main()
