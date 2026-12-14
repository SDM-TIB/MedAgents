"""Synthetic archives only. No account access, remote scheduler or model inference."""

import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from infra import record, vast
from infra.retrieval_gpu import live, run, stream
from infra.retrieval_gpu.transport import HERE
from retrieval import enrichment
from retrieval.gpu import worker
from retrieval.pipeline import prepare
from retrieval.records import ROOT, code_hashes, digest, encode, read, stamp, write
from retrieval.tests.conftest import _ConstantVectors, _populate, synthetic_revision


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def block(*_args, **_kwargs):
        pytest.fail("No external calls in hosting tests")

    monkeypatch.setattr(vast, "api", block)
    monkeypatch.setattr(vast, "lease", block)
    monkeypatch.setattr(enrichment, "_check_router_revision", lambda: None)

    def contexts(_root, job):
        assert job.task == "context"
        return "mock", encode({"outputs": ["Synthetic scope."] * job.count})

    monkeypatch.setattr(enrichment, "_remote", contexts)


@pytest.fixture
def local():
    with tempfile.TemporaryDirectory(dir=HERE / "tests", prefix=".private-") as tmp:
        yield Path(tmp)


@pytest.fixture
def site(local, monkeypatch):
    synthetic_revision(monkeypatch)
    for directory in (
        "benchmark",
        "protocols",
        "build/corpus",
        "corpus",
        "data/images",
        "build/figures",
        "bin",
    ):
        (local / directory).mkdir(parents=True)
    for name in [*code_hashes(), "retrieval/gpu/requirements.lock.txt"]:
        (local / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, local / name)
    _populate(local)
    (local / ".env").write_text("never transfer this")
    (local / "bin/uv").write_text("#!/bin/sh\nexit 1\n")
    (local / "bin/uv").chmod(0o700)
    monkeypatch.setenv("PATH", str(local / "bin") + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(record, "ROOT", local)
    monkeypatch.setattr(record, "git", lambda *_: "synthetic")
    index = prepare(local, max_calls=32)
    return SimpleNamespace(root=local, index=index, jobs=read(index / "gpu_jobs.json"))


@pytest.fixture
def fixtures(site, monkeypatch):
    for name in (
        "seed_everything",
        "reset_cuda_peak_stats",
        "cleanup_cuda_memory",
        "collect_runtime_versions",
    ):
        monkeypatch.setattr(worker, name, lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        worker,
        "read_cuda_peak_stats",
        lambda _: {"peak_vram_allocated_bytes": 0, "peak_vram_reserved_bytes": 0},
    )
    remote = site.root / "remote"
    remote.mkdir()
    for name, command in site.jobs.items():
        args = worker._build_parser().parse_args(command[3:])
        worker.run_embedding_job(
            model_key=args.model,
            corpus_jsonl=site.root / args.corpus,
            output_dir=remote / name,
            query_jsonl=site.root / args.queries,
            modality=args.modality,
            image_root=site.root,
            attn_implementation=args.attn,
            query_batch_size=args.query_batch_size,
            seed=args.seed,
            backend_factory=_ConstantVectors,
            use_cuda_scoring=False,
        )
    site.remote = remote
    return site


@pytest.fixture
def fake(site, monkeypatch):
    log = SimpleNamespace(leases=[], terminated=[], uploads=[], commands=[], failure=None, producer=None)

    @contextmanager
    def lease(folder, name, **parameters):
        log.leases.append((name, parameters))
        try:
            yield ["unused"]
        finally:
            log.terminated.append(name)
            write(folder / "released.json", {"verified": True})

    class Remote:
        def __init__(self, _ssh, folder):
            self.folder = folder

        def bootstrap(self, files):
            self.files = files
            log.uploads.append(set(files))
            if log.failure == "bootstrap":
                raise RuntimeError("setup")

        def args(self, mode, *job):
            log.commands.append((mode, list(job)))
            if mode == "live":
                return [sys.executable, "-c", log.producer]
            name = Path(job[job.index("--output-dir") + 1]).name
            source = site.remote / name
            assert list(job) == site.jobs[name]
            archive = self.folder / (name + ".bin")
            with archive.open("xb") as sink:
                sink.write(b"CC_STREAM_READY\n")
                for marker in sorted(source.glob("shards/*/shard_*/shard_meta.json")):
                    relative = marker.relative_to(source)
                    if str(site.index.relative_to(site.root) / "gpu" / name / relative) in self.files:
                        continue
                    for member in sorted(marker.parent.iterdir()):
                        if member != marker:
                            stream.send(source, member, sink)
                    stream.send(source, marker, sink)
                    if log.failure == name:
                        break
                else:
                    for part in ("queries", "corpus"):
                        for member in (source / part).iterdir():
                            if member.name not in ("embeddings.npy", "tokens.npy"):
                                stream.send(source, member, sink)
                    for member in ("rankings.jsonl", "manifest.json"):
                        stream.send(source, source / member, sink)
                    sink.write(b'{"finished":true}\n')
            return [
                sys.executable,
                "-c",
                "import sys; sys.stdout.buffer.write(open(sys.argv[1],'rb').read())",
                str(archive),
            ]

    monkeypatch.setattr(vast, "lease", lease)
    monkeypatch.setattr(run, "Remote", Remote)
    monkeypatch.setattr(live, "Remote", Remote)
    return log


@pytest.fixture
def locked(site):
    def lock(*channels):
        jobs = {}
        families = set()
        for channel in channels:
            if channel.startswith("bm25"):
                continue
            family, unit = channel.split("_")
            families.add(family)
            name = family + ("-image" if unit in ("image", "crop") else "-text")
            source = site.remote / name / "corpus"
            dest = site.index / "gpu" / name / "corpus"
            shutil.copytree(source, dest, dirs_exist_ok=True)
            jobs[name] = {"corpus": digest(dest / "index_meta.json")}
        meta = read(site.index / "index.json")
        frozen = {
            "schema": "cardiocite-p2-freeze-v1",
            "phase": "dev",
            "channels": list(channels),
            "selected": channels[0] if len(channels) == 1 else "rrf+" + "+".join(channels),
            "parameters": meta["parameters"],
            "inputs_sha256": meta["source"],
            "index": str(site.index.relative_to(site.root)),
            "index_sha256": digest(site.index / "index.json"),
            "gpu": jobs,
        }
        frozen["integrity_sha256"] = stamp(frozen)
        write(site.root / "retrieval/FROZEN.yaml", frozen)
        return frozen

    return lock
