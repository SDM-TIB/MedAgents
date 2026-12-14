"""One bounded lease per model. Keep verified shards across interrupted attempts."""

import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path

from infra import record, vast
from retrieval.adapter import MODELS
from retrieval.records import ROOT, encode, require

from .artifacts import Job
from .bundle import batch, worker_files
from .transport import HERE, Remote, process, receive, synchronize


def provenance_files():
    return [*sorted(HERE.glob("*.py")), HERE / "worker.sh", Path(vast.__file__)]


@contextmanager
def _exclusive(index, family):
    directory = index / "gpu"
    require(directory.resolve() == directory, "Unsafe GPU output directory")
    directory.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(directory / f".{family}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _execute(remote, job, shadow, folder):
    stage = shadow / "gpu" / job.name
    stage.mkdir(parents=True, mode=0o700, exist_ok=False)
    started = time.monotonic()
    with (folder / f"{job.name}.jsonl").open("x", encoding="utf-8") as events:

        def accept(name, digest, size):
            job.accept(stage, name)
            events.write(
                encode(
                    {"name": name, "sha256": digest, "bytes": size, "elapsed_s": time.monotonic() - started}
                )
                + "\n"
            )
            events.flush()

        with process(remote.args("run", *job.command), folder / f"{job.name}.log") as proc:
            synchronize(proc.stdout)
            receive(proc.stdout, stage, job.expected(), accept)
            require(proc.wait() == 0, "Remote worker failed")
    print("Transfer complete", job.name, flush=True)


def execute(
    search, model, modalities=("image", "text"), *, seconds=10800, disk=140, mem=45000, skip=(), root=ROOT
):
    require(model in MODELS and modalities and len(set(modalities)) == len(modalities), "Invalid job")
    require(60 <= seconds <= 21600 and disk > 0 and mem > 0, "Invalid resource limits")
    data = batch(root, Path(search), modalities)
    spec = MODELS[model]
    with _exclusive(data.index, model):
        jobs = [Job(data, model, kind) for kind in modalities]
        pending = [j for j in jobs if not j.target.exists()]
        completed = {j.name: j.verify_complete(data.index) for j in jobs if j not in pending}
        selected = {j.kind for j in pending}
        files = {}
        if pending:
            files = worker_files(root)
            for name, path in data.files.items():
                if (
                    path.name == "queries.jsonl"
                    or path.stem in selected
                    or ("image" in selected and not name.endswith(".jsonl"))
                ):
                    files[name] = path
            for job in pending:
                files.update(job.resume_files(root))
        inputs = [
            *provenance_files(),
            data.index / "index.json",
            data.index / "gpu_jobs.json",
            data.index / "items.json",
            *files.values(),
        ]
        params = {
            "model": model,
            "index": data.index.name,
            "modalities": list(modalities),
            "seconds": seconds,
            "disk_gb": disk,
            "memory_mb": mem,
            "skipped_hosts": list(skip),
            "commands": {j.name: j.command for j in pending},
            "resume": {j.name: sorted(j.resumed) for j in pending},
        }
        with record.run("retrieval-" + model, inputs, params, {model: spec.hf_revision}) as folder:
            record.write(folder / "existing.json", completed)
            if not pending:
                print("All requested jobs already verified", flush=True)
                return folder
            shadow = data.index / "gpu" / ".attempts" / folder.name
            require(shadow.resolve() == shadow, "Unsafe staging directory")
            shadow.mkdir(mode=0o700, parents=True, exist_ok=False)
            for kind in ("queries", *selected):
                os.link(data.index / f"{kind}.jsonl", shadow / f"{kind}.jsonl")
            received = []
            failure = None
            try:
                with vast.lease(
                    folder, "retrieval-" + model, seconds=seconds, disk=disk, mem=mem, skip=skip
                ) as ssh:
                    remote = Remote(ssh, folder)
                    remote.bootstrap(files)
                    for job in pending:
                        _execute(remote, job, shadow, folder)
                        received.append(job)
            except BaseException as exc:
                failure = exc
                raise
            finally:
                # Only reconstruct after release. Preserve an earlier lease error.
                errors = []
                for job in received:
                    try:
                        record.write(folder / (job.name + ".json"), job.publish(shadow))
                    except (
                        ValueError,
                        TypeError,
                        RuntimeError,
                        LookupError,
                        ArithmeticError,
                        OSError,
                        EOFError,
                    ) as exc:
                        record.write(folder / (job.name + "-abort.json"), {"error": type(exc).__name__})
                        if failure is not None:
                            failure.add_note(f"{job.name} verification also failed ({type(exc).__name__})")
                        else:
                            errors.append(exc)
                if errors:
                    raise ExceptionGroup("Downloaded output verification failed", errors)
            return folder
