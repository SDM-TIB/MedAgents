"""Build the SQLite portion during a pending, independently checksummed matrix transfer.

Input must be the current finite job. No network, evaluation, or publish operation occurs here.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .assemble import assemble
from .common import TMP, WORK, A, digest, load, require, save, stage
from .linking import connect
from .verify import consistency, numeric, rejoin


def run(d):
    require(
        d.parent == WORK and d.name.startswith("lease-") and not (d / "released.json").exists(),
        "expected active lease",
    )
    files = d / "result"
    limit = time.monotonic() + 2100

    def await_file(f, sha=None):
        while time.monotonic() < limit:
            if f.exists() and f.stat().st_size > 0 and (sha is None or digest(f) == sha):
                return f
            if (d / "released.json").exists() and not (WORK / "gpu.json").exists() and not f.exists():
                raise RuntimeError("No result from released lease")
            time.sleep(2)
        raise TimeoutError("job limit")

    with stage(
        "assemble_overlapped",
        {
            "aliases": 32,
            "vote": "binary per image and concept",
            "matrix_verification": "independent, still required",
        },
    ) as log:
        f = await_file(files / "worker.json")
        raw = load(f)
        require(not raw["abort"] and raw["input"] == load(d / "job.json"), "unfinished worker")
        for n, s in raw["outputs"].items():
            if n != "kb.f16.npy":
                await_file(files / n, s["sha256"])
        require(load(files / "pilot.json")["passed"], "pilot")
        assemble(TMP / time.strftime("assembly-%Y%m%dT%H%M%SZ.sqlite", time.gmtime()), log, files)

    def validate_sources():
        db = connect(A / "index.sqlite")
        try:
            src = rejoin(db)
            print("Source rejoin passed", src, flush=True)
            checks = consistency(db)
            return src, checks
        finally:
            db.close()

    with (
        stage("verify_overlapped", {"all_products": True, "absolute_tolerance": 0.00003}) as log,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        idx = load(A / "index.json")
        require(digest(A / "index.sqlite") == idx["sha256"], "database checksum")
        log["inputs"].update({"index.sqlite": idx["sha256"], "worker.json": digest(f)})
        link_job = pool.submit(validate_sources)
        deadline = time.monotonic() + 1500
        while not (WORK / "gpu.json").exists() and time.monotonic() < deadline:
            if link_job.done():
                link_job.result()
            time.sleep(2)
        final = load(WORK / "gpu.json")
        require(
            final["manifest"] == digest(f)
            and final["lease"] == d.name
            and load(d / "released.json")["verified"],
            "worker release",
        )
        for n, h in raw["outputs"].items():
            require((files / n).stat().st_size == h["bytes"], "size")
            log["inputs"][n] = h["sha256"]
        with ThreadPoolExecutor(max_workers=1) as independent:
            hash_job = independent.submit(digest, files / "kb.f16.npy")
            vectors = numeric(files, raw)
            require(hash_job.result() == raw["outputs"]["kb.f16.npy"]["sha256"], "kb checksum")
        sources, checks = link_job.result()
        result = {
            "sha256": idx["sha256"],
            "integrity": checks,
            "sources": sources,
            "vector_checks": vectors,
        }
        save(A / "verification.json", result)
        log["outputs"]["verification.json"] = digest(A / "verification.json")
        print("Verification complete", result, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(strict=True))
