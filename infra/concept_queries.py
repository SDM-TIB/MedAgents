"""Link only the P2 development export on one finite CUDA lease. No retrieval or tuning."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

from infra import record, vast
from infra.retrieval_gpu.transport import process, synchronize, upload
from retrieval.corpus import pages_from_db
from retrieval.pipeline import _load
from retrieval.records import (
    DB,
    DEV,
    ROOT,
    checked_dir,
    digest,
    inputs,
    lock_hashes,
    read,
    require,
    verify,
    write,
)

EDITION = ROOT / "build/umls-v1"
FIGURES = ROOT / "build/figure-ocr-v1/edition/manifest.json"
SUMS = "40f5217fc7f42664b83fd0a7a8e89e20ad702eeb1bc8ebdd6e21fa9a2161a873"
PROTOCOL = "protocols/umls-dev.md"
SEED = 20261214
SCRIPTS = ("__init__", "embeddings", "linking", "query", "recognize", "texts")
HERE = Path(__file__).parent
LOCAL = HERE / "concept_link.py"
WORKER = HERE / "concept_worker.py"
SOFTWARE = (
    Path(__file__),
    LOCAL,
    WORKER,
    ROOT / PROTOCOL,
    ROOT / "infra/vast.py",
    ROOT / "infra/retrieval_gpu/transport.py",
)


def database():
    return closing(sqlite3.connect((EDITION / "index.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True))


def check_pages(db, pages):
    fields = ("doc_id", "family_id", "page_num", "image_sha256")
    observed = {
        row[0]: row[1:]
        for row in db.execute("select page_id,doc_id,family_id,page_num,image_sha256 from page")
    }
    require(
        observed == {pid: tuple(page[k] for k in fields) for pid, page in pages.items()},
        "Concept catalogue and primary catalogue differ",
    )


def manifest(source):
    verify(EDITION / "SHA256SUMS", SUMS)
    files = lock_hashes(EDITION / "SHA256SUMS")
    for name in ("index.json", "index.sqlite", "Daten/worker.json"):
        verify(EDITION / name, files[name])
    index = read(EDITION / "index.json")
    meta = index["metadata"]
    require(
        index["sha256"] == files["index.sqlite"]
        and meta["worker_manifest"] == files["Daten/worker.json"]
        and meta["corpus_sha256"] == source["files"][DB]
        and meta["figures_sha256"] == digest(FIGURES)
        and meta["role"] == "search_only"
        and meta["labels_used"] is False,
        "Unrelated or unconfirmed concept edition",
    )
    with database() as db:
        check_pages(db, pages_from_db(ROOT))
    return files


def assets(files):
    """Only these model artifacts and the anonymous matrix can leave the host."""
    worker = read(EDITION / "Daten/worker.json")
    original = worker["input"]
    require(not worker["abort"] and original["seed"] == SEED, "Index model run is incomplete")
    names = {k: v for k, v in original["hashes"].items() if k.startswith(("liquid/", "bioelx/"))}
    require(len(names) == 12, "Unexpected model release")
    for name, sha in names.items():
        require(sha == files["Daten/inputs/" + name], "Changed model artifact")
    matrix = "kb.f16.npy"
    require(worker["outputs"][matrix]["sha256"] == files["Daten/" + matrix], "Unbound alias vectors")
    local = ["Daten/" + matrix, "Daten/aliases.sqlite", "Pipeline/bioelx/setup.sh"]
    local.extend("Pipeline/bioelx/" + name + ".py" for name in SCRIPTS)
    local.extend("Daten/inputs/" + name for name in names)
    for name in local:
        path = EDITION / name
        require(path.resolve() == path, "Indirect asset")
        verify(path, files[name])
    uv = Path(shutil.which("uv") or "").resolve(strict=True)
    verify(uv, original["hashes"]["uv"])
    launch = {
        "uv": uv,
        "worker.py": WORKER,
        "setup.sh": EDITION / "Pipeline/bioelx/setup.sh",
        **{f"bioelx/{k}.py": EDITION / f"Pipeline/bioelx/{k}.py" for k in SCRIPTS},
    }
    models = {"inputs/" + k: EDITION / "Daten/inputs" / k for k in names}
    job = {
        "input": {"hashes": names, "seed": SEED, "aliases": original["aliases"]},
        "outputs": {matrix: worker["outputs"][matrix]},
    }
    return launch, models, job, original["revisions"]


def requests(queries):
    return [{"id": str(i), "text": text} for i, text in enumerate(queries.values(), 1)]


def partition(db, items, rows, labels):
    seen = set()
    for x, row in zip(items, rows, strict=True):
        previous = (-1, -1)
        for start, end, fields in row:
            require(
                type(start) is int
                and type(end) is int
                and 0 <= start < end <= len(x["text"])
                and previous < (start, end)
                and fields
                and set(fields) <= labels
                and all(type(s) in {int, float} and 0 <= s <= 1 for s in fields.values()),
                "Unverified detector offsets or scores",
            )
            previous = (start, end)
            surface = x["text"][start:end].strip().lower()
            require(surface, "Empty detector span")
            seen.add(surface)
    return sorted(n for n in seen if not db.execute("select 1 from term where surface=?", (n,)).fetchone())


class Remote:
    def __init__(self, ssh, folder):
        self.ssh, self.folder = ssh, folder
        self.workspace = "/workspace/cc-concept-" + secrets.token_hex(8)
        self.at = f"umask 077 && cd {self.workspace} && "
        self.clean = "exec env -i PATH=/usr/bin:/bin "

    def send(self, name, files):
        cmd = f"umask 077 && mkdir -m 700 {self.workspace} && " if name == "setup" else ""
        with process(
            self.ssh + [cmd + self.at + "tar -xf -"],
            self.folder / f"{name}-transfer.log",
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
        ) as proc:
            upload(proc.stdin, files)
            proc.stdin.close()
            require(proc.wait() == 0, "Transfer failed")

    def setup(self, launch, models):
        self.send("setup", launch)
        cmd = self.at + self.clean + "/bin/bash setup.sh setup >&2"
        with process(self.ssh + [cmd], self.folder / "setup.log", stdout=subprocess.DEVNULL) as proc:
            self.send("models", models)
            require(proc.wait() == 0, "Private environment installation failed")

    def stage(self, phase, inputs):
        print(f"Starting CUDA {phase}", flush=True)
        self.send(phase, inputs)
        payload = self.folder / ("requests.json" if phase == "detect" else "unknown.json")
        sha = digest(payload)
        cmd = self.at + self.clean + f"CC_PHASE={phase} CC_INPUT={sha} /bin/bash setup.sh run >&2"
        with process(self.ssh + [cmd], self.folder / f"{phase}.log", stdout=subprocess.DEVNULL) as proc:
            require(proc.wait() == 0, f"Private {phase} stage failed")
        command = self.at + f"printf '\\nCC_STREAM_READY\\n' && cat {phase}.json"
        with process(self.ssh + [command], self.folder / f"{phase}-receive.log") as proc:
            synchronize(proc.stdout)
            limit = 32 * 1024**2
            data = proc.stdout.read(limit + 1)
            require(len(data) <= limit and proc.wait() == 0, "Oversized or incomplete numerical output")
        value = json.loads(data)
        require(
            value["phase"] == phase
            and value["input_sha256"] == sha
            and value["cuda"]
            and len(value["rows"]) == len(read(payload)),
            "Unexpected numerical output",
        )
        write(self.folder / f"{phase}.json", value)
        return value["rows"]


def link(index, python, skip, live):
    source = inputs(ROOT)
    index = checked_dir(ROOT, index, "build")
    _, _, queries, _, _ = _load(ROOT, index, source)
    items = requests(queries)
    files = manifest(source)
    launch, models, job, revisions = assets(files)
    python = python.absolute()
    check = "import tokenizers; assert tokenizers.__version__ == '0.23.3'"
    subprocess.run([python, "-B", "-I", "-c", check], check=True)
    if not live:
        print(f"Inputs verified for {len(items)} development queries. No lease requested.")
        return
    params = {
        "scope": "development",
        "eligible_for_selection": False,
        "index": index.name,
        "count": len(items),
        "max_seconds": 3600,
        "device": "cuda",
        "precision": "bf16",
        "candidates": 32,
        "threshold": 0.30,
        "skip": list(skip),
        "tokenizers": "0.23.3",
    }
    paths = [
        *SOFTWARE,
        EDITION / "SHA256SUMS",
        EDITION / "index.json",
        index / "index.json",
        index / "queries.jsonl",
        FIGURES,
        ROOT / DEV,
        ROOT / DB,
    ]
    with record.run("concept-queries", paths, params, models=revisions, seed=SEED) as folder:
        write(folder / "requests.json", items)
        write(folder / "job.json", job)
        with vast.lease(folder, "concept-queries", seconds=3600, mem=22500, disk=90, skip=skip) as ssh:
            remote = Remote(ssh, folder)
            remote.setup(launch, models)
            spans = remote.stage("detect", {k: folder / k for k in ("requests.json", "job.json")})
            labels = {k[0] for k in read(EDITION / "Daten/worker.json")["fields"]}
            with database() as db:
                unknown = partition(db, items, spans, labels)
            write(folder / "unknown.json", unknown)
            print(f"{len(unknown)} unseen normalized forms", flush=True)
            if unknown:
                remote.stage(
                    "search",
                    {
                        "unknown.json": folder / "unknown.json",
                        "kb.f16.npy": EDITION / "Daten/kb.f16.npy",
                    },
                )
        require(read(folder / "released.json")["verified"] is True, "Lease release unconfirmed")
        subprocess.run([python, "-B", "-I", LOCAL, EDITION, folder], check=True)
        require(inputs(ROOT) == source, "Source edition changed")
        verify(EDITION / "index.sqlite", files["index.sqlite"])
        print("Linked all development questions", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index", type=Path, required=True)
    cli.add_argument("--link-python", type=Path, required=True, help="Local Python with tokenizers 0.23.3")
    cli.add_argument("--skip", nargs="*", type=int, default=[])
    cli.add_argument("--live", action="store_true", help="Acquire a finite GPU lease after checking inputs")
    args = cli.parse_args()
    link(args.index, args.link_python, args.skip, args.live)
