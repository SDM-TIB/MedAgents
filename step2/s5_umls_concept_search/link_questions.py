"""S2 · Slides 16–19 · Link the development questions to UMLS concepts. No search, no tuning.

Two numerical phases run on one local CUDA GPU in a private work folder:
  detect  MedExtractor Liquid marks medical mentions in each question (threshold 0.30)
  search  BioELX Retriever embeds forms not yet in the index and finds the 32 nearest names
The licensed vocabulary and all decisions stay on the host (link_resolve.py). Seed 20261214.
Run: python -m step2.s5_umls_concept_search.link_questions --index build/search-prepare-… \
       --worker-python .venv-umls/bin/python --link-python .venv-umls/bin/python [--live]
"""

from __future__ import annotations

import argparse
import os
import secrets
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

from step2.s4_combined_search.run_comparison import _load
from step2.s5_umls_concept_search import run_record as record
from step2.shared.corpus import pages_from_db
from step2.shared.records import (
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
LOCAL = HERE / "link_resolve.py"
WORKER = HERE / "link_worker.py"
SOFTWARE = (
    Path(__file__),
    LOCAL,
    WORKER,
    ROOT / PROTOCOL,
    *(HERE / "index" / f"{name}.py" for name in SCRIPTS),
)
# The study run recorded its software under the archive's names; protocols/umls-dev.sha256 holds them.
STUDY_SOFTWARE = (
    "infra/concept_queries.py",
    "infra/concept_link.py",
    "infra/concept_worker.py",
    PROTOCOL,
    "infra/vast.py",
    "infra/retrieval_gpu/transport.py",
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
    """The model artifacts and the anonymous name matrix of the index run, verified by digest."""
    worker = read(EDITION / "Daten/worker.json")
    original = worker["input"]
    require(not worker["abort"] and original["seed"] == SEED, "Index model run is incomplete")
    names = {k: v for k, v in original["hashes"].items() if k.startswith(("liquid/", "bioelx/"))}
    require(len(names) == 12, "Unexpected model release")
    for name, sha in names.items():
        require(sha == files["Daten/inputs/" + name], "Changed model artifact")
    matrix = "kb.f16.npy"
    require(worker["outputs"][matrix]["sha256"] == files["Daten/" + matrix], "Unbound alias vectors")
    for name in ["Daten/" + matrix, "Daten/aliases.sqlite", *("Daten/inputs/" + n for n in names)]:
        path = EDITION / name
        require(path.resolve() == path, "Indirect asset")
        verify(path, files[name])
    models = {"inputs/" + k: EDITION / "Daten/inputs" / k for k in names}
    job = {
        "input": {"hashes": names, "seed": SEED, "aliases": original["aliases"]},
        "outputs": {matrix: worker["outputs"][matrix]},
    }
    return models, job, original["revisions"]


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


class Local:
    """One private work folder. Model files are linked read-only, results are checked by digest."""

    def __init__(self, folder, python, models):
        self.folder, self.python = folder, python
        self.work = ROOT / "build" / ("concept-work-" + secrets.token_hex(8))
        self.work.mkdir(mode=0o700)
        for name, path in models.items():
            target = self.work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path)

    def close(self):
        shutil.rmtree(self.work)

    def stage(self, phase, files):
        print(f"Starting CUDA {phase}", flush=True)
        for name, path in files.items():
            shutil.copyfile(path, self.work / name)
        payload = self.folder / ("requests.json" if phase == "detect" else "unknown.json")
        sha = digest(payload)
        env = {
            "PATH": os.environ["PATH"],
            "PYTHONPATH": str(ROOT),
            "CC_PHASE": phase,
            "CC_INPUT": sha,
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
        with (self.folder / f"{phase}.log").open("x") as log:
            done = subprocess.run([self.python, "-B", WORKER], cwd=self.work, env=env, stdout=log, stderr=log)
        require(done.returncode == 0, f"Private {phase} stage failed")
        value = read(self.work / f"{phase}.json")
        require(
            value["phase"] == phase
            and value["input_sha256"] == sha
            and value["cuda"]
            and len(value["rows"]) == len(read(payload)),
            "Unexpected numerical output",
        )
        write(self.folder / f"{phase}.json", value)
        return value["rows"]


def link(index, worker_python, link_python, live):
    source = inputs(ROOT)
    index = checked_dir(ROOT, index, "build")
    _, _, queries, _, _ = _load(ROOT, index, source)
    items = requests(queries)
    files = manifest(source)
    models, job, revisions = assets(files)
    check = "import tokenizers; assert tokenizers.__version__ == '0.23.3'"
    subprocess.run([link_python.absolute(), "-B", "-I", "-c", check], check=True)
    if not live:
        print(f"Inputs verified for {len(items)} development queries. No GPU work started.")
        return
    params = {
        "scope": "development",
        "eligible_for_selection": False,
        "index": index.name,
        "count": len(items),
        "device": "cuda",
        "precision": "bf16",
        "candidates": 32,
        "threshold": 0.30,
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
        local = Local(folder, worker_python.absolute(), models)
        try:
            spans = local.stage("detect", {k: folder / k for k in ("requests.json", "job.json")})
            labels = {k[0] for k in read(EDITION / "Daten/worker.json")["fields"]}
            with database() as db:
                unknown = partition(db, items, spans, labels)
            write(folder / "unknown.json", unknown)
            print(f"{len(unknown)} unseen normalized forms", flush=True)
            if unknown:
                local.stage(
                    "search",
                    {"unknown.json": folder / "unknown.json", "kb.f16.npy": EDITION / "Daten/kb.f16.npy"},
                )
        finally:
            local.close()
        subprocess.run([link_python.absolute(), "-B", "-I", LOCAL, EDITION, folder, ROOT], check=True)
        require(inputs(ROOT) == source, "Source edition changed")
        verify(EDITION / "index.sqlite", files["index.sqlite"])
        print("Linked all development questions", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index", type=Path, required=True)
    cli.add_argument("--worker-python", type=Path, required=True, help="CUDA environment of index/setup.sh")
    cli.add_argument("--link-python", type=Path, required=True, help="Local Python with tokenizers 0.23.3")
    cli.add_argument("--live", action="store_true", help="Run the two CUDA phases after checking inputs")
    args = cli.parse_args()
    link(args.index, args.worker_python, args.link_python, args.live)
