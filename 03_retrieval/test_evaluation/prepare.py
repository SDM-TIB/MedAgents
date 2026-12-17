"""Fresh inference on a single local CUDA device with the P2 study assets."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from step2.s5_umls_concept_search import link_questions as link

here = Path(__file__).resolve().parent
work = Path(sys.argv[1]).absolute()
work.mkdir(mode=0o700, parents=True, exist_ok=False)
(work / "emb").mkdir()
questions = list(
    map(
        json.loads,
        (here.parents[1] / "02_benchmark_construction/complexity_judging/inputs/testset.jsonl").read_text().splitlines(),
    )
)
items = link.requests({q["question_id"]: q["question"] for q in questions})
assert items == link.read(here / "inputs/requests.json")
link.write(work / "requests.json", items)
shutil.copyfile(work / "requests.json", work / "emb/requests.json")


def run(script, folder, *args):
    subprocess.run([sys.executable, here / script, *args], cwd=folder, check=True)


run("encode.py", work / "emb")
link.EDITION = (Path(os.environ.get("P2_DATA", link.ROOT)) / "build/umls-v1").resolve()
models, job, _ = link.assets(link.lock_hashes(link.EDITION / "SHA256SUMS"))
link.write(work / "job.json", job)
local = link.Local(work, Path(sys.executable), models)
try:
    spans = local.stage("detect", {k: work / k for k in ("requests.json", "job.json")})
    labels = {k[0] for k in link.read(link.EDITION / "Daten/worker.json")["fields"]}
    with link.database() as db:
        unknown = link.partition(db, items, spans, labels)
    link.write(work / "unknown.json", unknown)
    if unknown:
        shutil.copyfile(work / "unknown.json", local.work / "unknown.json")
        run("concept_vectors.py", local.work)
        shutil.copyfile(local.work / "aliases.npz", work / "aliases.npz")
        run("concept_neighbors.py", work, work, link.EDITION / "Daten/kb.f16.npy")
finally:
    local.close()
subprocess.run(
    [sys.executable, "-I", link.LOCAL, link.EDITION, work, link.ROOT], check=True
)
