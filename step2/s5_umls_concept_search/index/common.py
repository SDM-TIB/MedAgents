"""S2 · Slides 16–19 · UMLS index · Pinned inputs, paths and stage records shared by all index steps."""

import hashlib
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
# Private working folder of one run. It never belongs to the repository.
WORK = Path(os.environ.get("UMLS_WORK") or ROOT / "build/umls-work").resolve()
PROTOCOL = BASE / "protocol.md"
PROTOCOL_SHA256 = "c6af737aa1fad6e6942e47fb3f7df755768c5c70c413d42d5778685ff183dc85"
A = WORK / "artifacts"
TMP = WORK / "scratch"
I = WORK / "inputs"
MR = "1bb9833e19a8d0f2c19bd7d63eca23480a4315c206f58d1ac0c71ba3f45de8b3"
CORPUS = "4e38be6401849d5f4a429aa0b6f8ba9219c44ead5692a19199d25094c41c9f37"
FIGURES = "f52af6e7b5047cfeb79c911d273dce58abf0a95dd1e6f1ea5c4a98aad11f14e3"
SEED = 20261214
# Counts of the frozen inputs named above. A different edition must fail here, not later.
EDITION = {
    "atoms": 11039657,
    "pairs": 8737522,
    "pages": 2415,
    "units": 54014,
    "figures": 631,
    "cells": 36768,
    "confirmed_regions": 7599,
    # captions, tables, editor blocks, blank pages, placements with labels, excluded crop regions
    "coverage": (631, 1203, 135, 5, 389, 646),
}
MODELS = {
    "bioelx-nlp/bioelx_retriever": "36f43008ef1941adcc4beac844303ef0fafb0df4",
    "lion-ai/medextractor-liquid": "07bb5800a96a9626a826d717a326adf65457a21c",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def save(p, x):
    with p.open("x") as out:
        print(json.dumps(x, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2), file=out)


def load(p):
    return json.loads(p.read_bytes())


def rows(p):
    with p.open(encoding="utf-8") as f:
        for x in f:
            yield json.loads(x)


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def stage(name, parameters):
    require(WORK.is_dir(), "Set UMLS_WORK to an existing private run folder")
    folder = (
        WORK
        / "logs"
        / (name + "-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + secrets.token_hex(3))
    )
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    m = {
        "schema": "bioelx-index-v1",
        "stage": name,
        "utc": now(),
        "parameters": parameters,
        "seed": SEED,
        "revisions": MODELS,
        "study_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "local_sources": {f.name: digest(f) for f in sorted(BASE.glob("*.py"))},
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": os.cpu_count(),
        "abort": None,
        "gpu_cost_usd": 0,
        "inputs": {},
        "outputs": {},
    }
    snapshot = folder / "code"
    snapshot.mkdir(mode=0o700)
    for p in sorted(BASE.iterdir()):
        if p.is_file() and p.suffix in (".py", ".sh", ".sql"):
            shutil.copyfile(p, snapshot / p.name)
            m["local_sources"][p.name] = digest(snapshot / p.name)
    save(folder / "start.json", m)
    start = time.monotonic()
    try:
        yield m
    except BaseException as e:
        m["abort"] = type(e).__name__
        raise
    finally:
        m.update(finished=now(), seconds=round(time.monotonic() - start, 3))
        save(folder / "manifest.json", m)
