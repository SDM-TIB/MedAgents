"""Rebuild the public CardioCite analyses locally. No credentials or model calls."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "demo/audit"
TEST = ROOT / "03_retrieval/test_evaluation"
LABELS = ROOT / "02_benchmark_construction/complexity_judging"
LAYOUT = {
    "uv.lock": "protocols/environment/uv.lock",
    "pyproject.toml": "protocols/environment/pyproject.toml",
    "step1/s6_question_set": "02_benchmark_construction/question_set",
    "step1": "01_corpus_construction",
    "step2": "03_retrieval/search",
    "step3": "04_cardiocite/harness",
    "step4": "04_cardiocite/skills",
    "step5": "05_evaluation/correctness",
    "study_support": "05_evaluation/study_support",
}


def source(path):
    """Translate a study path without changing archived protocols or hashes."""
    path = Path(path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(path)
    for old, new in LAYOUT.items():
        if path.is_relative_to(old):
            return ROOT / new / path.relative_to(old)
    return ROOT / path


def prepare(dest, full=False):
    """Build an isolated study layout using only the public file inventory."""
    dest.mkdir(parents=True, exist_ok=False)
    paths = (ROOT / "docs/study-files.txt").read_text().splitlines()
    for name in paths:
        if not full and "/source1_brink/upstream/" in name:
            continue
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source(name), target)
    for lock in (dest / "protocols").glob("*-repo.sha256"):
        for line in lock.read_text().splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256((dest / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Protocol mismatch in {name}")


def run(out, full=False):
    if not __debug__:
        raise ValueError("Run without -O to retain validation")
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    study = out / "study"
    prepare(study, full)
    commands = []

    def execute(label, cwd, *args):
        print(f"Running {label}", flush=True)
        commands.append(label)
        with (out / (label + ".log")).open("x", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-X", "utf8", *args], cwd=cwd,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    execute("correctness", study, "-m", "step5.s3_correctness.replay")
    execute("retrieval", TEST, "evaluate.py", out / "retrieval")
    execute("validate", TEST, "check.py", out / "retrieval")
    for name in ["per_question.csv", "top10.csv", "scores.csv"]:
        if (out / "retrieval" / name).read_bytes() != (TEST / "outputs" / name).read_bytes():
            raise ValueError(name)
    for name in ("pairs", "weighting", "budget", "intervals", "control"):
        execute(name, AUDIT, name + ".py", study, out / name)
    if json.loads((out / "pairs/counts.json").read_text()) != json.loads((AUDIT / "counts.json").read_text()):
        raise ValueError("Paired retrieval counts changed")
    execute("classes", AUDIT, "classes.py")
    execute("recount", AUDIT, "recount.py", out / "weighting/heatmap.csv")
    for name in ("heatmap.csv", "weighting.csv"):
        if (out / "weighting" / name).read_bytes() != (ROOT / "05_evaluation/figures" / name).read_bytes():
            raise ValueError(f"Figure data changed in {name}")
    if full:
        execute("judging", LABELS, "check_release.py")
        execute("supplement", TEST, "supplement.py", out / "retrieval")
        if (out / "retrieval/paired.csv").read_bytes() != (TEST / "outputs/paired.csv").read_bytes():
            raise ValueError("Paired comparisons changed")
        execute("heatmaps", TEST, "heatmaps.py", out / "retrieval/per_question.csv", out / "figures")
        execute("check_heatmaps", TEST, "check_heatmaps.py", out / "retrieval/per_question.csv", out / "figures")
    record = dict(python=platform.python_version(), platform=platform.platform(), seconds=time.monotonic()-started,
                  seed=20261213, inputs=json.loads((AUDIT / "inputs.json").read_text()),
                  commands=commands, model_calls=0, cost_usd=0, study_revision="eef883fe8c3f48c6068ef7821c21bb0b78f38c06")
    (out / "replay.json").write_text(json.dumps(record, indent=2))
    print((out / "correctness.log").read_text().strip())
    print(f"Verified public results in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for all results")
    parser.add_argument("--full", action="store_true", help="Include the upstream archive, judging and heatmaps")
    opts = parser.parse_args()
    run(opts.out.resolve(), opts.full)
