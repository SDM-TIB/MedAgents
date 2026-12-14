"""Verify surviving visual editor programs after an operator interruption.

Never assign a completion time to an interrupted run or silently drop a partial page.
Run from the checkout recorded for the interrupted run. Retain all original files.
"""

import argparse
import hashlib
import json
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

from corpus.pipeline.materialize import (
    BACKUP, DB, READINGS, inspect, load, require, run_path,
)
from infra.record import ROOT, now, sha, write


def verify_input(commit, name, digest):
    require(Path(name).is_relative_to(".") and ".." not in Path(name).parts, "input path")
    data = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=ROOT)
    require(hashlib.sha256(data).hexdigest() == digest, f"revision mismatch {name}")


def seal(run_id):
    folder = run_path(run_id)
    meta = load(folder / "start.json")
    require("-reconcile-" in run_id and meta["run_id"] == run_id, "unexpected run")
    for name in ("manifest.json", "summary.json", "cutoff.json"):
        require(not (folder / name).exists(), "already closed")
    for name, value in meta["inputs_sha256"].items():
        verify_input(meta["commit"], name, value)
    src = BACKUP if BACKUP.exists() else DB
    with closing(sqlite3.connect(src.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = {r["image_sha256"]: dict(r) for r in db.execute("SELECT * FROM pages")}
    all_keys, verified = set(), set()
    stats = dict(ok=0, failed=0, figures=0, with_flags=0, interrupted=True)
    for line in (folder / "outcomes.jsonl").read_text().splitlines():
        result = json.loads(line)
        key = result["image_sha256"]
        require(key in rows and key not in all_keys, "unidentified or duplicate attempt")
        all_keys.add(key)
        if "error" in result:
            stats["failed"] += 1
            continue
        data, _ = inspect(rows[key], locked=False)
        require(data["run_id"] == run_id, "wrong origin")
        require(result["figures"] == len(data["figures"]), "figure count")
        require(result["flags"] == len(data["flags"]), "flag count")
        stats["ok"] += 1
        stats["figures"] += result["figures"]
        stats["with_flags"] += bool(result["flags"])
        verified.add(key)
    owned = {p.stem for p in READINGS.glob("*.json") if load(p)["run_id"] == run_id}
    require(verified == owned == {p.parent.name for p in folder.glob("*/derived.json")},
            "dangling visual decision")
    unlogged = sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name not in all_keys)
    cutoff = dict(
        reason="Operator stopped hosted processing. Elapsed time and in-flight calls are unknown.",
        unlogged_directories=unlogged, checked_derivations=len(verified),
        sealer_sha256=sha(__file__), sealed_at=now(),
    )
    write(folder / "cutoff.json", cutoff)
    stats["processed"] = len(all_keys)
    write(folder / "summary.json", stats)
    files = {str(f.relative_to(folder)): sha(f) for f in sorted(folder.rglob("*"))
             if f.is_file() and not f.is_symlink()}
    meta.update(abort="OperatorStop", finished=None, seconds=None,
                sealed_at=cutoff["sealed_at"], outputs_sha256=files)
    write(folder / "manifest.json", meta)
    for key in verified:
        inspect(rows[key], locked=True)
    print(stats, "logged files", len(files), "other directories", len(unlogged))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    seal(parser.parse_args().run_id)
