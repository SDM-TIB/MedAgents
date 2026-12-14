"""A local record for the demonstration, independent of the experiment harness."""

from __future__ import annotations

import json
import os
import platform
import secrets
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime

from . import IMAGE, RECORD, RIGHTS, ROOT, digest


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def commit():
    if not (ROOT / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, ensure_ascii=False, indent=2)
        f.write("\n")


@contextmanager
def run(action, parameters, extra=()):
    start = time.monotonic()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "runs" / f"demo-{action}-{stamp}-{secrets.token_hex(4)}"
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    files = [ROOT / x for x in (RIGHTS, RECORD, IMAGE)]
    files += [p for p in (ROOT / "demo").iterdir() if p.suffix in {".py", ".html"}]
    meta = {
        "version": "oa-demo-1",
        "run_id": folder.name,
        "commit": commit(),
        "started": now(),
        "python": platform.python_version(),
        "hardware": {
            "machine": platform.machine(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
        },
        "parameters": parameters,
        "seed": None,
        "model_revision": None,
        "abort": None,
        "inputs_sha256": {},
    }
    try:
        meta["inputs_sha256"] = {
            p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in [*files, *extra]
        }
        yield folder
    except BaseException as exc:
        meta["abort"] = type(exc).__name__
        raise
    finally:
        meta.update(
            finished=now(),
            seconds=time.monotonic() - start,
            outputs_sha256={p.name: digest(p.read_bytes()) for p in folder.iterdir() if p.is_file()},
        )
        write_json(folder / "manifest.json", meta)
