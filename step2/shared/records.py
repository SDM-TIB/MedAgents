"""S2 · Shared · Private, append-only P2 run folders and explicit input checks.

The sealed question lock from S6 still names its files by their archive paths
(benchmark/dev.jsonl, corpus/*.tsv). LOCK_KEY maps each repository path to that name,
so the lock itself stays byte-identical.
"""

import json
import os
import platform
import re
import secrets
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261213
DB = "build/corpus/corpus.sqlite"
DEV = "step1/s6_question_set/dev.jsonl"
LOCK = "step1/s6_question_set/LOCK.sha256"
PROTOCOL = "protocols/P2.md"
SIDECAR = "protocols/P2-repo.sha256"
CATALOG = (
    "step1/s2_document_families/families.tsv",
    "step1/s1_split_dedup/documents.tsv",
    "step1/s1_split_dedup/pages.tsv",
)
LOCK_KEY = {
    DEV: "benchmark/dev.jsonl",
    "step1/s6_question_set/test.jsonl": "benchmark/test.jsonl",
    **{path: "corpus/" + Path(path).name for path in CATALOG},
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def encode(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def stamp(obj) -> str:
    return sha256(encode(obj).encode()).hexdigest()


def write(path: Path, obj) -> None:
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def write_rows(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(encode(row) + "\n")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def code_hashes() -> dict:
    src = ROOT / "step2"
    # Stored study runs under records/ and the per-experiment view under results/ are data, not search code.
    paths = sorted(p for p in src.rglob("*.py") if not {"tests", "records", "results"} & set(p.parts))
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def require(condition, message: str):
    if not condition:
        raise ValueError(message)


def verify(path: Path, sha: str):
    require(path.is_file() and digest(path) == sha, f"Missing or changed input: {path.name}")


def checked_dir(root: Path, path: Path, base: str) -> Path:
    """Only direct children of the project's private build/ or runs/ tree."""
    path = (root / path).resolve()
    require(
        path.parent == (root / base).resolve() and path.name.startswith("search-"), "Unexpected P2 path"
    )
    require(path.is_dir(), "Missing P2 directory")
    return path


def lock_hashes(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        require(match is not None, "Invalid sha256sum line")
        sha, name = match.groups()
        name = name.removeprefix("./")
        require(name not in result, "Duplicate lock entry")
        result[name] = sha
    return result


def protocol_inputs(root: Path) -> dict:
    """Context generation may run before questions exist. Its cache is content addressed."""
    protocol = lock_hashes(root / SIDECAR)
    verify(root / PROTOCOL, protocol.get(PROTOCOL))
    code = code_hashes()
    for path in code.keys() & protocol.keys():
        require(code[path] == protocol[path], f"Changed P2 code: {path}")
    return {
        "files": {name: digest(root / name) for name in (*CATALOG, PROTOCOL, SIDECAR)},
        "code": code,
    }


def corpus_inputs(root: Path) -> dict:
    source = protocol_inputs(root)
    require(not Path(str(root / DB) + "-wal").exists(), "Checkpoint SQLite before P2")
    source["files"][DB] = digest(root / DB)
    return source


def inputs(root: Path) -> dict:
    """Read only allowlisted files. Never traverse a benchmark lock generically."""
    lock = lock_hashes(root / LOCK)
    for name in (DEV, *CATALOG):
        path = root / name
        require(not path.is_symlink() and path.resolve() == path, "Indirect benchmark or catalog input")
        verify(path, lock.get(LOCK_KEY[name]))
    dev = lock[LOCK_KEY[DEV]]
    require(lock.get("benchmark/test.jsonl") not in (None, dev), "Missing or identical holdout digest")
    source = corpus_inputs(root)
    source["files"].update({LOCK: digest(root / LOCK), DEV: dev})
    require(all(source["files"][name] == lock[LOCK_KEY[name]] for name in CATALOG), "Catalog changed")
    return source


def utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def run(root: Path, phase: str, params: dict, hashes: dict):
    name = "search-" + phase + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = root / "runs" / (name + "-" + secrets.token_hex(4))
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    meta = {
        "schema": "cardiocite-p2-v1",
        "phase": phase,
        "run_id": folder.name,
        "commit": commit,
        "seed": SEED,
        "started": utc(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "parameters": params,
        "inputs_sha256": hashes,
        "abort": None,
    }
    write(folder / "start.json", meta)
    start = time.monotonic()
    try:
        yield folder
    except BaseException as exc:
        meta["abort"] = type(exc).__name__
        raise
    finally:
        meta.update(
            seconds=time.monotonic() - start,
            finished=utc(),
            outputs_sha256={p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()},
        )
        write(folder / "manifest.json", meta)
