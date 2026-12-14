"""Remote producer. Stream completed shards during a job, metadata last."""

import hashlib
import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

BLOCK = 1024 * 1024


def send(root: Path, path: Path, sink):
    if not stat.S_ISREG(path.lstat().st_mode) or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Non-regular output")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        header = {
            "name": path.relative_to(root).as_posix(),
            "size": path.stat().st_size,
            "sha256": checksum,
        }
        sink.write(json.dumps(header).encode() + b"\n")
        shutil.copyfileobj(stream, sink, length=BLOCK)
        sink.flush()


def produce(arguments: list[str], sink):
    if arguments[:4] != ["python3", "-m", "retrieval.gpu.worker", "run"]:
        raise ValueError("Unexpected job")
    output = Path(arguments[arguments.index("--output-dir") + 1])
    if output.is_absolute() or ".." in output.parts:
        raise ValueError("Unexpected output tree")
    late = arguments[arguments.index("--model") + 1] == "pplx-embed-v2-late-9b"
    shards = output / "shards"
    seen = set(shards.glob("*/shard_*/shard_meta.json"))
    names = ("ids.jsonl", "tokens.npy", "offsets.npy") if late else ("ids.jsonl", "embeddings.npy")

    def snapshot():
        for marker in sorted(shards.glob("*/shard_*/shard_meta.json")):
            if marker in seen:
                continue
            for name in names:
                send(output, marker.parent / name, sink)
            send(output, marker, sink)
            seen.add(marker)

    proc = subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=sys.stderr, stderr=sys.stderr)
    try:
        while proc.poll() is None:
            snapshot()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                continue
        snapshot()
        if proc.returncode:
            return proc.returncode
        # The host concatenates the verified shard matrices and checks them
        # against the worker's merged SHA-256, avoiding a second matrix transfer.
        for role in ("corpus", "queries"):
            for name in ("ids.jsonl", "index_meta.json") + (("offsets.npy",) if late else ()):
                send(output, output / role / name, sink)
        for name in ("rankings.jsonl", "manifest.json"):
            send(output, output / name, sink)
        sink.write(b'{"finished":true}\n')
        sink.flush()
        return 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    raise SystemExit(produce(sys.argv[1:], sys.stdout.buffer))
