"""One local search request. This client has no model or vendor dependencies."""

import json
import os
import socket
import stat
from pathlib import Path

LOOPBACK = "127.0.0.1"
CONNECTION = "CARDIOCITE_RETRIEVAL_CONNECTION"
COMMAND = "CARDIOCITE_RETRIEVAL_CMD"
LIMIT = 65536


def search(query: str, k=10, *, connection=None, language=None, timeout=115):
    locator = connection or os.environ.get(CONNECTION)
    if not locator:
        raise RuntimeError("No active retrieval command")
    path = Path(locator)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("Invalid private endpoint file")
        config = json.loads(stream.read(4096))
    request = {"query": query, "k": k, "language": language, "token": config["token"]}
    line = json.dumps(request, ensure_ascii=False).encode() + b"\n"
    if len(line) > LIMIT:
        raise ValueError("Query exceeds the transport limit")
    with socket.create_connection((LOOPBACK, int(config["port"])), timeout=timeout) as sock:
        sock.sendall(line)
        with sock.makefile("rb") as reader:
            answer = reader.readline(LIMIT + 1)
    if not answer.endswith(b"\n") or len(answer) > LIMIT:
        raise RuntimeError("Incomplete retrieval response")
    result = json.loads(answer)
    if result == {"error": "search_failed"}:
        raise RuntimeError("Private retrieval request failed")
    if not isinstance(result, list):
        raise TypeError("Invalid retrieval response")
    return result
