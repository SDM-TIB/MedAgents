"""Private host adapter. Docker gets only a Unix socket, never the Modal token."""
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socketserver
import threading
import time

import modal

HERE = Path(__file__).resolve().parent
INDEX = Path(os.environ["CC_INDEX"])
PAGES = {item["page_id"]: item["image_sha256"] for item in json.loads(
    (INDEX / "items.json").read_text()).values()}
LOCK = threading.Lock()
engine = None
last_use = 0.0


def invoke(text=None, k=1):
    global engine, last_use
    with LOCK:
        # Only the activation handshake needs a real warm-up. Follow-up sockets
        # can reuse a recent successful handshake or search.
        if text is None and time.monotonic() - last_use < 60 and engine is not None:
            return
        if engine is None:
            engine = modal.Cls.from_name("cardiocite-p2", "Search")()
        try:
            result = engine.query.remote(text, k)
            last_use = time.monotonic()
            return result
        except Exception:
            engine = None
            raise


def search(req):
    query, k = req["query"], req["k"]
    if not isinstance(query, str) or not query.strip() or type(k) is not int or not 1 <= k <= 10:
        raise ValueError("Invalid request")
    hits = invoke(query, k)
    if not isinstance(hits, list) or not 1 <= len(hits) <= k:
        raise ValueError("Invalid results")
    seen = set()
    for rank, hit in enumerate(hits, 1):
        image = hit["image_sha256"]
        if (set(hit) != {"rank","image_sha256","score","page_id"} or hit["rank"] != rank
                or PAGES[hit["page_id"]] != image or image in seen or not math.isfinite(hit["score"])):
            raise ValueError("Invalid ranking")
        seen.add(image)
    return hits


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        invoke()
        self.wfile.write(b"READY\n")
        for _ in range(12):
            line = self.rfile.readline(65537)
            if not line or len(line) > 65536:
                return
            hits = search(json.loads(line))
            self.wfile.write(json.dumps(hits).encode() + b"\n")


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def handle_error(self, *args):
        import sys
        print("Retrieval failed:", sys.exc_info()[0].__name__, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    directory = Path(os.environ.get("CC_SOCKET_DIR", HERE / ".local/socket"))
    directory.mkdir(mode=0o700, exist_ok=True, parents=True)
    guard = (directory / "lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = directory / "search.sock"
    path.unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: exit(0))
    try:
        with Server(str(path), Handler) as server:
            server.serve_forever()
    finally:
        path.unlink(missing_ok=True)
