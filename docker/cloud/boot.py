"""Load the immutable private corpus, then start the bridge and app."""
from pathlib import Path
import hashlib, os, tarfile, threading
import subprocess
import time
import httpx
import ipguard
from vertex import token


def assets():
    archive=Path("/tmp/corpus.tar.gz")
    bucket=os.environ["CC_BUCKET"]
    digest=hashlib.sha256()
    with httpx.stream("GET",f"https://storage.googleapis.com/{bucket}/corpus.tar.gz",
                      headers={"Authorization":"Bearer "+token()},timeout=75,trust_env=False) as response:
        response.raise_for_status()
        with archive.open("wb") as target:
            for chunk in response.iter_bytes():
                digest.update(chunk)
                target.write(chunk)
    if digest.hexdigest()!=os.environ["CC_CORPUS_SHA256"]:
        raise RuntimeError("Archive digest mismatch")
    with tarfile.open(archive) as source:
        for item in source:
            if not item.isfile() or not item.name.startswith(("build/","data/images/")):
                raise RuntimeError("Unexpected archive member")
        source.extractall("/app",filter="data")
    archive.unlink()


def feeds():
    try:
        ipguard.refresh(Path("/reviewer/feeds.json"))
    except Exception:
        print("Reviewer protection unavailable",flush=True)


if __name__=="__main__":
    feed_task=threading.Thread(target=feeds)
    feed_task.start()
    assets()
    feed_task.join()
    bridge=subprocess.Popen(["/modal/bin/python","modal_bridge.py"],
                            env=dict(os.environ,MODAL_CONFIG_PATH="/run/modal/config.toml",CC_SOCKET_DIR="/search"))
    def monitor():
        bridge.wait()
        os._exit(1)
    threading.Thread(target=monitor,daemon=True).start()
    # Cloud Run starts routing as soon as the port opens. Bind only after
    # the Unix socket exists, without reserving a GPU during startup.
    for _ in range(300):
        if Path("/search/search.sock").is_socket():
            break
        time.sleep(0.1)
    else:
        raise RuntimeError("Search bridge startup timeout")
    import uvicorn
    uvicorn.run("server:app",host="0.0.0.0",port=int(os.environ.get("PORT","8080")),access_log=False,proxy_headers=False)
