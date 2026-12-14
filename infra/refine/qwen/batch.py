"""Run two independent arms in parallel under a single live search service."""

import os
import subprocess
import time
from pathlib import Path

from eval.core import require
from infra.refine.qwen.session import LOCATOR
from infra.retrieval_gpu.client import COMMAND


def commands():
    native = Path("build/harness-env/venv/bin/python")
    require(
        native.is_file() and os.environ.get(LOCATOR) and os.environ.get(COMMAND),
        "Use the private session controller and the live search service",
    )
    run = [str(native), "-Bu", "-m", "infra.refine.experiment", "--live"]
    return (
        [*run, "--role", "open", "--jobs", "7"],
        [*run, "--role", "astra", "--jobs", "5"],
    )


def pair():
    """Compare two writing instructions without starting another search or model server."""
    open_run, frontier_run = commands()
    start = time.monotonic()
    with subprocess.Popen([*open_run, "--focused"]) as agent:
        subprocess.run(frontier_run, check=True)
        subprocess.run([*frontier_run, "--focused"], check=True)
        require(not agent.wait(), "Open arm failed")
    # Leave room for setup, a long tail and shutdown in the finite 4160 s search lease.
    if time.monotonic() - start <= 1650:
        subprocess.run(open_run, check=True)
    else:
        print("Insufficient time for the optional open arm with the original wording", flush=True)


if __name__ == "__main__":
    pair()
