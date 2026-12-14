"""Verify the frozen independent judge on one disposable GPU and synthetic fixtures."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from infra.gemma import serve, worker
from infra.record import ROOT, run


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--live", action="store_true", required=True, help="start one finite GPU integration run"
    )
    cli.parse_args(argv)
    files = [
        Path(__file__),
        worker.LOCK,
        *[ROOT / "eval" / name for name in ("probe.py", "gemma.json", "judge.py", "transport.py")],
    ]
    with (
        run(
            "judge-integration", files, {"synthetic": True, "seconds": 3000}, {"judge": worker.SERVED}
        ) as folder,
        serve(folder, seconds=3000, startup_seconds=2300) as endpoint,
    ):
        endpoint.probe()
        with (folder / "test.log").open("xb") as log:
            subprocess.run(
                [sys.executable, "-m", "eval.probe", "--live", "--suite", "--provider", "gemma-vllm"],
                env={"PATH": os.defpath, "LANG": "C.UTF-8", **endpoint.env},
                cwd=ROOT,
                timeout=600,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


if __name__ == "__main__":
    main()
