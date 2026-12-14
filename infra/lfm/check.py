"""One bounded integration test of the actual LFM3-VL weights in Pi on synthetic tasks."""

import argparse
import contextlib
import os
import subprocess
from pathlib import Path

from infra.lfm import serve
from infra.record import ROOT, run, write


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--live", action="store_true", required=True, help="start one finite GPU integration run"
    )
    cli.parse_args(argv)
    py = ROOT / "build/harness-env/venv/bin/python"
    case = ROOT / "agent/harness/tests/test_live.py"
    args = [
        str(py),
        "-m",
        "pytest",
        "-q",
        str(case),
        "-m",
        "live",
        "-k",
        "lfm3",
        "--disable-warnings",
        "--tb=short",
    ]
    if not py.is_file():
        raise FileNotFoundError("Run agent/harness/setup.sh first.")
    with (
        run(
            "lfm-integration",
            [
                Path(__file__),
                case,
                ROOT / "agent/models/lfm3.yaml",
                ROOT / "agent/harness/budget.yaml",
                ROOT / "agent/harness/adapters/pi.py",
                ROOT / "infra/lfm/checkpoint.json",
            ],
            {"synthetic": True, "tests": "lfm3", "seconds": 3300},
            {"generator": "LiquidAI/LFM3-VL-2B"},
        ) as folder,
        serve(folder, seconds=3300, skip=(43571,)) as server,
    ):
        server.probe()
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "USER") if k in os.environ}
        before = set((ROOT / "runs").glob("harness-live-*"))
        with (
            (folder / "integration.log").open("xb") as log,
            subprocess.Popen(
                args,
                cwd=ROOT,
                env={**env, **server.env, "CARDIOCITE_LIVE": "1"},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            ) as proc,
        ):
            try:
                rc = proc.wait(timeout=2000)
            finally:
                if proc.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, 9)
        write(
            folder / "result.json",
            {
                "status": rc,
                "harness_runs": sorted(
                    p.name for p in set((ROOT / "runs").glob("harness-live-*")) - before
                ),
            },
        )
        if rc:
            raise RuntimeError("inspect the native integration test")


if __name__ == "__main__":
    main()
