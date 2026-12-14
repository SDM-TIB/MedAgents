"""Export local reports from exactly the measurements used by the results deck.

Only verified primary inputs and the registered development reuse are accepted.
PDF generation is optional and uses an existing local TeX installation.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from eval.core import ROOT, require, sha, write

from . import build, manuscript, measurements, review_guide, technical


def compile_pdf(folder, name, as_of):
    import pymupdf

    executable = shutil.which("pdflatex")
    require(executable, "A local pdflatex installation is required for PDF export")
    time = datetime.combine(as_of, datetime.min.time(), tzinfo=UTC)
    env = {
        **os.environ,
        "SOURCE_DATE_EPOCH": str(int(time.timestamp())),
        "TZ": "UTC",
        "FORCE_SOURCE_DATE": "1",
    }
    with TemporaryDirectory(dir=folder) as temp:
        job = Path(temp)
        source = name + ".tex"
        shutil.copyfile(folder / source, job / source)
        for _ in range(3):
            run = subprocess.run(
                [executable, "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", source],
                env=env,
                check=False,
                cwd=job,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=180,
                stdin=subprocess.DEVNULL,
            )
            if run.returncode:
                raise RuntimeError(
                    f"Local typesetting failed for {name}\n"
                    + run.stdout.decode("utf-8", errors="replace")[-1100:]
                )
        log = (job / f"{name}.log").read_text(errors="replace")
        require(
            not re.search(
                r"undefined references|citation .+ undefined|Rerun to get|Overfull \\hbox|Missing character:",
                log,
                re.IGNORECASE,
            ),
            f"Incomplete references or text overflow in {name}",
        )
        pdf = job / f"{name}.pdf"
        with pymupdf.open(pdf) as doc:
            count = len(doc)
            require(count > 0 and all(p.get_text().strip() for p in doc), f"Blank pages in {name}")
            require(name != "manuscript" or count <= 4, "Manuscript exceeds four pages")
            for page in doc:
                require(
                    all(
                        x0 >= -0.1
                        and x1 <= page.rect.width + 0.1
                        and y0 >= -0.1
                        and y1 <= page.rect.height + 0.1
                        for x0, y0, x1, y1, *_ in page.get_text("words")
                    ),
                    f"Text outside page in {name}",
                )
        pdf.rename(folder / pdf.name)
        return {"pages": count, "vertical_warnings": log.count("Overfull \\vbox")}


def export(out, *, as_of, tables=None, spec=None, dev_tables=None, dev_spec=None, pdf=False):
    require(
        (dev_tables is None) == (dev_spec is None), "Pass the development tables and specification together"
    )
    require(dev_tables is None or tables is not None, "Primary measurements required for development reuse")
    root = ROOT / "build"
    out = Path(out).absolute()
    require(
        root.resolve() == root and out.resolve() == out and root in out.parents,
        "Export only to a new directory under build/",
    )
    require(not out.exists() and not out.is_symlink(), "Report directory already exists")
    state = build.git_state()
    require(state.get("commit") and state.get("dirty") is False, "Use a clean checkout for reports")
    values = measurements.load(tables, spec)
    if dev_tables is not None:
        measurements.development(values, dev_tables, dev_spec)
    if "retrieval" in values:
        require("paired" in values["retrieval"], "Technical report needs the primary development run")
    documents = {
        "technical-report": technical.render(values, as_of),
        "manuscript": manuscript.render(values, as_of),
        "review-guide": review_guide.render(as_of),
    }
    meta = {
        "schema": "cardiocite-private-report-1",
        "as_of": as_of.isoformat(),
        "commit": state["commit"],
        "code_sha256": build.code_hashes(),
        "inputs_sha256": {k: v for k, v in values.items() if k.endswith("_sha256")},
        "included": [k for k in ("retrieval", "supplement", "dev_screen", "dev", "test") if k in values],
        "human_calibration": "pending",
        "publication": "unpublished",
        "pdf": {},
    }
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".report-") as temp:
        stage = Path(temp) / "files"
        stage.mkdir(mode=0o700)
        for name, text in documents.items():
            (stage / (name + ".tex")).write_text(text, encoding="utf-8")
            if pdf:
                meta["pdf"][name] = compile_pdf(stage, name, as_of)
        if pdf:
            meta["typesetter"] = subprocess.check_output(["pdflatex", "--version"], text=True).splitlines()[
                0
            ]
        meta["outputs_sha256"] = {f.name: sha(f) for f in sorted(stage.iterdir())}
        require(build.git_state() == state, "Checkout changed during report generation")
        write(stage / "manifest.json", meta)
        require(not out.exists() and not out.is_symlink(), "Output appeared during export")
        stage.rename(out)
    return meta


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--as-of", type=date.fromisoformat, required=True)
    for name in ("tables", "spec", "dev-tables", "dev-spec"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--pdf", action="store_true")
    info = export(**vars(cli.parse_args()))
    print("Measurements", info["included"], "PDFs", info["pdf"])
