"""Export the open example as a static site: one self-contained page plus the registered files.

    python -m demo.export
    python -m demo.export --out build/demo-site

Local and offline. The export goes to a new directory below build/ and is never uploaded.
Open site/index.html from disk, or host the site/ folder unchanged on any static host.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import platform
import secrets
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from string import Template

from . import DEFAULT_QUERY, IMAGE, RECORD, RIGHTS, ROOT, digest, load, require
from .audit import CHECKSUMS, COPIES, IMAGE_URI, PAGE, POLICY, audit, checksums, doi_address
from .journal import commit, now, write_json

VERSION = "oa-demo-site-1"
SOURCES = Path(__file__).with_name("page")
SITE = "site"
MANIFEST = "manifest.json"
EXAMPLES = ["document", "post-processing", DEFAULT_QUERY]
PASSAGE = Template(
    '        <dt>${label}</dt>\n        <dd>“${text}”</dd>\n        <dd class="code">${boxes}</dd>'
)


def source(name):
    return (SOURCES / name).read_text(encoding="utf-8")


def script_json(value):
    """Serialize for a JSON script block. No sequence in the result can close the element."""
    text = json.dumps(value, ensure_ascii=True)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def shown(record):
    """Every record value the page prints, as plain text. compose() escapes them in one place."""
    width, height = record["size_px"]
    return {
        "title": record["title"],
        "authors": " · ".join(record["authors"]),
        "journal": record["journal"],
        "volume": record["volume"],
        "article_number": record["article_number"],
        "year": record["publication_date"][:4],
        "doi": record["doi"],
        "doi_url": doi_address(record),
        "source": record["source"],
        "pdf_url": record["pdf_url"],
        "pdf_sha256": record["pdf_sha256"],
        "copyright": record["copyright"],
        "license_url": record["license_url"],
        "changes": record["changes"],
        "section": record["section"],
        "pdf_index": record["pdf_index"],
        "printed_page": record["printed_page"] or "Unrecorded",
        "clip": json.dumps(record["clip_pt"]),
        "scale": record["pixels_per_point"],
        "width": width,
        "height": height,
        "size": f"{width:,} × {height:,} px",
        "image_sha256": record["image_sha256"],
        "word_count": sum(len(passage["text"].split()) for passage in record["passages"]),
        "transcript": " ".join(passage["text"] for passage in record["passages"]),
    }


def escaped(values):
    return {name: html.escape(str(value), quote=True) for name, value in values.items()}


def passage_rows(record):
    """Step 4 of the page: each passage with its printed words and recorded boxes."""
    return "\n".join(
        PASSAGE.substitute(
            escaped(
                {
                    "label": f"{passage['id']} · {passage['kind']}",
                    "text": passage["text"],
                    "boxes": " ".join(map(json.dumps, passage["boxes_px"])),
                }
            )
        )
        for passage in record["passages"]
    )


def compose(record, image):
    """Build the page from the verified record and crop. The same inputs give the same text."""
    style, script = source("page.css"), source("page.js")
    require(
        "</style" not in style.lower() and "</script" not in script.lower(),
        "A page source closes its block",
    )
    markup = {
        "policy": POLICY,
        "style": style,
        "script": script,
        "payload": script_json({"record": record, "examples": EXAMPLES, "query": DEFAULT_QUERY}),
        "passages": passage_rows(record),
        "image_uri": IMAGE_URI + base64.b64encode(image).decode("ascii"),
        "image_path": IMAGE,
        "record_path": RECORD,
        "rights_path": RIGHTS,
        "checksums_path": CHECKSUMS,
    }
    # Template.substitute replaces in one pass, so a value can never be read as a placeholder.
    return Template(source("page.html")).substitute(escaped(shown(record)) | markup)


def site_files():
    """Name and bytes of every file of the site, built in memory from verified inputs."""
    record, image = load()
    files = {name: (ROOT / name).read_bytes() for name in COPIES}
    files[PAGE] = compose(record, image).encode("utf-8")
    files[CHECKSUMS] = checksums(files)
    return files


def destination(out=None):
    """Accept only a new directory below build/ of this checkout. An export is never replaced."""
    area = (ROOT / "build").resolve()
    if out is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        out = area / f"demo-site-{stamp}-{secrets.token_hex(4)}"
    target = Path(out).absolute()
    require(
        not (target.exists() or target.is_symlink()),
        f"{target.name} already exists. An export is never replaced",
    )
    require(area in target.resolve().parents, "Write the export to a new directory below build/")
    return target.resolve()


def inputs():
    """Everything that shapes the site: the registered files, this package and the page sources."""
    package = ROOT / "demo"
    code = sorted([*package.glob("*.py"), *(path for path in SOURCES.iterdir() if path.is_file())])
    return {
        path.relative_to(ROOT).as_posix(): digest(path.read_bytes())
        for path in [*(ROOT / x for x in COPIES), *code]
    }


def export(out=None):
    """Write one audited site and its local run record. Returns the run directory."""
    start = time.monotonic()
    files = site_files()
    run = destination(out)
    run.mkdir(mode=0o700, parents=True)
    # The same fields as demo.journal.run, which is bound to the runs/ folder.
    manifest = {
        "version": VERSION,
        "run_id": run.name,
        "commit": commit(),
        "started": now(),
        "python": platform.python_version(),
        "hardware": {
            "machine": platform.machine(),
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
        },
        "parameters": {"examples": EXAMPLES, "query": DEFAULT_QUERY},
        "seed": None,
        "model_revision": None,
        "abort": None,
        "inputs_sha256": inputs(),
    }
    try:
        for name, data in files.items():
            path = run / SITE / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        audit(run / SITE)
    except BaseException as exc:
        manifest["abort"] = type(exc).__name__
        raise
    finally:
        written = sorted(path for path in run.rglob("*") if path.is_file())
        manifest.update(
            finished=now(),
            seconds=time.monotonic() - start,
            outputs_sha256={
                path.relative_to(run).as_posix(): digest(path.read_bytes()) for path in written
            },
        )
        write_json(run / MANIFEST, manifest)
    return run


def local(path):
    """Prefer a path relative to the working directory for the printed next steps."""
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", type=Path, metavar="DIR", help="a new directory below build/")
    args = parser.parse_args()
    try:
        run = export(args.out)
    except (OSError, ValueError) as exc:
        print(f"Export stopped. {exc}", file=sys.stderr)
        return 2
    site = run / SITE
    print("CardioCite   ·   Open example   ·   Static site")
    print("Local word search only. No generated answer or clinical guidance.\n")
    print(f"Open     {local(site / PAGE)}")
    print(f"Host     {local(site)}/   unchanged, after the release decision")
    print(f"Check    python -m demo.audit {local(site)}")
    print(f"Record   {local(run / MANIFEST)}   stays on this machine")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
