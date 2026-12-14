"""Retrieval-only figure lettering: one reading per distinct crop, exported as a separate sidecar.

Unaltered study material: figure_ocr.txt and figure_ocr.inspect_crop, which owns the prompt,
the source checks, the PDF zoom, the turn protocol and the validation of a reading. Wrapper
and transport: this file. Each distinct crop digest gets one isolated session with exactly
three sources: the crop, an enlarged rendering of the same region of the one-page PDF and
the whole page image. Captions, OCR text and page transcripts are not sent.

The stage starts from a finalized workspace and only adds two folders to it:
  figure-ocr/<run>/   sealed sessions of the read stage
  figure-index/       readings.jsonl, placements.jsonl, search.jsonl and their ledgers
Nothing is written to the four tables, the exported page rows or the captions.

Stages:
  read    one model session per outstanding crop (resumable)
  export  replay every accepted session without a model and write figure-index/ (offline)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path

from . import inputs
from .client import STUDY_EFFORT, STUDY_MODEL, ChatClient
from .figure_ocr import inspect_crop, search_string
from .merge import companions, exchange, exclusive, recorded_identity, serve
from .portable_utils import (
    HERE,
    KEY,
    asset,
    check,
    digest,
    encoded,
    load,
    now,
    prior,
    receipt,
    registry,
    run,
    sha,
    specification,
    write,
)

PROGRAMS = (
    "figure_ocr.txt",
    "figure_ocr.py",
    "figure_index.py",
    "merge.py",
    "portable_utils.py",
    "client.py",
    "inputs.py",
)
EDITION = "figure-index-1"
RUNS = "figure-ocr"
OUTPUT = "figure-index"


# --- inventory -----------------------------------------------------------------------


def finalized(work: Path) -> Path:
    """corpus.sqlite, after checking it against the record written by the finalize stage."""
    out, db = work / "caption-export", work / "corpus.sqlite"
    check((out / "publication.json").is_file() and db.is_file(), "run the finalize stage first")
    record = load(out / "publication.json")
    check(sha(db) == record["database_sha256"], "corpus.sqlite differs from its export record")
    check(sha(out / "page_ocr.jsonl") == record["jsonl_sha256"], "published row stream changed")
    check(companions(out) == record["ledgers_sha256"], "published ledgers changed")
    return db


def entries(db_path: Path):
    """Every figure placement of the finalized database, in page and figure order."""
    result = []
    with inputs.read_only(db_path) as db:
        check(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "integrity check")
        check(not db.execute("PRAGMA foreign_key_check").fetchall(), "foreign keys")
        tables = {x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        check(tables == {"families", "documents", "pages", "page_ocr"}, "four tables")
        total = db.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
        joined = db.execute("SELECT COUNT(*) FROM pages JOIN page_ocr USING(page_id)").fetchone()[0]
        check(joined == total, "page without a transcript row")
        for pid, im, w, h, page, vals in db.execute(
            "SELECT page_id,image_sha256,width_px,height_px,image_relpath,figures "
            "FROM pages JOIN page_ocr USING(page_id) ORDER BY page_id"
        ):
            for i, fig in enumerate(json.loads(vals), 1):
                link = dict(
                    id=f"{pid}_f{i:03d}",
                    page_id=pid,
                    figure_on_page=i,
                    image_sha256=im,
                    box_px=fig["box"],
                    crop_sha256=fig["sha256"],
                )
                result.append((link, dict(size=[w, h], page=page, figure=fig["file"])))
    return result


def group(placements, packets, *, work=None):
    """One item per crop digest. Check all page aliases before sharing a reading.

    placements: (link, files) pairs from entries(). packets: inventory rows by page image digest.
    """
    rows, seen = {}, set()
    for link, files in placements:
        ref, key, im = link["id"], link["crop_sha256"], link["image_sha256"]
        check(
            isinstance(key, str) and isinstance(im, str) and bool(KEY.fullmatch(key) and KEY.fullmatch(im)),
            "figure identifier " + ref,
        )
        check(ref not in seen, "repeated placement " + ref)
        seen.add(ref)
        info = packets.get(im)
        check(info is not None, "no source packet for page image " + im)
        size = [int(info["width_px"]), int(info["height_px"])]
        check(size == files["size"], "page size differs between database and packet " + im)
        packet = dict(
            image_sha256=im,
            crop_sha256=key,
            box_px=link["box_px"],
            page_size_px=size,
            page_pdf_sha256=info["page_pdf_sha256"],
        )
        base = dict(packet=packet, figure=files["figure"], page=files["page"], pdf=f"packets/{im}/page.pdf")
        first = rows.setdefault(key, dict(base, placements=[]))
        # A collected volume and its separately published pages can have different
        # filenames for the same WebP. Trust neither path until both digests match.
        if first["page"] != base["page"] and first["packet"] == packet and work is not None:
            for name in (first["page"], base["page"]):
                check(sha(asset(work, name)) == im, "page alias digest differs " + ref)
            base["page"] = first["page"]
        check(
            all(first[k] == v for k, v in base.items()),
            "one crop digest with different page image, box, PDF packet or file: " + key,
        )
        first["placements"].append(ref)
    return rows


def inventory(work: Path):
    """(database, items by crop digest, placement links) of a finalized workspace."""
    db = finalized(work)
    listing = work / "packets/inventory.json"
    check(listing.is_file(), "run the packets stage first")
    packets = {}
    for info in load(listing):
        check(info["image_sha256"] not in packets, "repeated source packet " + info["image_sha256"])
        packets[info["image_sha256"]] = info
    placements = entries(db)
    return db, group(placements, packets, work=work), [link for link, _ in placements]


def _parameters(work, db, rows):
    return {
        "database": sha(db),
        "packets": sha(work / "packets/inventory.json"),
        "inventory": digest(rows),
        "specification": specification(PROGRAMS),
    }


def _accepted(folder, sealed, row):
    if row.get("state") != "ok":
        return None
    key = row["key"]
    check(sha(receipt(folder, sealed, key + "/result.json")) == row["sha256"], "changed reading " + key)
    return key


# --- read ----------------------------------------------------------------------------


def perform(work, folder, key, row, send, identity):
    item = folder / key
    item.mkdir()
    result = inspect_crop(
        row["packet"],
        asset(work, row["pdf"]),
        asset(work, row["page"]),
        asset(work, row["figure"]),
        item,
        lambda turn, q, images: exchange(item, turn, q, images, send, identity),
    )
    write(item / "result.json", result)
    return dict(status=result["status"], regions=len(result["regions"]), sha256=sha(item / "result.json"))


def read(work: Path, send, identity, *, workers=4, limit=None, stop=None) -> dict:
    """Read every outstanding distinct crop. Accepted readings of earlier runs are never repeated."""
    work = Path(work).resolve(strict=True)
    check(limit is None or limit > 0, "limit")
    with exclusive(work):
        db, rows, _ = inventory(work)
        params = _parameters(work, db, rows)
        root = work / RUNS
        root.mkdir(mode=0o700, exist_ok=True)
        index, seals = prior(root, identity, params, _accepted)
        check(set(index) <= set(rows), "reading for an unknown crop")
        pending = [(k, rows[k]) for k in sorted(rows) if k not in index][:limit]
        summary = {
            "counts": {},
            "unserved": 0,
            "stop": False,
            "accepted_total": len(index),
            "total": len(rows),
        }
        if not pending:
            return summary
        check(not (work / OUTPUT).exists(), "figure index already exported; use a new workspace")
        sources = {"corpus.sqlite": db, "packets/inventory.json": work / "packets/inventory.json"}
        details = {**params, "workers": workers, "pending": len(pending), "prior": seals}
        with run(root, "figure-ocr", sources, details, identity, PROGRAMS) as folder:
            write(folder / "inventory.json", rows)
            counts, unserved, stopped = serve(
                folder,
                pending,
                lambda key, row: perform(work, folder, key, row, send, identity),
                workers,
                stop,
                lambda c: c["transport"] >= 10 or c["invalid_output"] >= 10,
            )
            summary.update(
                counts=dict(counts),
                unserved=unserved,
                stop=stopped,
                accepted_total=len(index) + counts["ok"],
                run=folder.name,
            )
            write(folder / "summary.json", summary)
    return summary


# --- export --------------------------------------------------------------------------


def replay(work, key, row, source, identity, scratch):
    """Repeat the reading protocol against the recorded answers. No model call.

    Every turn must present the recorded prompt and the recorded ordered image digests, the
    rendered PDF views must equal the stored ones, and the recorded answers must lead to the
    stored result without an unused turn.
    """
    sealed = registry(source)

    def artifact(name):
        return receipt(source, sealed, key + "/" + name)

    turns = []

    def play(turn, prompt, images):
        check(turn == len(turns), "figure turn order")
        request = artifact(f"turn-{turn}-request.json")
        digests = [sha(Path(p)) for p in images]
        check(
            load(request)
            == {
                "model": identity["id"],
                "effort": identity["effort"],
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "images": digests,
            },
            "figure request identity",
        )
        for position, image in enumerate(images):
            if position not in (0, 2):  # images 1 and 3 are workspace sources, the others PDF views
                check(digests[position] == sha(artifact(Path(image).name)), "PDF view")
        response = artifact(f"turn-{turn}-response.json")
        text = load(response)["text"]
        check(isinstance(text, str), "recorded answer")
        turns.append(dict(request_sha256=sha(request), response_sha256=sha(response), images=digests))
        return text

    with tempfile.TemporaryDirectory(dir=scratch) as t:
        result = inspect_crop(
            row["packet"],
            asset(work, row["pdf"]),
            asset(work, row["page"]),
            asset(work, row["figure"]),
            Path(t),
            play,
        )
    check(load(artifact("result.json")) == result, "figure reading replay")
    expected = {f"turn-{n}-{part}.json" for n in range(len(turns)) for part in ("request", "response")}
    check({p.name for p in (source / key).glob("turn-*")} == expected, "unreplayed turn record " + key)
    return result, turns


def _published(out: Path, params):
    record = load(out / "publication.json")
    files = {p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "publication.json"}
    check(files == record["files_sha256"], "published figure index changed")
    check(
        all(record[k] == v for k, v in params.items()),
        "inputs or programs changed after the figure index export",
    )
    return out


def _lines(path: Path, values):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for value in values:
            f.write(encoded(value) + "\n")


def export(work: Path) -> Path:
    """Verify every accepted reading by replay and write the figure-index folder. Offline."""
    work = Path(work).resolve(strict=True)
    out = work / OUTPUT
    with exclusive(work):
        db, rows, links = inventory(work)
        params = _parameters(work, db, rows)
        if out.exists():
            return _published(out, params)
        root = work / RUNS
        index, seals, identity = {}, {}, None
        if rows:
            check(root.is_dir(), f"{len(rows)} figures have no reading yet")
            identity = recorded_identity(root)
            index, seals = prior(root, identity, params, _accepted)
        check(set(index) <= set(rows), "reading for an unknown crop")
        check(set(index) == set(rows), f"{len(rows) - len(index)} figures have no reading yet")
        prompt = sha(HERE / "figure_ocr.txt")
        readings, search, lineage = [], [], []
        stats, status = Counter(), Counter()
        with tempfile.TemporaryDirectory(dir=work, prefix=".figure-index-") as name:
            stage, scratch = Path(name) / "stage", Path(name) / "scratch"
            stage.mkdir()
            scratch.mkdir()
            for key in sorted(rows):
                row = rows[key]
                result, turns = replay(work, key, row, index[key], identity, scratch)
                packet = row["packet"]
                readings.append(
                    dict(
                        crop_sha256=key,
                        image_sha256=packet["image_sha256"],
                        box_px=packet["box_px"],
                        page_size_px=packet["page_size_px"],
                        page_pdf_sha256=packet["page_pdf_sha256"],
                        model=identity["id"],
                        effort=identity["effort"],
                        prompt_sha256=prompt,
                        status=result["status"],
                        regions=result["regions"],
                        retrieval_only=True,
                    )
                )
                text = search_string(result)  # uncertain regions never reach the index
                if text.strip():
                    search.append(dict(id=key, text=text))
                zooms = len(turns[-1]["images"]) - 3
                lineage.append(
                    dict(
                        item=key,
                        run=index[key].name,
                        packet=packet,
                        placements=row["placements"],
                        turns=turns,
                        status=result["status"],
                        result_sha256=digest(result),
                    )
                )
                status[result["status"]] += 1
                stats.update(
                    crops=1,
                    placements=len(row["placements"]),
                    shared_crops=int(len(row["placements"]) > 1),
                    regions=len(result["regions"]),
                    uncertain_regions=sum(r[5] for r in result["regions"]),
                    search_entries=int(bool(text.strip())),
                    zoom_requests=zooms,
                    format_repairs=len(turns) - 1 - zooms,
                )
            check(stats["placements"] == len(links), "placement coverage")
            _lines(stage / "readings.jsonl", readings)
            _lines(stage / "placements.jsonl", sorted(links, key=lambda link: link["id"]))
            _lines(stage / "search.jsonl", search)
            _lines(stage / "lineage.jsonl", lineage)
            write(
                stage / "summary.json", dict(counts=dict(stats), status=dict(status), retrieval_only=True)
            )
            write(
                stage / "publication.json",
                dict(
                    edition=EDITION,
                    model=identity,
                    prompt_sha256=prompt,
                    **params,
                    runs=seals,
                    files_sha256={p.name: sha(p) for p in sorted(stage.iterdir())},
                    created=now(),
                ),
            )
            stage.rename(out)
        return _published(out, params)


# --- command line --------------------------------------------------------------------


def _client(args):
    endpoint = args.endpoint or os.environ.get("PORTABLE_ENDPOINT") or os.environ.get("OPENAI_BASE_URL")
    model = args.model or os.environ.get("PORTABLE_MODEL") or os.environ.get("OPENAI_MODEL")
    if not endpoint or not model:
        raise SystemExit("set --endpoint and --model (or OPENAI_BASE_URL and OPENAI_MODEL)")
    return ChatClient(
        endpoint,
        model,
        key_env=None if args.no_key else args.key_env,
        effort=args.effort,
        timeout=args.timeout,
        plain_http=args.plain_http,
    )


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m corpus.pipeline.figure_index",
        description="Retrieval-only lettering of every distinct figure crop of a finalized workspace.",
    )
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("read", help="one model session per outstanding distinct crop")
    p.add_argument("--work", type=Path, required=True, help="finalized workspace directory")
    p.add_argument("--endpoint", help="base URL of a Chat Completions API, e.g. https://host/v1")
    p.add_argument("--model", help=f"model name at the endpoint (study: {STUDY_MODEL})")
    p.add_argument("--effort", help=f"reasoning_effort, omitted when unset (study: {STUDY_EFFORT})")
    p.add_argument("--key-env", default="OPENAI_API_KEY", help="environment variable holding the key")
    p.add_argument("--no-key", action="store_true", help="send no Authorization header")
    p.add_argument("--plain-http", action="store_true", help="allow http:// beyond localhost")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--workers", type=int, default=4, help="parallel sessions, at most 100")
    p.add_argument("--limit", type=int, help="serve at most this many crops in this run")
    p = sub.add_parser("export", help="replay all readings offline and write figure-index/")
    p.add_argument("--work", type=Path, required=True, help="finalized workspace directory")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    os.umask(0o077)
    if args.stage == "export":
        print(export(args.work))
        return 0
    client = _client(args)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())  # finish open sessions, seal the run, exit
    summary = read(
        args.work, client.send, client.identity(), workers=args.workers, limit=args.limit, stop=stop
    )
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["accepted_total"] == summary["total"] else 2


if __name__ == "__main__":
    sys.exit(main())
