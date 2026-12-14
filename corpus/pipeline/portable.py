"""Phase 2 and the command line: verify or complete the caption of every figure.

Unaltered study material: caption.txt and captions.caption, which owns the prompt, the
read-only pdf_page tool, the turn protocol and the validation of the six-field decision,
and captions.enriched, which stores the result. Wrapper and transport: this file. Each
figure of each placement gets its own session with the whole page, the exact crop, the
caption stored by phase 1 as a prompt field, and on request any page or region of the
complete PDF. Nothing a model returns is executed.

Stages, each resumable and safe to repeat:
  prepare | import -> ocr -> packets -> merge -> export -> captions -> finalize
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sqlite3
import sys
import tempfile
import threading
from collections import Counter
from contextlib import closing
from pathlib import Path

from PIL import Image

from . import inputs
from .captions import caption, enriched
from .client import STUDY_EFFORT, STUDY_MODEL, ChatClient
from .merge import (
    companions,
    exchange,
    exclusive,
    export,
    merge,
    packets,
    publish,
    recorded_identity,
    serve,
)
from .portable_utils import (
    asset,
    check,
    check_db,
    digest,
    encoded,
    load,
    now,
    page_row,
    prior,
    receipt,
    registry,
    run,
    sha,
    specification,
    write,
)

PROGRAMS = ("caption.txt", "captions.py", "portable.py", "merge.py", "portable_utils.py")
EDITION = "portable-merge-1.1/captions-1"


def figures(work: Path):
    """One item per figure of each placement, bound to its document, page and crop."""
    result = {}
    with inputs.read_only(work / "merged.sqlite") as db:
        for pid, num, did, n, pr, im, k, vals in db.execute(
            "SELECT page_id,page_num,doc_id,page_count,pdf_relpath,image_relpath,image_sha256,figures "
            "FROM pages JOIN documents USING(doc_id) JOIN page_ocr USING(page_id) ORDER BY page_id"
        ):
            for i, fig in enumerate(json.loads(vals), 1):
                packet = dict(
                    document="document.pdf",
                    document_sha256=did,
                    pages=n,
                    page=num,
                    page_id=pid,
                    image_sha256=k,
                    box_px=fig["box"],
                    crop_sha256=fig["sha256"],
                    caption=fig["caption"],
                    figure_on_page=i,
                )
                result[f"{pid}_f{i:03d}"] = dict(packet=packet, pdf=pr, page=im, figure=fig["file"])
    return result


def _accepted(folder, sealed, row):
    if row.get("state") != "ok":
        return None
    key = row["key"]
    check(sha(receipt(folder, sealed, key + "/result.json")) == row["sha256"], "changed decision " + key)
    return key


def _parameters(work, rows):
    return {
        "database": sha(work / "merged.sqlite"),
        "inventory": digest(rows),
        "specification": specification(PROGRAMS),
    }


def perform(work, folder, key, row, send, identity):
    item = folder / key
    item.mkdir()
    result = caption(
        row["packet"],
        asset(work, row["pdf"]),
        asset(work, row["page"]),
        asset(work, row["figure"]),
        item,
        lambda turn, q, images: exchange(item, turn, q, images, send, identity),
    )
    write(item / "result.json", result)
    return dict(
        action=result["action"], crop_status=result["crop_status"], sha256=sha(item / "result.json")
    )


def captions(work: Path, send, identity, *, workers=4, limit=None, stop=None) -> dict:
    """Decide keep, transcribe or describe for every outstanding figure."""
    work = Path(work).resolve(strict=True)
    check(limit is None or limit > 0, "limit")
    with exclusive(work):
        check((work / "merged.sqlite").is_file(), "run the export stage first")
        publish(work / "merge-export", work / "merged.sqlite", "merge-export")
        rows = figures(work)
        params = _parameters(work, rows)
        root = work / "captions"
        root.mkdir(mode=0o700, exist_ok=True)
        index, seals = prior(root, identity, params, _accepted)
        check(set(index) <= set(rows), "decision for an unknown figure")
        # Figures without a stored caption first, as in the study.
        order = sorted(
            (k for k in rows if k not in index), key=lambda k: (bool(rows[k]["packet"]["caption"]), k)
        )
        pending = [(k, rows[k]) for k in order][:limit]
        summary = {
            "counts": {},
            "unserved": 0,
            "stop": False,
            "accepted_total": len(index),
            "total": len(rows),
        }
        if not pending:
            return summary
        details = {**params, "workers": workers, "pending": len(pending), "prior": seals}
        with run(
            root, "captions", {"merged.sqlite": work / "merged.sqlite"}, details, identity, PROGRAMS
        ) as folder:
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


def replay(work, key, row, source, identity, scratch):
    """Re-run the caption protocol against the recorded answers. No model call."""
    sealed = registry(source)

    def artifact(name):
        return receipt(source, sealed, key + "/" + name)

    answers = []

    def play(turn, prompt, images):
        request = load(artifact(f"turn-{turn}-request.json"))
        check(
            request["prompt"] == prompt
            and request["images"] == [sha(p) for p in images]
            and request["model"] == identity["id"]
            and request["effort"] == identity["effort"],
            "caption request identity",
        )
        for img in images[2:]:
            check(sha(img) == sha(artifact(Path(img).name)), "PDF tool image")
        response = artifact(f"turn-{turn}-response.json")
        answers.append(sha(response))
        return load(response)["text"]

    with tempfile.TemporaryDirectory(dir=scratch) as t:
        decision = caption(
            row["packet"],
            asset(work, row["pdf"]),
            asset(work, row["page"]),
            asset(work, row["figure"]),
            Path(t),
            play,
        )
    check(load(artifact("result.json")) == decision, "caption replay")
    return decision, answers


def finalize(work: Path) -> Path:
    """Write corpus.sqlite: page evidence unchanged, each figure with caption and provenance."""
    work = Path(work).resolve(strict=True)
    target = work / "corpus.sqlite"
    with exclusive(work):
        publish(work / "merge-export", work / "merged.sqlite", "merge-export")
        if (work / "caption-export").exists():
            return publish(work / "caption-export", target, "caption-export")
        check(not target.exists(), "corpus.sqlite without an export record")
        parent = load(work / "merge-export/publication.json")
        source = work / "merged.sqlite"
        check(sha(source) == parent["database_sha256"], "merged.sqlite changed after export")
        rows = figures(work)
        root = work / "captions"
        index, seals, identity = {}, {}, None
        if rows:
            identity = recorded_identity(root)
            index, seals = prior(root, identity, _parameters(work, rows), _accepted)
        check(set(index) == set(rows), f"{len(rows) - len(index)} figures have no caption decision yet")
        stats, origins, status, touched = Counter(), Counter(), Counter(), set()
        (work / ".tmp").mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work, prefix=".export-") as name:
            stage = Path(name) / "stage"
            stage.mkdir()
            draft = stage / "corpus.sqlite"
            shutil.copyfile(source, draft)
            draft.chmod(0o600)
            with (
                closing(sqlite3.connect(draft)) as db,
                (stage / "page_ocr.jsonl").open("x", encoding="utf-8") as pages,
                (stage / "lineage.jsonl").open("x", encoding="utf-8") as ledger,
                (work / "merge-export/page_ocr.jsonl").open(encoding="utf-8") as first,
                db,
            ):
                total = db.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
                check_db(db, total)
                for line in first:
                    item = json.loads(line)
                    pid = item["page_id"]
                    check(item == page_row(db, pid), "database export")
                    for i, fig in enumerate(item["figures"], 1):
                        k = f"{pid}_f{i:03d}"
                        p = rows[k]
                        with (
                            Image.open(asset(work, p["page"])) as page,
                            Image.open(asset(work, p["figure"])) as crop,
                        ):
                            region = page.convert("RGB").crop(fig["box"])
                            check(
                                crop.size == region.size
                                and crop.convert("RGB").tobytes() == region.tobytes(),
                                "crop pixels",
                            )
                        result, turns = replay(work, k, p, index[k], identity, work / ".tmp")
                        # The earlier wording stays in caption_before. caption_origin is printed for
                        # a kept caption, recovered for a transcription and generated for a description.
                        f = enriched(fig, result, p["packet"], identity["id"])
                        item["figures"][i - 1] = f
                        origins[f["caption_origin"]] += 1
                        status[result["crop_status"]] += 1
                        stats.update(
                            figures=1,
                            missing_before=int(not fig["caption"].strip()),
                            pdf_requests=len(turns) - 1,
                        )
                        print(
                            encoded(
                                dict(
                                    item=k,
                                    run=index[k].name,
                                    packet=p,
                                    origin=f["caption_origin"],
                                    caption_sha256=digest(f["caption"]),
                                    response_sha256=turns,
                                    decision=result,
                                )
                            ),
                            file=ledger,
                        )
                        touched.add(k)
                    db.execute(
                        "UPDATE page_ocr SET figures=?,ocr_version=? WHERE page_id=?",
                        (encoded(item["figures"]), EDITION, pid),
                    )
                    check(page_row(db, pid) == item, "readback")
                    stats.update(pages=1)
                    print(encoded(item), file=pages)
                check(set(rows) == touched and stats["pages"] == total, "missing caption or page")
                check_db(db, total)
            draft.chmod(0o400)
            write(
                stage / "summary.json",
                dict(counts=dict(stats), origins=dict(origins), crop_status=dict(status)),
            )
            write(
                stage / "publication.json",
                dict(
                    edition=EDITION,
                    model=identity,
                    parent_sha256=sha(source),
                    database_sha256=sha(draft),
                    jsonl_sha256=sha(stage / "page_ocr.jsonl"),
                    ledgers_sha256=companions(stage),
                    runs=seals,
                    specification=specification(PROGRAMS),
                    created=now(),
                ),
            )
            return publish(stage, target, "caption-export")


# --- command line --------------------------------------------------------------------


def status(work: Path) -> dict:
    """Counts from existing records only. Reads no page content and calls nothing."""
    work = Path(work).resolve(strict=True)
    report = {}
    with inputs.read_only(work / "catalog.sqlite") as db:
        report["placements"] = db.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
        report["images"] = db.execute("SELECT COUNT(DISTINCT image_sha256) FROM pages").fetchone()[0]
    for channel in ("chandra", "miner", "paddle"):
        report["ocr_" + channel] = len(list((work / "ocr" / channel).glob("*.json")))
    report["packets"] = (work / "packets/inventory.json").is_file()
    for stage in ("merge", "captions"):
        done = Counter()
        for path in sorted((work / stage).glob("*/outcomes.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    done[json.loads(line)["state"]] += 1
                except ValueError:
                    done["torn_line"] += 1
        report[stage] = dict(done)
    report["merged.sqlite"] = (work / "merged.sqlite").is_file()
    report["corpus.sqlite"] = (work / "corpus.sqlite").is_file()
    return report


def _client(args):
    endpoint = args.endpoint or os.environ.get("PORTABLE_ENDPOINT") or os.environ.get("OPENAI_BASE_URL")
    model = args.model or os.environ.get("PORTABLE_MODEL") or os.environ.get("OPENAI_MODEL")
    if not endpoint or not model:
        raise SystemExit("set --endpoint and --model (or PORTABLE_ENDPOINT and PORTABLE_MODEL)")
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
        prog="python -m corpus.pipeline.portable",
        description="Three OCR readings, one multimodal page merge and caption verification.",
    )
    sub = parser.add_subparsers(dest="stage", required=True)

    def stage(name, text):
        p = sub.add_parser(name, help=text)
        p.add_argument("--work", type=Path, required=True, help="workspace directory")
        return p

    p = stage("prepare", "build a workspace catalog from a folder of PDFs")
    p.add_argument("--pdfs", type=Path, required=True)
    p.add_argument("--families", type=Path, help="JSON object: relative path or PDF SHA-256 -> family id")
    p = stage("import", "build a workspace from an existing four-table catalog")
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True, help="root of the catalog's image paths")
    p = stage("ocr", "run one pinned OCR model on a local CUDA GPU")
    p.add_argument("--channel", choices=("chandra", "miner", "paddle"), required=True)
    stage("packets", "bind one-page PDFs, native words and OCR records")
    for name, text in (("merge", "phase 1: page merge"), ("captions", "phase 2: figure captions")):
        p = stage(name, text)
        p.add_argument("--endpoint", help="base URL of a Chat Completions API, e.g. https://host/v1")
        p.add_argument("--model", help=f"model name at the endpoint (study: {STUDY_MODEL})")
        p.add_argument("--effort", help=f"reasoning_effort, omitted when unset (study: {STUDY_EFFORT})")
        p.add_argument("--key-env", default="OPENAI_API_KEY", help="environment variable holding the key")
        p.add_argument("--no-key", action="store_true", help="send no Authorization header")
        p.add_argument("--plain-http", action="store_true", help="allow http:// beyond localhost")
        p.add_argument("--timeout", type=float, default=300)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--limit", type=int, help="serve at most this many items in this run")
    stage("export", "verify all merged pages and write merged.sqlite")
    stage("finalize", "verify all caption decisions and write corpus.sqlite")
    stage("status", "show progress from existing records")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    os.umask(0o077)
    work = args.work
    if args.stage == "prepare":
        mapping = json.loads(args.families.read_text(encoding="utf-8")) if args.families else None
        print(inputs.prepare(args.pdfs, work, mapping))
    elif args.stage == "import":
        print(inputs.from_catalog(args.catalog, args.assets, work))
    elif args.stage == "ocr":
        from . import ocr_local  # starts a GPU process; imported only for this stage

        print(ocr_local.run(work, args.channel), "new records")
    elif args.stage == "packets":
        print(packets(work))
    elif args.stage in ("merge", "captions"):
        client = _client(args)
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())  # finish open sessions, seal the run, exit
        action = merge if args.stage == "merge" else captions
        summary = action(
            work, client.send, client.identity(), workers=args.workers, limit=args.limit, stop=stop
        )
        print(json.dumps(summary, sort_keys=True))
        return 0 if summary["accepted_total"] == summary["total"] else 2
    elif args.stage == "export":
        print(export(work))
    elif args.stage == "finalize":
        print(finalize(work))
    else:
        print(json.dumps(status(work), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
