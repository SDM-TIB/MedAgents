"""Replay each visual program, verify original pixels and publish the four-table corpus.

The input database is copied in the same directory. It is never mutated. An incomplete
rehearsal validates available pages without creating a searchable database.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sqlite3
import tempfile
import warnings
from collections import Counter
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from bs4 import MarkupResemblesLocatorWarning
from PIL import Image

from corpus.pipeline.layout import Sections, export_page
from corpus.pipeline.blocks import CHANNELS, blocks, reconcile
from infra.record import ROOT, run, sha, write
from infra.vision import digest, obj
from corpus.pipeline.proof import (
    VERIFIED,
    TILES,
    validate as validate_proof,
    catalogue as proof_catalogue,
    source_path,
)

CATALOG = ROOT / "build/corpus"
DB = CATALOG / "corpus.sqlite"
BACKUP = CATALOG / "catalog.sqlite"
READINGS = ROOT / "build/page_ocr"
MODELS = Path(__file__).with_name("models.json")
EDITORS = ("gemini-4-neon", "gpt-6.1-terra")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def load(path):
    return json.loads(path.read_bytes())


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def provenance(folder, manifest, name):
    file = folder / name
    require(sha(file) == manifest["outputs_sha256"][name], f"changed run artifact {name}")
    return file


def run_path(identity):
    require(re.fullmatch(r"[a-zA-Z0-9._-]{8,100}", identity), "invalid run id")
    return ROOT / "runs" / identity


@lru_cache(maxsize=128)
def manifest(folder):
    record = load(folder / "manifest.json")
    require(record["run_id"] == folder.name, "run identity")
    return record


@lru_cache(maxsize=64)
def ocr_digests(folder):
    m = manifest(folder)
    path = provenance(folder, m, "raw.jsonl")
    records = {}
    with path.open() as f:
        for line in f:
            src = json.loads(line)
            key = src["image_sha256"]
            require(key not in records, "duplicate worker row")
            records[key] = digest(src)
    return records


def rectangular(box, size):
    require(isinstance(box, list) and len(box) == 4 and all(type(v) is int for v in box), "non-integer box")
    require(0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1], "out-of-bounds box")


def check_figure(original, entry, key, position, verified=False):
    rectangular(entry["box"], original.size)
    prefix = "build/figures/verified" if verified else "build/figures"
    rel = f"{prefix}/{key}-{position:03d}.png"
    path = ROOT / rel
    require(entry["file"] == rel and sha(path) == entry["sha256"], "unexpected figure file")
    cut = original.crop(entry["box"])
    with Image.open(path) as im:
        require(im.size == cut.size and im.convert("RGB").tobytes() == cut.tobytes(), "crop pixels differ")


def inspect(page, locked=True, verified=False):
    key = page["image_sha256"]
    path = (VERIFIED if verified else READINGS) / (key + ".json")
    data = load(path)
    require(data["image_sha256"] == key and data["model"] in EDITORS, "page decision identity")
    folder = run_path(data["run_id"])
    info = manifest(folder) if locked else None

    def read(name):
        suffix = f"{key}/{name}.json"
        return load(provenance(folder, info, suffix) if locked else folder / suffix)

    require(read("derived")["sha256"] == sha(path), "derived artifact digest")
    decision = read("decision")
    proof_trace = {}
    if verified:
        proof = data["proof"]
        require(
            data["model"] == "gpt-6.1-terra" and proof["views"] == list(TILES), "missing visual inspection"
        )
        source, review = read("proof-source"), read("proof")
        prior, draft_trace = inspect(page, locked=locked)
        p = proof_catalogue()[key]
        require(
            source["image_sha256"] == key
            and source["page_id"] == p["page_id"]
            and source["source_sha256"] == p["source_sha256"]
            and source["source_page_num"] == int(p["source_page_num"])
            and source["rendered_sha256"] == p["rendered_sha256"]
            and source["tiles"] == TILES,
            "unbound magnification source",
        )
        source_path(source["source_sha256"])
        require(
            source["draft_model"] == prior["model"]
            and source["draft_run_id"] == prior["run_id"]
            and source["draft_sha256"] == proof["draft_sha256"] == draft_trace["derived_sha256"],
            "unbound draft",
        )
        original = load(run_path(prior["run_id"]) / key / "decision.json")
        require(
            validate_proof(review, key, original) == decision
            and digest(review) == proof["review_sha256"]
            and review["action"] == proof["action"],
            "proof replay",
        )
        request = read("turn-0-request")
        require(
            request["model"] == data["model"]
            and len(request["images"]) == 5
            and request["images"][0] == key
            and len(set(request["images"])) == 5,
            "absent visual input",
        )
        require(obj(read(f"turn-{proof['step']}-response")["text"]) == review, "unbound Terra receipt")
        proof_trace = {
            "draft_run": prior["run_id"],
            "draft_editor": prior["model"],
            "draft_sha256": proof["draft_sha256"],
            "review_sha256": proof["review_sha256"],
            "inspection": proof["action"],
            "geometry_alerts": len(source["geometry_alerts"]),
            "zoom_images": request["images"][1:],
        }
    require(data["raw_sha256"] == digest(decision), "decision hash")
    input_hashes = read("inputs")
    require(input_hashes["key"] == key and input_hashes["inputs"] == data["inputs"], "input identity")
    runtime = read("runtime")
    require(runtime["configuration"]["model"] == data["model"], "unconfirmed model")
    size = (page["width_px"], page["height_px"])
    revisions = load(MODELS)
    sources = {}
    source_runs = {}
    hashes = {}
    for channel in CHANNELS.values():
        src = ROOT / "build/ocr" / channel / (key + ".json")
        hashes[channel] = sha(src)
        row = load(src)
        require(
            tuple(row["size"]) == size and row["image_sha256"] == key and row["model"] == channel,
            "recognizer input",
        )
        require(row["revision"] == revisions[channel][1], "unregistered revision")
        raw = {k: v for k, v in row.items() if k not in {"revision", "run_id"}}
        if locked:
            origin = run_path(row["run_id"])
            require(manifest(origin)["models"][channel] == revisions[channel], "recognizer revision")
            require(ocr_digests(origin)[key] == digest(raw), "worker result hash")
        source_runs[channel] = row["run_id"]
        sources[channel] = row
    require(
        hashes == data["inputs"] and digest(hashes) == data["source_ocr_sha256"], "recognizer input digest"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MarkupResemblesLocatorWarning)
        readings, warn = blocks(sources, size)
    expected = reconcile(decision, readings, size)
    require(data["source_warnings"] == warn, "source flags")
    require(len(expected["figures"]) == len(data["figures"]), "figure count")
    for item in expected["layout_json"]:
        rectangular(item["box"], size)
    img = ROOT / page["image_relpath"]
    require(sha(img) == key, "image bytes")
    if expected["figures"]:
        with Image.open(img) as im:
            require(im.size == size, "image size")
            original = im.convert("RGB")
            for n, fig in enumerate(data["figures"], 1):
                check_figure(original, fig, key, n, verified)
                expected["figures"][n - 1].update(file=fig["file"], sha256=fig["sha256"])
        pointers = "\n".join(f"![Figure {n}]({f['file']})" for n, f in enumerate(data["figures"], 1))
        expected["content_md"] = (expected["content_md"] + "\n\n" + pointers).strip()
    require(all(data[k] == v for k, v in expected.items()), "visual program replay mismatch")
    provenance_row = {
        "image_sha256": key,
        "derived_sha256": sha(path),
        "editor_run": data["run_id"],
        "ocr_runs": source_runs,
        "profile": runtime.get("profile"),
        "editor_model": data["model"],
        **proof_trace,
        "source_hashes": hashes,
        "flags": len(data["flags"]),
        "source_warnings": len(data["source_warnings"]),
        "base": data["base"],
        "calls": data["tool_calls"],
        "repairs": int(data["repaired"]),
    }
    return data, provenance_row


def check_db(conn, expected):
    require(conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "integrity check")
    require(not conn.execute("PRAGMA foreign_key_check").fetchall(), "foreign keys")
    require(
        {x[0] for x in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        == {"families", "documents", "pages", "page_ocr"},
        "four tables",
    )
    require(
        conn.execute("SELECT COUNT(*) FROM pages JOIN page_ocr USING(page_id)").fetchone()[0] == expected,
        "join",
    )
    require(conn.execute("SELECT COUNT(*) FROM page_ocr").fetchone()[0] == expected, "placements")


REGISTER = ROOT / "protocols/P1-inspection.tsv"


def inspection_register(path=REGISTER, source=VERIFIED):
    """Use only the completed, sealed supplemental set. Fail on missing or substituted receipts."""
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    keys = set()
    for r in rows:
        k = r["image_sha256"]
        require(re.fullmatch(r"[a-f0-9]{64}", k) and k not in keys, "invalid inspection register")
        file = source / (k + ".json")
        require(sha(file) == r["decision_sha256"], "inspection register digest")
        require(load(file)["proof"]["action"] == r["inspection"], "inspection register action")
        keys.add(k)
    return keys


def collect(conn, folder, pages, partial=False):
    inspected = inspection_register()
    stats = Counter()
    bases = Counter()
    origins = set()
    by_image = {}
    for page in pages:
        by_image.setdefault(page["image_sha256"], []).append(page)
    require(len(by_image) == 2392 and len(pages) == 2415, "catalog cardinality")
    require(inspected <= by_image.keys(), "unrecognized inspection")
    with (folder / "lineage.jsonl").open("x") as ledger, (folder / "labels.jsonl").open("x") as labels:
        for key, group in sorted(by_image.items()):
            if partial and not (READINGS / (key + ".json")).is_file():
                continue
            data, trace = inspect(group[0], not partial, verified=key in inspected)
            if key in inspected:
                origins.add(trace["draft_run"])
                stats["draft_" + trace["inspection"]] += 1
                stats["zoom_views"] += len(trace["zoom_images"])
            else:
                trace.update(inspection="single", zoom_images=[])
                stats["single"] += 1
            stats["automatic_detail"] += int(bool(data.get("zoom")))
            origins.update(trace["ocr_runs"].values())
            origins.add(trace["editor_run"])
            ledger.write(encoded(trace) + "\n")
            bases[data["base"]] += 1
            stats["images"] += 1
            stats["figures"] += len(data["figures"])
            stats["flags"] += bool(data["flags"])
            stats["blank"] += not data["content_md"]
            stats["extra_tools"] += bool(data["tool_calls"])
            stats["repairs"] += trace["repairs"]
            for page in group:
                require(sha(ROOT / page["image_relpath"]) == key, "placement image bytes")
                stats["placements"] += 1
                label = page["printed_page"]
                editor = data["printed_page"]
                agree = label == editor
                if label and editor:
                    stats["label_disagreement" if not agree else "label_agreement"] += 1
                labels.write(
                    encoded({"page_id": page["page_id"], "catalog": label, "editor": editor}) + "\n"
                )
    sections = Sections()
    with (
        (folder / "placements.jsonl").open("x") as records,
        (folder / "page_ocr.jsonl").open("x") as outputs,
    ):
        for page in sorted(pages, key=lambda r: (r["doc_id"], int(r["page_num"]))):
            path = (VERIFIED if page["image_sha256"] in inspected else READINGS) / (
                page["image_sha256"] + ".json"
            )
            if partial and not path.is_file():
                continue
            data = load(path)
            row, trace = export_page(page, data, sections)
            stats["parent_pages"] += bool(trace["inherited"])
            for ref in trace["placements"]:
                stats["slot_" + ref["method"]] += 1
            records.write(encoded(trace) + "\n")
            outputs.write(encoded(row) + "\n")
            if not partial:
                conn.execute(
                    "INSERT INTO page_ocr VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        row["page_id"],
                        encoded(row["section_path"]),
                        row["content_md"],
                        encoded(row["layout_json"]),
                        encoded(row["figures"]),
                        "CC-3ocr-inspected-1" if page["image_sha256"] in inspected else "CC-3ocr-1",
                        data["model"],
                        data["source_ocr_sha256"],
                        data["updated_at"],
                    ),
                )
    details = {
        "counts": dict(stats),
        "base": dict(bases),
        "input_runs": {
            i: (None if partial else sha(run_path(i) / "manifest.json")) for i in sorted(origins)
        },
    }
    write(folder / "summary.json", details)
    print(dict(stats), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-available", action="store_true", help="Rehearse joins only, without modifying the catalog"
    )
    args = parser.parse_args()
    src = BACKUP if BACKUP.exists() else DB
    expected = load(CATALOG / "manifest.json")["outputs"]
    require(sha(src) == expected["build/corpus/corpus.sqlite"]["sha256"], "catalog digest")
    for kind in ("documents", "pages", "families"):
        require(
            sha(ROOT / "corpus" / (kind + ".tsv")) == expected[f"build/corpus/{kind}.tsv"]["sha256"],
            "catalog mismatch",
        )
    with closing(sqlite3.connect(src.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        check_db(db, 0)
        db.row_factory = sqlite3.Row
        pages = [dict(p) for p in db.execute("SELECT * FROM pages ORDER BY page_id")]
    if not args.check_available:
        require(len(list(READINGS.glob("*.json"))) == 2392, "missing editor results")
        require(sha(DB) == sha(src), "already published")
    files = [
        Path(__file__),
        Path(__file__).with_name("blocks.py"),
        Path(__file__).with_name("proof.py"),
        Path(__file__).with_name("layout.py"),
        Path(__file__).with_name("otsl.py"),
        MODELS,
        REGISTER,
        CATALOG / "manifest.json",
        src,
        ROOT / "protocols/P1-merge.sha256",
        ROOT / "uv.lock",
    ]
    with run(
        "rehearse-join" if args.check_available else "materialize",
        files,
        vars(args),
        {"editors": EDITORS, "channels": load(MODELS)},
    ) as folder:
        if args.check_available:
            collect(None, folder, pages, True)
            return
        with tempfile.TemporaryDirectory(dir=CATALOG) as temp:
            path = Path(temp) / "preview.sqlite"
            shutil.copyfile(src, path)
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("PRAGMA foreign_keys=ON")
                with conn:
                    collect(conn, folder, pages)
                    check_db(conn, len(pages))
            require(sha(DB) == sha(src), "concurrent publication")
            if not BACKUP.exists():
                os.link(DB, BACKUP)
            path.chmod(0o400)
            os.replace(path, DB)
            write(
                folder / "publication.json",
                {
                    "catalog_sha256": sha(BACKUP),
                    "database_sha256": sha(DB),
                    "original_at": str(BACKUP.relative_to(ROOT)),
                    "path": str(DB.relative_to(ROOT)),
                },
            )


if __name__ == "__main__":
    main()
