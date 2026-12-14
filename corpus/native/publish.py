"""Replay the private native-PDF edition, then publish the exact editor choices."""

import argparse
import csv
import hashlib
import os
import shutil
import sqlite3
import tempfile
import warnings
from collections import Counter
from contextlib import closing
from pathlib import Path

from bs4 import MarkupResemblesLocatorWarning
from PIL import Image

from corpus.native.editor import EFFORT, MODEL, bindings, workspace
from corpus.native.prepare import AREA, CAT, check
from corpus.native.run import LOCK, prior
from corpus.pipeline.blocks import reconcile
from corpus.pipeline.editor_audit import table_counts
from corpus.pipeline.layout import export_page
from corpus.pipeline.materialize import (
    BACKUP,
    CATALOG,
    DB,
    MODELS,
    check_db,
    encoded,
    load,
    manifest,
    ocr_digests,
    provenance,
    rectangular,
    run_path,
)
from infra.record import ROOT, run, sha, write
from infra.terra import identity
from infra.vision import digest, obj

VERSION = "CC-astra-native-v1"
CROPS = ROOT / "build/figures/astra-native-v1"


class ExactHeading:
    """Pass through the model's own path. Never infer a section from another page."""

    @staticmethod
    def path(page, draft):
        return list(draft["section_path"]), []


def replay(row, base, source, *, locked=True):
    k = row["image_sha256"]
    root = source / k

    def receipt(path):
        if locked:
            provenance(source, manifest(source), str(path.relative_to(source)))
        return load(path)

    output = source / "pages" / (k + ".json")
    data = receipt(output)
    decision = receipt(root / "decision.json")
    runtime = receipt(root / "runtime.json")
    result = receipt(root / "derived.json")
    check(result["sha256"] == sha(output), "derived bytes")
    check(
        data["raw_sha256"] == digest(decision)
        and data["run_id"] == source.name
        and data["image_sha256"] == k
        and data["model"] == runtime["model"] == MODEL
        and data["effort"] == runtime["effort"] == EFFORT,
        "decision binding",
    )
    check(
        data["pdf_sha256"] == row["page_pdf_sha256"]
        and data["words_sha256"] == row["words_sha256"]
        and data["word_count"] == row["word_count"],
        "native identity",
    )
    files = bindings(row, base)
    check(runtime["input_digests"] == {n: s for n, (_, s) in files.items()}, "runtime files")
    check(
        row["inputs"] == data["inputs"] and data["source_ocr_sha256"] == digest(row["inputs"]), "OCR hashes"
    )
    revisions = load(MODELS)
    raw_runs = {}
    with tempfile.TemporaryDirectory(dir=AREA) as t:
        ws = Path(t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MarkupResemblesLocatorWarning)
            size, choices, alerts, initial = workspace(row, base, ws)
        check(
            runtime["blocks_sha256"] == sha(ws / "blocks.json") and data["source_warnings"] == alerts,
            "OCR input blocks",
        )
        for ch in row["inputs"]:
            original = load(ws / (ch + ".json"))
            check(original["revision"] == revisions[ch][1], "unregistered OCR revision")
            raw_runs[ch] = original["run_id"]
            if locked:
                f = run_path(original["run_id"])
                raw = {s: v for s, v in original.items() if s not in ("revision", "run_id")}
                check(
                    manifest(f)["models"][ch] == revisions[ch] and ocr_digests(f)[k] == digest(raw),
                    "raw worker result",
                )
    calls = Counter()
    images = [k]
    for step in range(result["step"] + 1):
        wire = receipt(root / f"turn-{step}-request.json")
        answer = receipt(root / f"turn-{step}-response.json")
        check(
            wire["model"] == MODEL
            and wire["effort"] == EFFORT
            and wire["prompt_sha256"] == hashlib.sha256(wire["prompt"].encode()).hexdigest()
            and (wire["prompt"] == initial if step == 0 else wire["prompt"].startswith(initial))
            and wire["images"] == images,
            "submitted page",
        )
        if (root / f"tool-{step}.json").exists():
            tool = receipt(root / f"tool-{step}.json")
            check(obj(answer["text"]) == tool["request"], "tool request binding")
            calls[tool["request"]["tool"]] += 1
            if tool["image_sha256"]:
                check(sha(root / f"detail-{step}.png") == tool["image_sha256"], "tool image")
                images.append(tool["image_sha256"])
    check(
        sum(calls.values()) == data["tool_calls"] == result["calls"] and obj(answer["text"]) == decision,
        "final response binding",
    )
    expected = reconcile(decision, choices, size)
    for key in ["layout_json", "section_path", "printed_page", "flags", "base", "changes"]:
        check(expected[key] == data[key], "program replay " + key)
    for part in data["layout_json"]:
        rectangular(part["box"], size)
    links = []
    if data["figures"]:
        with Image.open(ROOT / row["image_relpath"]) as img:
            page = img.convert("RGB")
            for n, fig in enumerate(data["figures"], 1):
                rectangular(fig["box"], size)
                original = source / "figures" / f"{k}-{n:03}.png"
                check(
                    str(original.relative_to(ROOT)) == fig["file"] and sha(original) == fig["sha256"],
                    "crop hash",
                )
                with Image.open(original) as im:
                    ref = page.crop(fig["box"])
                    check(
                        im.size == ref.size and im.convert("RGB").tobytes() == ref.tobytes(), "crop pixels"
                    )
                links.append(f"![Figure {n}]({fig['file']})")
    check(
        [{t: f[t] for t in ("caption", "box")} for f in data["figures"]] == expected["figures"],
        "graphic instructions",
    )
    text = (expected["content_md"] + "\n\n" + "\n".join(links)).strip()
    check(text == data["content_md"], "rendered text")
    tables, bad = table_counts(text)
    trace = {
        "image_sha256": k,
        "editor_run": source.name,
        "derived_sha256": sha(output),
        "program_sha256": sha(root / "decision.json"),
        "ocr_runs": raw_runs,
        "pdf_page": row["source_page_num"],
        "source_sha256": row["source_sha256"],
        "word_count": row["word_count"],
        "inputs": runtime["input_digests"],
        "tools": dict(calls),
        "repairs": result["repairs"],
        "uncertainties": decision["uncertainties"],
        "flags": data["flags"],
        "tables": tables,
        "irregular_table_markup": bad,
        "n_figures": len(links),
        "blank": decision["blank"],
    }
    return data, trace


def copy_crop(fig):
    old = ROOT / fig["file"]
    new = CROPS / old.name
    if not new.exists():
        with new.open("xb") as f:
            f.write(old.read_bytes())
        new.chmod(0o400)
    check(not new.is_symlink() and sha(new) == fig["sha256"], "published crop digest")
    fig["file"] = str(new.relative_to(ROOT))


def pack(archive, db, all_rows, by_key, base):
    CROPS.mkdir(mode=0o700, parents=True, exist_ok=True)
    stats = Counter()
    tools = Counter()
    sources = set()
    bases = Counter()
    with (archive / "lineage.jsonl").open("x") as ledger:
        for i, r in enumerate(all_rows):
            k = r["image_sha256"]
            data, trace = replay(r, base, by_key[k])
            print(encoded(trace), file=ledger)
            for fig in data["figures"]:
                copy_crop(fig)
            sources.update(trace["ocr_runs"].values())
            tools.update(trace["tools"])
            bases[data["base"]] += 1
            stats.update(
                images=1,
                figures=trace["n_figures"],
                tables=trace["tables"],
                irregular_table_markup=int(trace["irregular_table_markup"]),
                blank=int(trace["blank"]),
                extra_tools=bool(data["tool_calls"]),
                with_flags=bool(data["flags"]),
                with_edits=bool(data["changes"]),
                declared_uncertain=bool(trace["uncertainties"]),
                repaired=int(data["repaired"]),
            )
            if i % 400 == 399:
                print("replayed", i + 1, flush=True)
    with CAT.open() as f:
        placements = list(csv.DictReader(f, delimiter="\t"))
    check(
        len(placements) == 2415
        and len({r["doc_id"] for r in placements}) == 230
        and set(by_key) == {r["image_sha256"] for r in placements},
        "placement coverage",
    )
    families = {}
    from retrieval.corpus import validate_page

    document_map = {d[0]: d[1:] for d in db.execute("SELECT doc_id, lang, family_id FROM documents")}
    with (
        (archive / "page_ocr.jsonl").open("x") as records,
        (archive / "placements.jsonl").open("x") as traces,
    ):
        for page in placements:
            key = page["image_sha256"]
            data = load(by_key[key] / "pages" / (key + ".json"))
            for f in data["figures"]:
                copy_crop(f)
            out, index = export_page(page, data, ExactHeading())
            check(
                out["section_path"] == data["section_path"] and not index["inherited"], "heading decision"
            )
            for k in ("width_px", "height_px", "page_num"):
                page[k] = int(page[k])
            page["lang"], page["family_id"] = document_map[page["doc_id"]]
            validate_page(ROOT, {**page, **out}, families)
            if page["printed_page"] and data["printed_page"]:
                stats[
                    "label_agree" if page["printed_page"] == data["printed_page"] else "label_differ"
                ] += 1
            index.update(
                printed_catalog=page["printed_page"],
                printed_editor=data["printed_page"],
                editor_run=data["run_id"],
                relative_image=page["image_relpath"],
            )
            print(encoded(out), file=records)
            print(encoded(index), file=traces)
            stats["placements"] += 1
            db.execute(
                "INSERT INTO page_ocr VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    page["page_id"],
                    encoded(out["section_path"]),
                    out["content_md"],
                    encoded(out["layout_json"]),
                    encoded(out["figures"]),
                    VERSION,
                    MODEL,
                    data["source_ocr_sha256"],
                    data["updated_at"],
                ),
            )
    summary = {
        "counts": dict(stats),
        "base": dict(bases),
        "tool_calls": dict(tools),
        "ocr_manifests": {i: sha(run_path(i) / "manifest.json") for i in sorted(sources)},
    }
    print(summary["counts"], summary["tool_calls"])
    write(archive / "summary.json", summary)


def assemble():
    base = (AREA / "sources").resolve()
    registry = {**identity(), "id": MODEL, "effort": EFFORT}
    files, index = prior(base, registry)
    inventory = load(provenance(base, manifest(base), "inventory.json"))
    check(len(index) == len(inventory) == 2392, "pending pages")
    check(not (AREA / "publication").exists(), "publication already sealed")
    for line in LOCK.read_text().splitlines():
        h, f = line.split(maxsplit=1)
        check(sha(ROOT / f) == h, "input digest " + f)
    for p in (ROOT / "corpus").glob("*.tsv"):
        if p.name in ("documents.tsv", "families.tsv", "pages.tsv"):
            check(
                sha(p) == load(CATALOG / "manifest.json")["outputs"]["build/corpus/" + p.name]["sha256"],
                "catalog",
            )
    src = BACKUP if BACKUP.exists() else DB
    check(
        sha(src) == load(CATALOG / "manifest.json")["outputs"]["build/corpus/corpus.sqlite"]["sha256"],
        "database",
    )
    inputs = [
        *files,
        LOCK,
        Path(__file__),
        CAT,
        CATALOG / "manifest.json",
        src,
        base / "manifest.json",
        ROOT / "corpus/pipeline/materialize.py",
        ROOT / "corpus/pipeline/layout.py",
        ROOT / "corpus/pipeline/editor_audit.py",
        ROOT / "retrieval/corpus.py",
        MODELS,
    ]
    with run("astra-publication", inputs, {"edition": VERSION, "placements": 2415}, registry) as archive:
        path = archive / "corpus.sqlite"
        shutil.copyfile(src, path)
        with closing(sqlite3.connect(path)) as db:
            check_db(db, 0)
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                pack(archive, db, inventory, index, base)
                check_db(db, 2415)
        path.chmod(0o400)
        write(
            archive / "publication.json",
            {
                "catalog_sha256": sha(src),
                "database_sha256": sha(path),
                "jsonl_sha256": sha(archive / "page_ocr.jsonl"),
                "edition": VERSION,
            },
        )
    (AREA / "publication").symlink_to(os.path.relpath(archive, AREA), target_is_directory=True)


def select():
    from corpus.native.retain import EDITION, FINAL

    archive = FINAL.resolve(strict=True)
    pub = load(provenance(archive, manifest(archive), "publication.json"))
    new = provenance(archive, manifest(archive), "corpus.sqlite")
    check(sha(new) == pub["database_sha256"] and pub["edition"] == EDITION, "publication")
    check(not (AREA / "installed.json").exists() and sha(DB) != sha(new), "already active")
    with run(
        "astra-activate", [Path(__file__), archive / "manifest.json", new, DB], {"edition": EDITION}
    ) as folder:
        old_sha = sha(DB)
        old = CATALOG / "editions" / (old_sha + ".sqlite")
        old.parent.mkdir(exist_ok=True)
        if not old.exists():
            os.link(DB, old)
        check(sha(old) == old_sha, "previous edition archived")
        if not BACKUP.exists():
            check(sha(DB) == pub["catalog_sha256"], "catalog")
            os.link(DB, BACKUP)
        with tempfile.TemporaryDirectory(dir=CATALOG) as tmp:
            candidate = Path(tmp) / "candidate.sqlite"
            shutil.copyfile(new, candidate)
            candidate.chmod(0o400)
            check(sha(candidate) == pub["database_sha256"] and sha(DB) == old_sha, "candidate integrity")
            record = {
                "prior": str(old.relative_to(ROOT)),
                "prior_sha256": old_sha,
                "active": str(DB.relative_to(ROOT)),
                "active_sha256": sha(candidate),
                "publication_run": archive.name,
                "activation_run": folder.name,
            }
            write(folder / "activation.json", record)
            os.replace(candidate, DB)
            check(sha(DB) == pub["database_sha256"] and sha(old) == old_sha, "activation integrity")
    write(AREA / "installed.json", record)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("assemble", "select"))
    args = parser.parse_args()
    (assemble if args.action == "assemble" else select)()
