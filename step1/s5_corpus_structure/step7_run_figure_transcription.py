"""S5 · Step 7 · Transcribe the printed text inside every distinct figure crop.

Input:  build/caption-edition/initial (step 5) as the active corpus, build/astra-native-v1/sources
        (one-page PDFs from S4), page images and figure crops
Output: runs/<id>-figure-labels-*/<crop_sha256>/ with every request, response, PDF magnification and
        result.json, plus inventory.json and outcomes.jsonl; linked as build/figure-ocr-v1/batch-<id>
Run:    python -m step1.s5_corpus_structure.step7_run_figure_transcription [--limit N]

Model and reasoning effort come from step1/models.json (figure_transcription). A crop that appears on
several placements is read once (625 distinct crops for 631 placements in the study). The session sees
the page image, the crop and the one-page PDF, and may magnify PDF regions
(transcribe_figures.inspect_crop). The readings never change corpus.sqlite.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from core.llm import ChatClient, TransportError, load_step1_models
from core.record import ROOT, now, run, sha, write
from step1.s5_corpus_structure.lib.records import CATALOG, MODELS, check, load, manifest, provenance
from step1.s5_corpus_structure.lib.session import compatible, pinned, submit
from step1.s5_corpus_structure.step4_run_captions import inventory as placements
from step1.s5_corpus_structure.transcribe_figures import inspect_crop

HERE = Path(__file__).resolve().parent
CONFIG = load_step1_models(MODELS)["figure_transcription"]
MODEL = CONFIG["model"]
EFFORT = CONFIG.get("reasoning_effort")
AREA = ROOT / "build/figure-ocr-v1"
PIN = ROOT / "protocols/figure-ocr.sha256"        # study protocol lock; its digest is recorded in every batch
PROMPT = HERE / "figure_transcription_prompt.txt"
SOURCES = ROOT / "build/astra-native-v1/sources"
INPUT = ROOT / "build/caption-edition/initial"
CROPS = 625                                       # distinct figure crops in the study edition
FIGURES = 631                                     # figure placements in the study edition


def inventory(db):
    """One entry per distinct crop, with all placements that show it."""
    result = {}
    sources = SOURCES.resolve(strict=True)
    packets = {r["image_sha256"]: r for r in load(provenance(sources, manifest(sources), "inventory.json"))}
    for ref, row in placements(db).items():
        src = row["packet"]
        im = src["image_sha256"]
        key = src["crop_sha256"]
        info = packets[im]
        packet = dict(
            image_sha256=im,
            crop_sha256=key,
            box_px=src["box_px"],
            page_size_px=[int(info["width_px"]), int(info["height_px"])],
            page_pdf_sha256=info["page_pdf_sha256"],
        )
        path = sources / "packets" / im / "page.pdf"
        base = dict(packet=packet, figure=row["figure"], page=info["image_relpath"], pdf=str(path.relative_to(ROOT)))
        selected = result.setdefault(key, dict(**base, placements=[]))
        check(all(selected[k] == v for k, v in base.items()), "inconsistent duplicate")
        selected["placements"].append(ref)
    check(len(result) == CROPS and sum(len(r["placements"]) for r in result.values()) == FIGURES, "figure coverage")
    return result


def perform(client, folder, key, row):
    work = folder / key
    work.mkdir()

    def send(turn, q, images):
        return submit(client, work, turn, q, images)

    result = inspect_crop(row["packet"], ROOT / row["pdf"], ROOT / row["page"], ROOT / row["figure"], work, send)
    write(work / "result.json", result)
    return dict(
        key=key,
        status="ok",
        action=result["status"],
        regions=len(result["regions"]),
        sha256=sha(work / "result.json"),
        finished=now(),
    )


def source():
    """The caption edition must be the installed corpus. The prompt must be the study prompt."""
    parent = INPUT.resolve(strict=True)
    db = provenance(parent, manifest(parent), "corpus.sqlite")
    check(
        sha(db) == sha(CATALOG / "corpus.sqlite") == load(ROOT / "build/caption-edition/installed.json")["active_sha256"],
        "edition identity",
    )
    pinned(PIN, "corpus/pipeline/figure_ocr.txt", PROMPT)
    return db, inventory(db)


def prior(rows):
    """Finished crops of all earlier batches: crop -> batch folder."""
    index, inputs = {}, []
    for link in sorted(AREA.glob("batch-*")):
        folder = link.resolve(strict=True)
        meta = manifest(folder)
        compatible(meta, MODEL, EFFORT, PIN, rows, load(provenance(folder, meta, "inventory.json")))
        inputs.append(folder / "manifest.json")
        for r in map(json.loads, provenance(folder, meta, "outcomes.jsonl").read_text().splitlines()):
            if r["status"] != "ok":
                continue
            k = r["key"]
            check(
                k in rows and k not in index and sha(provenance(folder, meta, k + "/result.json")) == r["sha256"],
                "duplicate or stale",
            )
            index[k] = folder
    return inputs, index


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", default=None, help="OpenAI-compatible base URL (or LLM_BASE_URL)")
    parser.add_argument("--limit", type=int, default=None, help="Transcribe at most N pending crops")
    args = parser.parse_args()
    check(args.limit is None or args.limit > 0, "limit")
    AREA.mkdir(exist_ok=True, mode=0o700)
    db, rows = source()
    prior_files, index = prior(rows)
    pending = sorted(k for k in rows if k not in index)[: args.limit]
    check(pending, "all crops are complete")
    client = ChatClient(MODEL, endpoint=args.endpoint, effort=EFFORT)
    params = dict(pending=len(pending), completed=len(index), protocol=sha(PIN))
    counts = Counter()
    sources = SOURCES.resolve(strict=True)
    inputs = [db.parent / "manifest.json", db, sources / "manifest.json", PIN, PROMPT, Path(__file__), *prior_files]
    with run("figure-labels", inputs, params, client.identity()) as out:
        (AREA / ("batch-" + out.name)).symlink_to(os.path.relpath(out, AREA), target_is_directory=True)
        write(out / "inventory.json", rows)
        with (out / "outcomes.jsonl").open("x") as f:
            for key in pending:
                try:
                    r = perform(client, out, key, rows[key])
                except TransportError as exc:
                    r = dict(key=key, status="transport", reason=str(exc)[:65])
                except Exception as exc:
                    r = dict(key=key, status="invalid", exception=type(exc).__name__, reason=str(exc)[:180])
                counts[r["status"]] += 1
                print(json.dumps(r), file=f, flush=True)
                # Stop early on a broken endpoint or a systematically invalid output format.
                if counts["invalid"] >= 10 or counts["transport"] >= 10:
                    break
        write(out / "summary.json", dict(counts=counts, total=len(rows), previous=len(index)))
        print(dict(counts))
    return 0 if counts["ok"] == len(pending) else 2


if __name__ == "__main__":
    raise SystemExit(main())
