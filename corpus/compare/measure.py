"""Fixed paired measurement. Keep the inspection sheet separate from the assignment key."""

import argparse
import csv
import difflib
import html
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from corpus.compare.execute import validate_inputs
from corpus.compare.sample import LOCK, STRATA, priority
from corpus.pipeline.blocks import CHANNELS, blocks, reconcile
from corpus.pipeline.editor_audit import table_counts
from corpus.pipeline.layout import Sections, export_page
from corpus.pipeline.materialize import inspect, rectangular, require
from infra.record import ROOT, run, sha, write
from infra.vision import digest

NAMES = ("astra", "terra")
TAG = re.compile(r"</?[a-zA-Z][\w:-]*(?:\s+[^<>\n]*)?/?>")
LINK = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W_\d]+")


def plain(s):
    return html.unescape(TAG.sub(" ", LINK.sub(" ", s)))


def tokens(s):
    s = unicodedata.normalize("NFKC", s).casefold().replace("\u00ad", "")
    s = re.sub(r"(?<=[^\W\d_])-\s*\n\s*(?=[^\W\d_])", "", s)
    return [t.replace(",", ".") for t in TOKEN.findall(s)]


def overlap(source, candidate):
    if not source and not candidate:
        return 1.0
    return 2 * sum((Counter(source) & Counter(candidate)).values()) / (len(source) + len(candidate))


def native(row):
    pdf = ROOT / "data/original-pdfs" / (row["source_sha256"] + ".pdf")
    if sha(pdf) != row["source_sha256"]:
        raise ValueError("PDF identity")
    with pymupdf.open(pdf) as f:
        return f[int(row["source_page_num"]) - 1].get_text("text", sort=False)


def paired(items, name):
    keep = [x for x in items if x["eligible_" + name]]
    if not keep:
        return {"n": 0}
    families = sorted({x["family"] for x in keep})
    pairs = np.array([[x[k][name] for k in NAMES] for x in keep])
    ids = np.array([families.index(x["family"]) for x in keep])
    diffs = pairs[:, 0] - pairs[:, 1]
    n = len(families)
    rng = np.random.default_rng(20261213)
    indices = rng.integers(0, n, (10000, n))
    sizes = np.bincount(ids)[indices].sum(axis=1)
    delta = np.bincount(ids, weights=diffs)[indices].sum(axis=1) / sizes
    return {
        "n": len(keep),
        "families": n,
        "astra": float(pairs[:, 0].mean()),
        "terra": float(pairs[:, 1].mean()),
        "difference": float(diffs.mean()),
        "interval": np.quantile(delta, [0.025, 0.975]).tolist() if n > 1 else None,
        "astra_higher": int((diffs > 0).sum()),
        "same": int((diffs == 0).sum()),
        "terra_higher": int((diffs < 0).sum()),
        "astra_exact": int((pairs[:, 0] == 1).sum()),
        "terra_exact": int((pairs[:, 1] == 1).sum()),
    }


def snapshot(export):
    return {
        "text": LINK.sub("![Graphic]", export["content_md"]),
        "headings": export["section_path"],
        "figures": [{k: f[k] for k in ("box", "caption")} for f in export["figures"]],
        "boxes": [[b["type"], b["box"]] for b in export["layout_json"]],
    }


def differences(left, right):
    a, b = left["text"].split(), right["text"].split()
    segments = []
    for op, i, j, p, q in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        segments.append(
            {
                "pre": " ".join(a[max(i - 6, 0) : i]),
                "left": " ".join(a[i:j]),
                "right": " ".join(b[p:q]),
                "post": " ".join(a[j : j + 6]),
            }
        )
    return segments


def validate(r, d, p):
    k = r["image_sha256"]
    with Image.open(ROOT / r["image_relpath"]) as im:
        img = im.convert("RGB")
    raw = {x: json.loads((ROOT / "build/ocr" / x / (k + ".json")).read_bytes()) for x in CHANNELS.values()}
    readings, _ = blocks(raw, img.size)
    decision = json.loads((p / k / "decision.json").read_bytes())
    original = reconcile(decision, readings, img.size)
    require(
        d["image_sha256"] == k and d["inputs"] == r["inputs"] and d["raw_sha256"] == digest(decision),
        "decision identity",
    )
    for el in ["section_path", "layout_json", "printed_page", "base", "changes", "flags"]:
        if el in original:
            require(d[el] == original[el], "replay " + el)
    for f, ref in zip(d["figures"], original["figures"], strict=True):
        rectangular(f["box"], img.size)
        require(f["box"] == ref["box"] and f["caption"] == ref["caption"], "graphics")
        file = ROOT / f["file"]
        require(file.is_relative_to(p / "figures") and sha(file) == f["sha256"], "crop hash")
        with Image.open(file) as photo:
            target = img.crop(f["box"])
            require(
                photo.size == target.size and photo.convert("RGB").tobytes() == target.tobytes(),
                "crop pixels",
            )


def lookup(draw, folders):
    table = {}
    for folder in folders:
        meta = json.loads((folder / "manifest.json").read_bytes())
        assert (
            meta["parameters"]["draw"] == draw.name
            and meta["models"]["id"] == "gpt-6.3-astra"
            and meta["models"]["effort"] == "low"
        )
        for name, value in meta["outputs_sha256"].items():
            if sha(folder / name) != value:
                raise ValueError("modified output " + name)
        with (folder / "outcomes.jsonl").open() as f:
            for a in map(json.loads, f):
                k = a["image_sha256"]
                if k in table and table[k][0]["state"] != "transport":
                    raise ValueError("already completed")
                table[k] = (a, folder)
    return table


def produce(draw, folders):
    draw = draw.resolve()
    rows = json.loads((draw / "sample.json").read_bytes())
    validate_inputs(draw, rows)
    folders = [p.resolve() for p in folders]
    data = lookup(draw, folders)
    assert set(data) == {r["image_sha256"] for r in rows}
    docs = ROOT / "corpus/documents.tsv"
    with docs.open() as f:
        families = {d["doc_id"]: d["family_id"] for d in csv.DictReader(f, delimiter="\t")}
    inputs = [
        Path(__file__),
        docs,
        LOCK,
        draw / "sample.json",
        draw / "manifest.json",
        ROOT / "corpus/pipeline/materialize.py",
        ROOT / "corpus/pipeline/editor_audit.py",
        *(p / "manifest.json" for p in folders),
        *(ROOT / "runs" / id_ / "manifest.json" for id_ in sorted({r["baseline_run"] for r in rows})),
    ]
    with run(
        "paired-ocr-check",
        inputs,
        {"families": len({families[r["doc_id"]] for r in rows}), "resamples": 10000, "version": 1},
        {"astra": "gpt-6.3-astra/low", "terra": "gpt-6.1-terra/medium"},
    ) as out:
        blinded = out / "blinded"
        blinded.mkdir()
        views = out / "exports"
        views.mkdir()
        results = []
        candidates = defaultdict(list)
        pages = {}
        for i, r in enumerate(rows):
            k = r["image_sha256"]
            a, p = data[k]
            base = ROOT / "runs" / r["baseline_run"]
            for name in ("width_px", "height_px"):
                r[name] = int(r[name])
            td, _ = inspect(r, locked=True)
            tx = json.loads((base / k / "turn-0-request.json").read_bytes())
            proof = json.loads((p / k / "turn-0-request.json").read_bytes())
            assert tx["images"] == proof["images"] and tx["images"][0] == k
            assert tx["prompt"].split("[USER]\n", 1)[-1] == proof["prompt"].split("[USER]\n", 1)[-1]
            assert "slide 6" in proof["prompt"] and "slide 6" not in tx["prompt"]
            source = tokens(native(r))
            numbers = [w for w in source if w[0].isdigit()]
            rec = {
                "image": k,
                "page_id": r["page_id"],
                "stratum": r["stratum"],
                "family": families[r["doc_id"]],
                "native": len(source),
                "native_numbers": len(numbers),
                "eligible_text": len(source) >= 100,
                "eligible_numbers": len(source) >= 100 and len(numbers) >= 5,
            }
            snaps = {}
            for arm, run_path, fname in [
                ("astra", p, p / "pages" / (k + ".json")),
                ("terra", base, ROOT / "build/page_ocr" / (k + ".json")),
            ]:
                times = [
                    json.loads(f.read_bytes())["seconds"]
                    for f in (run_path / k).glob("turn-*-response.json")
                ]
                summary = {"valid": 0, "text": 0.0, "numbers": 0.0, "seconds": sum(times)}
                if arm == "terra" or a["state"] == "ok":
                    d = td if arm == "terra" else json.loads(fname.read_bytes())
                    if arm == "astra":
                        validate(r, d, p)
                    view, placement = export_page(r, d, Sections())
                    write(views / f"{k}-{arm}.json", view)
                    snaps[arm] = snapshot(view)
                    words = tokens(plain(view["content_md"]))
                    values = [w for w in words if w[0].isdigit()]
                    num, malformed = table_counts(view["content_md"])
                    summary.update(
                        valid=1,
                        text=overlap(source, words),
                        numbers=overlap(numbers, values),
                        figures=len(view["figures"]),
                        tables=num,
                        malformed_table=int(malformed),
                        flags=int(bool(d["flags"])),
                        tools=int(bool(d["tool_calls"])),
                        repairs=int(d["repaired"]),
                        auto_crop=int(bool(d["zoom"])),
                        heading=int(bool(view["section_path"])),
                        printed_page=d["printed_page"],
                        label_match=int(d["printed_page"] == r["printed_page"])
                        if r["printed_page"]
                        else None,
                        caption=sum(bool(f["caption"]) for f in view["figures"]),
                        unplaced=sum(t["method"] == "end" for t in placement["placements"]),
                    )
                rec[arm] = summary
            if len(snaps) == 2:
                for field in ("text", "figures", "boxes", "headings"):
                    rec[field + "_changed"] = snaps["astra"][field] != snaps["terra"][field]
                rec["changed"] = snaps["astra"] != snaps["terra"]
                candidates[(r["stratum"], rec["changed"])].append(k)
                pages[k] = (snaps, r)
            results.append(rec)
        key = {}
        manifest = []
        for stratum in STRATA:
            for different, maxn in [(True, 6), (False, 1)]:
                ordered = sorted(candidates[stratum, different], key=lambda k: priority("visual", k))
                for k in ordered[:maxn]:
                    snaps, r = pages[k]
                    arms = list(NAMES)
                    if int(priority("side", k), 16) % 2:
                        arms.reverse()
                    code = f"V{len(key) + 1:02d}"
                    key[code] = {"left": arms[0], "right": arms[1], "image": k}
                    manifest.append({"code": code, "stratum": stratum, "same": not different})
                    left, right = [snaps[t] for t in arms]
                    write(
                        blinded / (code + ".json"),
                        {
                            "image": r["image_relpath"],
                            "left": left,
                            "right": right,
                            "diff": differences(left, right),
                        },
                    )
        write(blinded / "items.json", manifest)
        write(out / "mapping.json", key)
        write(out / "pairs.json", results)
        stats = {
            "overall": {z: paired(results, z) for z in ("text", "numbers")},
            "strata": {
                s: {z: paired([r for r in results if r["stratum"] == s], z) for z in ("text", "numbers")}
                for s in STRATA
            },
        }
        stats["changes"] = dict(
            Counter(k for r in results for k, v in r.items() if k.endswith("changed") and v)
        )
        for arm in NAMES:
            items = [r[arm] for r in results]
            stats[arm] = {
                k: sum(r.get(k, 0) for r in items)
                for k in (
                    "valid",
                    "figures",
                    "tables",
                    "malformed_table",
                    "flags",
                    "tools",
                    "repairs",
                    "auto_crop",
                    "heading",
                    "caption",
                    "unplaced",
                )
            }
            stats[arm]["median_seconds"] = statistics.median(r["seconds"] for r in items if r["valid"])
        write(out / "stats.json", stats)
        print("Paired data sealed, visual cases", len(manifest))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("draw", type=Path)
    a.add_argument("folders", type=Path, nargs="+")
    opts = a.parse_args()
    produce(opts.draw, opts.folders)
