"""Draw the paired sample without letting the new editor read the comparator."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from bs4 import BeautifulSoup

from infra.record import ROOT, run, sha, write

HERE = Path(__file__).parent
LOCK = ROOT / "protocols/P1-compare.sha256"
SLIDE = ROOT.parent / "praesentation/praesentation.html"
STRATA = ("figure", "table", "dense", "short")


def priority(s, k):
    return hashlib.sha256(f"20261213/{s}/{k}".encode()).hexdigest()


def kind(data):
    ids = {b["type"] for b in data}
    chars = sum(len(b.get("content") or "") for b in data)
    if "image" in ids:
        return "figure"
    if "table" in ids:
        return "table"
    if chars >= 3500:
        return "dense"
    if chars >= 160:
        return "short"
    return None


def take(s, rows, n=50):
    pool = sorted(rows, key=lambda a: priority(s, a["image_sha256"]))
    picks = []
    counts = Counter()
    seen = set()
    if len(pool) < n:
        raise ValueError((s, len(pool)))
    for cap in range(1, n + 1):
        for r in pool:
            d = r["doc_id"]
            k = r["image_sha256"]
            if k in seen or counts[d] >= cap:
                continue
            picks.append(r)
            counts[d] += 1
            seen.add(k)
            if len(picks) == n:
                return picks
    raise ValueError("Insufficient unique images")


def example():
    s = BeautifulSoup(SLIDE.read_text(), "html.parser").select("section")[5].select_one(".ocr-target")
    fields = [s.select_one(".ocr-section").get_text(" ", strip=True)]
    examples = s.select("pre")
    assert len(examples) == 3
    for name, e in zip(("content_md", "layout_json", "figures"), examples, strict=True):
        fields.append(name + "\n" + e.get_text().strip())
    return "\n\n".join(fields)


def draw(folder):
    folder = folder.resolve()
    catalog = ROOT / "corpus/pages.tsv"
    ban = ROOT / "protocols/P1-inspection.tsv"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    assert manifest["models"]["id"] == "gpt-6.1-terra" and manifest["models"]["effort"] == "medium"
    assert manifest["abort"] is None
    with ban.open() as f:
        excluded = {r["image_sha256"] for r in csv.DictReader(f, delimiter="\t")}
    with catalog.open() as f:
        catalogue = list(csv.DictReader(f, delimiter="\t"))
    with (folder / "outcomes.jsonl").open() as f:
        completed = {r["image_sha256"] for r in map(json.loads, f) if "error" not in r}
    pool = defaultdict(list)
    seen = set()
    for r in sorted(catalogue, key=lambda x: x["page_id"]):
        k = r["image_sha256"]
        visual = r["rendered_sha256"]
        if k not in completed or k in excluded or visual in seen or k.startswith("d35f7063"):
            continue
        seen.add(visual)
        s = kind(json.loads((ROOT / "build/ocr/miner" / (k + ".json")).read_bytes())["result"])
        if s:
            pool[s].append(r)
    cols = [take(s, pool[s]) for s in STRATA]
    rows = []
    for worker, rr in enumerate(zip(*cols, strict=True), 1):
        for s, r in zip(STRATA, rr, strict=True):
            k = r["image_sha256"]
            src = ROOT / "build/page_ocr" / (k + ".json")
            ref = folder / k / "derived.json"
            if (
                sha(ref) != manifest["outputs_sha256"][str(ref.relative_to(folder))]
                or sha(src) != json.loads(ref.read_bytes())["sha256"]
            ):
                raise ValueError("Terra digest mismatch")
            data = json.loads(src.read_bytes())
            assert data["model"] == "gpt-6.1-terra" and data["run_id"] == folder.name
            rows.append(
                {
                    **r,
                    "worker": worker,
                    "stratum": s,
                    "baseline_sha256": sha(src),
                    "baseline_run": folder.name,
                    "inputs": data["inputs"],
                }
            )
    assert len({r["rendered_sha256"] for r in rows}) == 200
    with run(
        "ocr-pair-draw",
        [
            Path(__file__),
            SLIDE,
            catalog,
            ban,
            folder / "manifest.json",
            LOCK,
            HERE / "directive.txt",
            ROOT / "protocols/P1-compare.md",
        ],
        {
            "eligible": {s: len(pool[s]) for s in STRATA},
            "selected": len(rows),
            "documents": len({r["doc_id"] for r in rows}),
        },
    ) as p:
        write(p / "sample.json", rows)
        (p / "excerpt.txt").write_text(example() + "\n")
        print("selected", Counter(x["stratum"] for x in rows), "docs", len({x["doc_id"] for x in rows}))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("baseline", type=Path)
    draw(a.parse_args().baseline)
