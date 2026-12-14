"""Reproduce the second technical spot check from the sealed draft-completion order."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from infra.record import ROOT, run, sha, write
from corpus.pipeline.proof import DRAFT, catalogue


def attributes(item, row, lang):
    w, h = int(row["width_px"]), int(row["height_px"])
    text = item["content_md"]
    boxes = [b["box"] for b in item["layout_json"] if len(b["text"]) >= 70]
    return dict(
        table=text.lower().count("<tr") >= 6,
        figure=any((r - a) * (b - t) >= 0.08 * w * h for a, t, r, b in (f["box"] for f in item["figures"])),
        de=lang == "de" and len(text) >= 500,
        columns=len(text) >= 3500
        and any(b[2] < 0.57 * w for b in boxes)
        and any(b[0] > 0.43 * w for b in boxes),
    )


def sample(pool):
    result = []
    taken = set()
    docs = set()
    for mode in ("table", "figure", "de", "columns"):
        rank = lambda k: sha256(f"20261213/{mode}/{k}".encode()).hexdigest()
        keys = sorted((k for k in pool if pool[k]["eligible"][mode]), key=rank)
        current = set()
        n = 0
        for relaxation in range(3):
            for k in keys:
                if n == 3:
                    break
                record = pool[k]
                doc = record["doc_id"]
                if (
                    k in taken
                    or (relaxation == 0 and doc in docs)
                    or (relaxation == 1 and doc in (docs - current))
                ):
                    continue
                n += 1
                result.append(
                    {
                        **record,
                        "stratum": mode,
                        "rank_sha256": rank(k),
                        "relaxation": relaxation,
                        "index": len(result) + 1,
                    }
                )
                taken.add(k)
                docs.add(doc)
                current.add(doc)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    pilots = args.pilot / "lineage.jsonl"
    exclude = {json.loads(s)["image_sha256"] for s in pilots.read_text().splitlines()}
    docfile = ROOT / "corpus/documents.tsv"
    with docfile.open() as f:
        langs = {r["doc_id"]: r["lang"] for r in csv.DictReader(f, delimiter="\t")}
    catalog = catalogue()
    pool = {}
    inputs = []
    records = []
    with (args.run / "outcomes.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            if "error" in rec:
                continue
            records.append(rec)
            k = rec["image_sha256"]
            if k not in exclude:
                path = DRAFT / (k + ".json")
                inputs.append(path)
                item = json.loads(path.read_bytes())
                row = catalog[k]
                assert item["run_id"] == args.run.name and item["model"] == "gpt-6.1-terra"
                pool[k] = dict(
                    image_sha256=k,
                    doc_id=row["doc_id"],
                    page_id=row["page_id"],
                    file=row["image_relpath"],
                    digest=sha(path),
                    eligible=attributes(item, row, langs[row["doc_id"]]),
                )
            if len(records) == 1000:
                break
    assert len(records) == 1000
    chosen = sample(pool)
    with run(
        "terra-sample",
        [
            Path(__file__),
            ROOT / "corpus/pipeline/proof.py",
            pilots,
            ROOT / "protocols/P1-spot.md",
            docfile,
            ROOT / "corpus/pages.tsv",
            *inputs,
        ],
        dict(prefix=1000, drafts=args.run.name, excluded=len(exclude)),
        dict(inspector="gpt-6.3-astra", editor="gpt-6.1-terra"),
    ) as target:
        write(target / "prefix.json", records)
        write(target / "sample.json", chosen)
        print(len(chosen), "images,", len({r["doc_id"] for r in chosen}), "PDFs")


if __name__ == "__main__":
    main()
