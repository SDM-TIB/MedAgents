"""S2 · Slides 16–19 · UMLS index · Technical check of the question path with seven constructed inputs. No study question is read."""

import argparse
import json
import time
from pathlib import Path

from step2.s5_umls_concept_search.index.questions import offline

CASES = [
    ("de", "Hypertonie"),
    ("en", "Hypertension"),
    ("fragment", "Aortenstenose"),
    ("context", "Abbildung 2. Echokardiographie bei Patienten mit Aortenstenose."),
    ("none", "Figure 1"),
    ("new", "Phenylketonuria"),
    ("empty", ""),
]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check(index, device="cpu"):
    """Offsets, candidate count, one shared concept for both languages, two negatives, one uncached name."""
    from step2.s5_umls_concept_search.index.query import link_texts, read

    index = Path(index).resolve(strict=True)
    start = time.monotonic()
    items = [{"id": k, "text": v} for k, v in CASES]
    values = link_texts(index, items, device=device, candidates=True)
    artifacts = index if (index / "index.json").is_file() else index / "artifacts"
    sha = read(artifacts / "index.json")["sha256"]
    require(len(values) == len(CASES), "cardinality")
    for x, (ident, text) in zip(values, CASES, strict=True):
        require(ident == x["id"] and x["index_sha256"] == sha, "run")
        for m in x["mentions"]:
            require(m["text"] == text[m["start"] : m["end"]] and len(m["candidates"]) == 32, "spans")
    require(values[0]["cuis"] == values[1]["cuis"] and len(values[0]["cuis"]) == 1, "shared concept")
    require(not values[-1]["mentions"] and not values[4]["mentions"], "negative")
    require(any(m["source"] == "computed" for m in values[5]["mentions"]), "uncached access")
    report = {
        "passed": True,
        "examples": len(CASES),
        "seconds": round(time.monotonic() - start, 3),
        "source": "synthetic technical cases",
        "device": device,
        "index_sha256": sha,
    }
    return values, report


def main():
    offline()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True, help="Private index folder or run folder")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, help="New private folder for the complete output")
    args = p.parse_args()
    values, report = check(args.index, args.device)
    if args.out:
        args.out.mkdir(mode=0o700)
        with (args.out / "output.jsonl").open("x") as f:
            for row in values:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=f)
        with (args.out / "pipeline.json").open("x") as f:
            print(json.dumps(report, indent=2, sort_keys=True), file=f)
    for x in values:
        print(x["id"], x["cuis"], [(m["text"], m["reason"], m["source"]) for m in x["mentions"]])
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
