"""Lock a stratified sample of 20 already completed transcriptions for a separate visual reader."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from corpus.compare.sample import STRATA, kind, priority
from corpus.native.prepare import AREA, check
from corpus.native.publish import ExactHeading
from corpus.pipeline.layout import export_page
from infra.record import ROOT, run, sha, write


def draw(batch):
    base = (AREA / "sources").resolve()
    index = json.loads((base / "inventory.json").read_bytes())
    # Use the first 800 completed results, irrespective of content, editor choices or alerts.
    finished = [
        r
        for r in map(json.loads, (batch / "outcomes.jsonl").read_text().splitlines())
        if r["state"] == "ok"
    ][:800]
    check(len(finished) == 800, "incomplete source sample")
    known = {r["image_sha256"]: r["sha256"] for r in finished}
    pool = defaultdict(list)
    for r in index:
        k = r["image_sha256"]
        if k not in known:
            continue
        s = kind(json.loads((ROOT / "build/ocr/miner" / (k + ".json")).read_bytes())["result"])
        if s:
            pool[s].append(r)
    docs = set()
    selected = []
    inputs = [
        Path(__file__),
        Path(__file__).with_name("publish.py"),
        ROOT / "corpus/compare/sample.py",
        ROOT / "corpus/pipeline/layout.py",
        base / "manifest.json",
        batch / "start.json",
    ]
    for s in STRATA:
        n = 0
        for r in sorted(pool[s], key=lambda x: priority("audit20", x["image_sha256"])):
            if r["doc_id"] in docs:
                continue
            k = r["image_sha256"]
            file = batch / "pages" / (k + ".json")
            check(sha(file) == known[k], "completed page")
            pdf = base / "packets" / k / "page.pdf"
            image = ROOT / r["image_relpath"]
            check(sha(pdf) == r["page_pdf_sha256"] and sha(image) == k, "source identity")
            out, _ = export_page(r, json.loads(file.read_bytes()), ExactHeading())
            inputs.extend([file, pdf, image, *(ROOT / f["file"] for f in out["figures"])])
            selected.append(
                dict(
                    code=f"A{len(selected) + 1:02d}",
                    stratum=s,
                    page_id=r["page_id"],
                    page_image=r["image_relpath"],
                    pdf=str(pdf.relative_to(ROOT)),
                    record=out,
                )
            )
            docs.add(r["doc_id"])
            n += 1
            if n == 5:
                break
        check(n == 5, "sample size")
    with run(
        "native-review-sample",
        inputs,
        {"scope": "first 800 accepted, 5 per MinerU stratum, unique document", "batch": batch.name},
    ) as folder:
        write(folder / "candidates.json", finished)
        with (folder / "items.jsonl").open("x") as stream:
            for r in selected:
                name = r["code"] + ".json"
                write(folder / name, r.pop("record"))
                print(json.dumps({**r, "reading": str((folder / name).relative_to(ROOT))}), file=stream)
    (AREA / "review-sample").symlink_to(os.path.relpath(folder, AREA), target_is_directory=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    draw(parser.parse_args().batch.resolve())
