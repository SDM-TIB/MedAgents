"""Draw disjoint review packets for four independent sessions and a caption audit."""

import hashlib
import json
import os
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from corpus.native.caption_run import AREA
from corpus.native.prepare import AREA as NATIVE
from corpus.native.prepare import check
from corpus.pipeline.materialize import encoded, manifest, provenance
from infra.record import ROOT, run, sha, write

STRATA = dict(generated=12, other_graphic=12, table=24, dense=24, brief=24)
KEY = "20261213/closure96/"


def rows(db):
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        for pid, k, r, image, body, headers, layout, figs in conn.execute(
            "SELECT page_id,image_sha256,rendered_sha256,image_relpath,content_md,section_path,layout_json,figures "
            "FROM pages JOIN page_ocr USING(page_id) ORDER BY page_id"
        ):
            yield dict(
                page_id=pid,
                image_sha256=k,
                rendered_sha256=r,
                image=image,
                content_md=body,
                section_path=json.loads(headers),
                layout_json=json.loads(layout),
                figures=json.loads(figs),
            )


def draw(edition):
    parent = edition.resolve(strict=True)
    pm = manifest(parent)
    db = provenance(parent, pm, "corpus.sqlite")
    first = (NATIVE / "review-sample").resolve(strict=True)
    exclude = {
        j["page_id"]
        for j in map(json.loads, provenance(first, manifest(first), "items.jsonl").read_text().splitlines())
    }
    pages = list(rows(db))
    blocked = {j["rendered_sha256"] for j in pages if j["page_id"] in exclude}
    check(len(blocked) == len(exclude) == 20, "first review")
    buckets = defaultdict(list)
    for r in pages:
        if r["rendered_sha256"] in blocked:
            continue
        graphics = r["figures"]
        text = r["content_md"]
        if graphics:
            group = (
                "generated"
                if any(f["caption_origin"] == "generated" for f in graphics)
                else "other_graphic"
            )
        elif "<table" in text:
            group = "table"
        elif len(text) >= 3500:
            group = "dense"
        elif len(text.strip()) >= 160:
            group = "brief"
        else:
            continue
        rank = hashlib.sha256((KEY + group + "/" + r["page_id"]).encode()).hexdigest()
        buckets[group].append((rank, r))
    seen = set(blocked)
    used = Counter()
    packets = [[] for _ in range(4)]
    sources = (NATIVE / "sources").resolve(strict=True)
    inputs = [
        db,
        first / "manifest.json",
        parent / "manifest.json",
        sources / "manifest.json",
        Path(__file__),
    ]
    for group, n in STRATA.items():
        draw = []
        docs = set()
        for level in range(1, n + 1):
            for _, r in sorted(buckets[group]):
                doc = r["page_id"][:-6]
                if r["rendered_sha256"] in seen or used[doc] >= level or doc in docs:
                    continue
                k = r["image_sha256"]
                image = ROOT / r["image"]
                single = provenance(sources, manifest(sources), f"packets/{k}/page.pdf")
                check(sha(image) == k, "image mismatch")
                inputs.extend([single, image, *[ROOT / f["file"] for f in r["figures"]]])
                draw.append({**r, "stratum": group, "pdf": str(single.relative_to(ROOT))})
                seen.add(r["rendered_sha256"])
                used[doc] += 1
                docs.add(doc)
                if len(draw) == n:
                    break
            if len(draw) == n:
                break
        check(len(draw) == n, "insufficient pages " + group)
        for i, row in enumerate(draw):
            group_no = i % 4
            row["code"] = f"B{group_no + 1}-{len(packets[group_no]) + 1:02d}"
            packets[group_no].append(row)
    params = dict(
        strata=STRATA,
        seed_prefix=KEY,
        excluded=len(exclude),
        drawn=sum(map(len, packets)),
        documents=len(used),
        method="SHA-256 order with balanced document reuse and unique renders",
    )
    with run("publication-check-sample", inputs, params) as out:
        for i, packet in enumerate(packets, 1):
            check(len(packet) == 24, "packet size")
            d = out / str(i)
            d.mkdir()
            with (d / "items.jsonl").open("x") as f:
                for r in packet:
                    write(
                        d / (r["code"] + ".json"),
                        {k: r.pop(k) for k in ("content_md", "section_path", "figures", "layout_json")},
                    )
                    print(encoded(r), file=f)
        print(params)
        write(out / "selection.json", params)
    (AREA / "review-packets").symlink_to(os.path.relpath(out, AREA), target_is_directory=True)


if __name__ == "__main__":
    os.umask(0o077)
    draw(AREA / "initial")
