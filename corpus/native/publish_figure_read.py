"""Verify the sealed study readings independently and publish a private retrieval-only supplement."""

import hashlib
import os
import tempfile
from collections import Counter
from pathlib import Path

from corpus.native.figure_read import AREA, PIN, EFFORT, MODEL, source, prior, settings
from corpus.pipeline.materialize import CATALOG, encoded, load, manifest, provenance
from corpus.pipeline.figure_ocr import check, inspect_crop, page_box, search_string
from infra.record import ROOT, run, sha, write

PROMPT = ROOT / "corpus/pipeline/figure_ocr.txt"
DESTINATION = AREA / "edition"


def replay(folder, key, row, workspace):
    """Check that the stored transcript derives from exactly these source pixels and turns."""
    meta = manifest(folder)
    sent = []

    def file(name):
        return provenance(folder, meta, f"{key}/{name}")

    def receive(turn, prompt, images):
        check(len(sent) == turn, "turn order")
        request = file(f"turn-{turn}-request.json")
        response = file(f"turn-{turn}-response.json")
        digests = [sha(i) for i in images]
        for path, digest in zip(images, digests, strict=True):
            if path.parent == workspace:
                check(sha(file(path.name)) == digest, "PDF magnification")
        expected = dict(
            model=MODEL,
            effort=EFFORT,
            prompt=prompt,
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            images=digests,
        )
        check(load(request) == expected, "input changed")
        sent.append(dict(request_sha256=sha(request), response_sha256=sha(response), images=digests))
        return load(response)["text"]

    result = inspect_crop(
        row["packet"], ROOT / row["pdf"], ROOT / row["page"], ROOT / row["figure"], workspace, receive
    )
    expected_turns = {f"turn-{i}-{s}.json" for i in range(len(sent)) for s in ("request", "response")}
    check(expected_turns == {p.name for p in (folder / key).glob("turn-*")}, "unmatched transcript")
    check(
        {p.name for p in workspace.glob("*.png")} == {p.name for p in (folder / key).glob("*.png")},
        "unmatched render",
    )
    check(result == load(file("result.json")), "replay differs from stored reading")
    for region in result["regions"]:
        l, t, r, b = page_box(region[:4], row["packet"]["box_px"])
        x, y, a, z = row["packet"]["box_px"]
        check(x <= l < r <= a and y <= t < b <= z, "invalid region projection")
    return result, sent


def streams(out, rows, index):
    counts, status = Counter(), Counter()
    placements = {}
    prompt_sha256 = sha(PROMPT)
    with (
        (out / "readings.jsonl").open("x", encoding="utf-8") as readings,
        (out / "search.jsonl").open("x", encoding="utf-8") as search,
        (out / "lineage.jsonl").open("x", encoding="utf-8") as lineage,
    ):
        for key in sorted(rows):
            row = rows[key]
            packet = row["packet"]
            check(key == packet["crop_sha256"], "invalid key")
            with tempfile.TemporaryDirectory(dir=AREA) as tmp:
                result, turns = replay(index[key], key, row, Path(tmp))
            data = dict(
                **packet,
                model=MODEL,
                effort=EFFORT,
                prompt_sha256=prompt_sha256,
                **result,
                retrieval_only=True,
            )
            print(encoded(data), file=readings)
            text = search_string(result)
            if text:
                print(encoded(dict(id=key, text=text)), file=search)
            for ref in row["placements"]:
                page, n = ref.rsplit("_f", 1)
                check(ref not in placements and n == f"{int(n):03d}" and int(n) > 0, "placement ID")
                placements[ref] = dict(
                    id=ref,
                    page_id=page,
                    figure_on_page=int(n),
                    image_sha256=packet["image_sha256"],
                    box_px=packet["box_px"],
                    crop_sha256=key,
                )
            print(
                encoded(
                    dict(
                        item=key,
                        run=index[key].name,
                        packet=packet,
                        placements=row["placements"],
                        turns=turns,
                        status=result["status"],
                        result_sha256=hashlib.sha256(encoded(result).encode()).hexdigest(),
                    )
                ),
                file=lineage,
            )
            zooms = len(turns[-1]["images"]) - 3
            status[result["status"]] += 1
            counts.update(
                crops=1,
                placements=len(row["placements"]),
                shared_crops=int(len(row["placements"]) > 1),
                regions=len(result["regions"]),
                uncertain_regions=sum(r[5] for r in result["regions"]),
                search_entries=int(bool(text)),
                zoom_requests=zooms,
                format_repairs=len(turns) - 1 - zooms,
            )
    with (out / "placements.jsonl").open("x", encoding="utf-8") as target:
        for ref in sorted(placements):
            print(encoded(placements[ref]), file=target)
    check(counts["placements"] == len(placements) and counts["crops"] == len(rows), "coverage")
    return dict(counts=dict(counts), status=dict(status), retrieval_only=True)


def publish():
    check(not os.path.lexists(DESTINATION), "already published")
    db, rows = source()
    files, index = prior(rows)
    check(set(index) == set(rows), "outstanding or unassigned reading")
    paths = [
        db,
        db.parent / "manifest.json",
        PIN,
        PROMPT,
        Path(__file__),
        ROOT / "benchmark/LOCK.sha256",
        ROOT / "protocols/P2.sha256",
        *files,
    ]
    params = dict(protocol_sha256=sha(PIN), retrieval_only=True)
    with run("figure-index", paths, params, settings()) as out:
        summary = streams(out, rows, index)
        initial = load(out / "start.json")["inputs_sha256"]
        check(all(sha(ROOT / f) == h for f, h in initial.items()), "input modified during replay")
        check(sha(CATALOG / "corpus.sqlite") == sha(db), "active database changed")
        write(out / "summary.json", summary)
    sealed = manifest(out)
    for name in sealed["outputs_sha256"]:
        provenance(out, sealed, name)
    check(not sealed["abort"] and load(out / "summary.json") == summary, "export incomplete")
    DESTINATION.symlink_to(os.path.relpath(out, AREA), target_is_directory=True)
    print(summary)


if __name__ == "__main__":
    os.umask(0o077)
    publish()
