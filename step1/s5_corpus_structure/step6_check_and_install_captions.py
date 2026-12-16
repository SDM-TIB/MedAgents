"""S5 · Step 6 · Check the caption edition offline, then install it as the active corpus.

Input:  build/caption-edition/initial (step 5), its parent build/astra-native-v1/publication-v1.1,
        the two visual review samples and their review files
Output: runs/<id>-caption-integrity-*/checks.json and cases.json;
        with --install: runs/<id>-caption-install-*/activation.json, build/corpus/corpus.sqlite replaced,
        build/caption-edition/installed.json
Run:    python -m step1.s5_corpus_structure.step6_check_and_install_captions
        python -m step1.s5_corpus_structure.step6_check_and_install_captions --install runs/<integrity run>

No model is called. The check walks all 2,415 placements and requires that the caption edition differs
from its parent only in the figure entries, that every caption follows from its stored decision, and
that every catalogued PDF, page image and crop still has its digest. It also joins the 116 pages of the
two visual spot checks (20 early pages, 96 additional pages; reader: a second model family) to the
released page views and lists every page that reader marked material or unclear. The spot check is a
record, not a correctness estimate, and it changes no page.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from core.record import ROOT, run, sha, write
from step1.s1_split_dedup.lib.inputs import read_only
from step1.s5_corpus_structure.lib.records import (
    PLACEMENTS,
    UNIQUE_IMAGES,
    check_db,
    manifest,
    provenance,
    validate_page,
)

STORE = ROOT / "build/corpus"
NATIVE = ROOT / "build/astra-native-v1"
AREA = ROOT / "build/caption-edition"
ACTIVE = STORE / "corpus.sqlite"
REVIEWS = [ROOT / f"runs/close-review-b{i}/review.jsonl" for i in range(1, 5)]
FIRST = ROOT / "runs/native-visual-fable-20/review.jsonl"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as src:
        for line in src:
            yield json.loads(line)


def product(directory, name):
    return provenance(directory, manifest(directory), name)


def reviews(folder, n, codes, review_path):
    items = list(rows(product(folder, f"{n}/items.jsonl" if n else "items.jsonl")))
    answers = list(rows(review_path))
    check([x["code"] for x in items] == codes == [x["code"] for x in answers], "sample identities")
    for item, result in zip(items, answers, strict=True):
        check(result["verdict"] in {"clean", "minor", "material", "unclear"}, "verdict")
        check(len(result["checks"]) >= 3 and all(c.strip() for c in result["checks"]), "check list")
        if n:
            page = read(product(folder, f"{n}/{item['code']}.json"))
            check(len(page["figures"]) == result["figures_checked"], "number of figure checks")
            check(type(result["pdf_zoom"]) is bool, "review detail flag")
            check(sha(ROOT / item["image"]) == item["image_sha256"], "review image")
        else:
            page = None
        yield item, result, page


def sample():
    start = (NATIVE / "review-sample").resolve(strict=True)
    recent = (AREA / "review-packets").resolve(strict=True)
    packets = list(reviews(start, None, [f"A{i:02d}" for i in range(1, 21)], FIRST))
    for n, file in enumerate(REVIEWS, 1):
        packets.extend(reviews(recent, n, [f"B{n}-{i:02d}" for i in range(1, 25)], file))
    index = {r["page_id"]: (r, result, view) for r, result, view in packets}
    check(len(index) == 116, "sample overlap")
    counts = {}
    for label, series in [("early", packets[:20]), ("additional", packets[20:])]:
        counts[label] = {
            "pages": len(series),
            "documents": len({m["page_id"][:-6] for m, _, _ in series}),
            "checks": sum(len(x["checks"]) for _, x, _ in series),
            "verdicts": Counter(x["verdict"] for _, x, _ in series),
        }
    counts["additional"].update(
        figure_checks=sum(x["figures_checked"] for _, x, _ in packets[20:]),
        detail_flag=sum(x["pdf_zoom"] for _, x, _ in packets[20:]),
    )
    return index, counts


def audit():
    parent = (NATIVE / "publication-v1.1").resolve(strict=True)
    edition = (AREA / "initial").resolve(strict=True)
    packets = (AREA / "review-packets").resolve(strict=True)
    sample1 = (NATIVE / "review-sample").resolve(strict=True)
    current = product(edition, "corpus.sqlite")
    jsonl = product(edition, "page_ocr.jsonl")
    prior = product(parent, "page_ocr.jsonl")
    ledger = product(edition, "lineage.jsonl")
    record = read(product(edition, "publication.json"))
    check(
        record["database_sha256"] == sha(current)
        and record["jsonl_sha256"] == sha(jsonl)
        and record["parent"] == parent.name,
        "edition",
    )
    sampled, results = sample()
    inputs = [Path(__file__), current, jsonl, prior, ledger, FIRST, *REVIEWS]
    inputs.extend(f / "manifest.json" for f in (edition, parent, packets, sample1))
    inputs.extend(
        ROOT / f
        for f in [
            "step1/s5_corpus_structure/generate_captions.py",
            "step1/s1_split_dedup/lib/inputs.py",
            "step1/s5_corpus_structure/lib/records.py",
            "protocols/captions.sha256",
        ]
    )
    with run(
        "caption-integrity",
        inputs,
        {"edition": record["edition"], "mode": "offline", "additional_sample": 96},
        {
            "page_editor": "gpt-6.3-astra",
            "figure_reader": "gpt-6.3-astra",
            "visual_checks": "claude-fable-5-2",
        },
    ) as out:
        seen, families, pages, crops, figure_images = set(), {}, set(), {}, set()
        counts, origins, extra, status = Counter(), Counter(), Counter(), Counter()
        generated = Counter()
        missing, followups = {}, []
        events = iter(rows(ledger))
        with read_only(current) as db:
            factory = db.row_factory
            db.row_factory = None
            check_db(db, PLACEMENTS)
            db.row_factory = factory
            docs = {
                d["doc_id"]: d["page_count"]
                for d in db.execute("SELECT doc_id,page_count,pdf_relpath FROM documents")
                if sha(STORE / d["pdf_relpath"]) == d["doc_id"]
            }
            check(
                len(docs) == db.execute("SELECT count(*) FROM documents").fetchone()[0] == 230,
                "PDF inventory",
            )
            records = db.execute("""SELECT p.*,d.lang,d.family_id,o.* FROM pages p JOIN documents d USING(doc_id)
                               JOIN page_ocr o USING(page_id) ORDER BY p.page_id""")
            for before, after, row in zip(rows(prior), rows(jsonl), records, strict=True):
                item = dict(row)
                for k in ("layout_json", "figures", "section_path"):
                    item[k] = json.loads(item[k])
                pid = item["page_id"]
                check(
                    pid not in pages
                    and after.keys() == {"page_id", "layout_json", "figures", "content_md", "section_path"},
                    "page identity",
                )
                check(all(item[k] == v for k, v in after.items()), "JSONL and database")
                check(
                    {**after, "figures": before["figures"]} == before,
                    "page text, order, layout, sections changed",
                )
                validate_page(item, families)
                pages.add(pid)
                if pid in sampled:
                    source, review, view = sampled[pid]
                    check(item["rendered_sha256"] not in seen, "overlap by render")
                    seen.add(item["rendered_sha256"])
                    if view is not None:
                        check(
                            view == {k: after[k] for k in after if k != "page_id"}
                            and source["image_sha256"] == item["image_sha256"],
                            "review and released view",
                        )
                    if review["verdict"] in ("unclear", "material"):
                        missing[source["code"]] = {
                            "verdict": review["verdict"],
                            "page_id": pid,
                            "image": item["image_sha256"],
                            "explicit_figure_text": any(
                                r["type"] == "figure_text" for r in after["layout_json"]
                            ),
                        }
                if after["figures"]:
                    counts["figure_pages"] += 1
                    figure_images.add(item["image_sha256"])
                for i, (old, fig) in enumerate(zip(before["figures"], after["figures"], strict=True), 1):
                    event = next(events)
                    q = event["packet"]["packet"]
                    check(
                        event["item"] == f"{pid}_f{i:03d}"
                        and q["page_id"] == pid
                        and q["page"] == item["page_num"]
                        and q["pages"] == docs[item["doc_id"]]
                        and q["document_sha256"] == item["doc_id"]
                        and q["image_sha256"] == item["image_sha256"]
                        and q["crop_sha256"] == fig["sha256"]
                        and q["box_px"] == fig["box"],
                        "source binding",
                    )
                    check(
                        {k: fig[k] for k in old if k != "caption"}
                        == {k: v for k, v in old.items() if k != "caption"},
                        "figure identity",
                    )
                    check(
                        old["caption"] == fig["caption_before"] == q["caption"] and fig["caption"].strip(),
                        "caption history",
                    )
                    origin = fig["caption_origin"]
                    check(
                        origin == event["origin"]
                        and fig["caption"]
                        == (
                            old["caption"] if origin == "printed" else event["decision"]["caption"].strip()
                        ),
                        "decision and caption",
                    )
                    check(
                        fig["caption_source_page"] == event["decision"]["source_page"]
                        and 1 <= fig["caption_source_page"] <= q["pages"],
                        "caption reference",
                    )
                    check(after["content_md"].count("](" + fig["file"] + ")") == 1, "unique reference")
                    check(crops.setdefault(fig["file"], fig["sha256"]) == fig["sha256"], "crop alias")
                    if origin == "generated":
                        generated[fig["kind"]] += 1
                    if q["page"] != fig["caption_source_page"]:
                        followups.append(
                            {
                                "item": event["item"],
                                "target": q["page"],
                                "caption_page": fig["caption_source_page"],
                            }
                        )
                    counts["placements"] += 1
                    if not old["caption"].strip():
                        extra[origin] += 1
                    origins[origin] += 1
                    status[fig["crop_status"]] += 1
        check(next(events, None) is None and len(seen) == 116, "exhaustive join")
        summary = read(product(edition, "summary.json"))
        check(
            origins == summary["origins"]
            and status == summary["status"]
            and counts["placements"] == summary["counts"]["placements"]
            and sum(extra.values()) == summary["counts"]["missing_before"],
            "receipt totals",
        )
        check(len(families) == UNIQUE_IMAGES and len(set(families.values())) == 40, "catalog population")
        counts.update(
            pages=len(pages),
            documents=len(docs),
            unique_images=len(families),
            unique_crops=len(crops),
            graphic_images=len(figure_images),
            families=len(set(families.values())),
        )
        evidence = {
            "database": record["database_sha256"],
            "jsonl": record["jsonl_sha256"],
            "counts": counts,
            "origins": origins,
            "previously_empty": extra,
            "generated_by_kind": generated,
            "status": status,
            "other_caption_page": len(followups),
            "reviews": results,
            "unique_review_renders": len(seen),
        }
        write(out / "checks.json", evidence)
        write(out / "cases.json", {"other_caption_page": followups, "flagged": missing})
        print(json.dumps(evidence, sort_keys=True))
    return out


def install(receipt):
    """Promote a sealed snapshot. Call only when no preprocessing reader is active."""
    receipt = receipt.resolve(strict=True)
    current = (AREA / "initial").resolve(strict=True)
    accepted = read(product(receipt, "checks.json"))
    candidate = product(current, "corpus.sqlite")
    active = read(NATIVE / "installed.json")
    check(not (AREA / "installed.json").exists(), "caption edition already installed")
    check(
        accepted["database"] == sha(candidate) and sha(ACTIVE) == active["active_sha256"],
        "generation mismatch",
    )
    check(sha(current / "page_ocr.jsonl") == accepted["jsonl"], "JSONL mismatch")
    check(
        not any(ACTIVE.with_name(ACTIVE.name + s).exists() for s in ("-wal", "-journal", "-shm")),
        "active writer",
    )
    archived = STORE / "editions" / (active["active_sha256"] + ".sqlite")
    if not archived.exists():
        os.link(ACTIVE, archived)
    check(sha(archived) == active["active_sha256"], "archive")
    inputs = [Path(__file__), receipt / "manifest.json", current / "manifest.json", archived, candidate]
    with (
        run("caption-install", inputs, {"check": receipt.name}) as out,
        tempfile.TemporaryDirectory(dir=STORE) as tmp,
    ):
        stage = Path(tmp) / "corpus.sqlite"
        shutil.copyfile(candidate, stage)
        stage.chmod(0o400)
        check(sha(stage) == accepted["database"] and sha(ACTIVE) == sha(archived), "active file changed")
        entry = {
            "active": "build/corpus/corpus.sqlite",
            "active_sha256": accepted["database"],
            "prior": str(archived.relative_to(ROOT)),
            "prior_sha256": active["active_sha256"],
            "activation_run": out.name,
            "publication_run": current.name,
            "checks_run": receipt.name,
        }
        write(out / "activation.json", entry)
        os.replace(stage, ACTIVE)
        check(
            sha(ACTIVE) == accepted["database"] and sha(archived) == active["active_sha256"],
            "activation",
        )
    write(AREA / "installed.json", entry)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", type=Path, metavar="INTEGRITY_RUN")
    args = parser.parse_args()
    if args.install:
        install(args.install)
    else:
        audit()
