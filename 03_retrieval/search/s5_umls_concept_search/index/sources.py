"""S2 · Slides 16–19 · UMLS index · Freeze final OCR blocks, final captions, and confirmed lettering from the installed edition."""

import csv
import hashlib
from collections import Counter
from contextlib import ExitStack

from step1.s5_corpus_structure.transcribe_figures import page_box, validate
from step2.s3_figure_search.figure_text_search import search_string
from step2.s5_umls_concept_search.index.common import (
    CORPUS,
    EDITION,
    FIGURES,
    ROOT,
    TMP,
    A,
    I,
    digest,
    encode,
    load,
    require,
    rows,
    save,
    stage,
)
from step2.s5_umls_concept_search.index.texts import LIMIT, OVERLAP, plain, splitter, windows
from step2.shared.corpus import _coverage, pages_from_db


def unique(path, key):
    result = {}
    for x in rows(path):
        require(x[key] not in result, "duplicate record")
        result[x[key]] = x
    return result


def read_edition(log):
    """Read the installed OCR edition and its confirmed figure readings. Refuse any other state."""
    installed = ROOT / "build/caption-edition/installed.json"
    edition = ROOT / "build/figure-ocr-v1/edition"
    meta = load(installed)
    cat = ROOT / "step1/s1_split_dedup/pages.tsv"
    src = ROOT / meta["active"]
    tokens = I / "liquid/tokenizer.json"
    files = [
        installed,
        src,
        cat,
        edition / "manifest.json",
        edition / "placements.jsonl",
        edition / "readings.jsonl",
        edition / "search.jsonl",
        ROOT / "step1/s1_split_dedup/documents.tsv",
        ROOT / "step2/shared/corpus.py",
        ROOT / "step1/s5_corpus_structure/transcribe_figures.py",
        ROOT / "step2/s3_figure_search/figure_text_search.py",
    ]
    log["inputs"].update({str(p.relative_to(ROOT)): digest(p) for p in files})
    log["inputs"]["liquid/tokenizer.json"] = digest(tokens)
    require(
        digest(src) == meta["active_sha256"] == CORPUS and digest(edition / "manifest.json") == FIGURES,
        "Inactive OCR edition",
    )
    e = load(edition / "manifest.json")
    require(e["abort"] is None and CORPUS in e["inputs_sha256"].values(), "unmatched reading edition")
    for f in ("placements.jsonl", "readings.jsonl", "search.jsonl"):
        require(digest(edition / f) == e["outputs_sha256"][f], f)
    placements = unique(edition / "placements.jsonl", "id")
    readings = unique(edition / "readings.jsonl", "crop_sha256")
    exported = unique(edition / "search.jsonl", "id")
    with cat.open() as f:
        extra = {x["page_id"]: x for x in csv.DictReader(f, delimiter="\t")}
    pages = pages_from_db(ROOT)
    require(set(pages) == set(extra) and len(pages) == EDITION["pages"], "catalog")
    print("Page images and corpus verified", len(pages), flush=True)
    return pages, extra, placements, readings, exported, tokens


def units(pages, extra, placements, readings, exported, tokens, out):
    """Write pages, figures, units and unique model windows. Each unit keeps its own source position."""
    placements = dict(placements)
    seen = set()
    stats = Counter(
        pages=len(pages),
        unique_images=len({p["image_sha256"] for p in pages.values()}),
        docs=len({p["doc_id"] for p in pages.values()}),
        crops=len(readings),
        crops_with_labels=len(exported),
        crop_regions=sum(len(r["regions"]) for r in readings.values()),
        excluded_crop_regions=sum(t[-1] for r in readings.values() for t in r["regions"]),
    )
    fields = Counter()
    origins = Counter()
    langs = Counter()
    cache = {}
    tok = splitter(tokens)
    with ExitStack() as stack:
        p_out, f_out, u_out, w_out = [stack.enter_context(x.open("x")) for x in out]

        def add(channel, raw, box, **details):
            is_md = channel not in ("caption", "lettering")
            text = plain(raw, is_md)
            spans = []
            last = 0
            if text.strip():
                for a, b, n in windows(tok, text):
                    require(0 <= a <= last < b <= len(text) and 0 < n <= LIMIT, "window")
                    last = b
                    part = text[a:b]
                    if part not in cache:
                        cache[part] = len(cache)
                        print(encode(part), file=w_out)
                        stats["unique_input_tokens"] += n
                        stats["max_tokens"] = max(n, stats["max_tokens"])
                    spans.append((cache[part], a, b))
                require(last == len(text), "lost suffix")
            else:
                stats["empty_units"] += 1
            if len(spans) > 1:
                stats["long_units"] += 1
            stats["windows"] += len(spans)
            x = dict(
                uid=stats["units"],
                page_id=pid,
                channel=channel,
                box_px=box,
                raw=raw,
                text=text,
                windows=spans,
                **details,
            )
            print(encode(x), file=u_out)
            stats["units"] += 1
            fields[channel] += 1

        for pid, p in pages.items():
            body = p["content_md"]
            blocks = p["layout_json"]
            figs = p["figures"]
            require(
                body == "\n\n".join(b["text"] for b in blocks if b["text"]).strip(),
                "page not reproducible",
            )
            pg = {k: v for k, v in p.items() if k not in ("layout_json", "figures", "content_md")}
            pg.update(
                {
                    k: extra[pid][k]
                    for k in ("printed_page", "source_sha256", "source_page_num", "source_page_id")
                }
            )
            pg.update(body_sha256=hashlib.sha256(body.encode()).hexdigest(), empty=not body.strip())
            print(encode(pg), file=p_out)
            stats["blank_pages"] += int(pg["empty"])
            langs[p["lang"]] += 1
            cursor = 0
            for j, b in enumerate(blocks):
                stats["blocks"] += 1
                raw = b["text"]
                typ = b["type"]
                if not raw:
                    stats["empty_blocks"] += 1
                    continue
                pos = body.find(raw, cursor)
                require(pos >= 0 and not body[cursor:pos].strip(), "OCR order/offset mismatch")
                cursor = pos + len(raw)
                if typ == "figure":
                    require(figs[b["figure_index"]]["file"] == b["file"], "crop reference")
                    stats["image_placeholders"] += 1
                    continue
                channel = {"figure_text": "editor", "table": "table"}.get(typ, "ocr")
                refs = [
                    f"{pid}_f{i:03d}"
                    for i, g in enumerate(figs, 1)
                    if typ == "figure_text" and _coverage(b["box"], g["box"]) >= 0.8
                ]
                add(
                    channel,
                    raw,
                    b["box"],
                    block_type=typ,
                    block_id=b["id"],
                    block_num=j,
                    page_start=pos,
                    figure_refs=refs,
                )
            require(not body[cursor:].strip(), "missing last block")
            for n, g in enumerate(figs, 1):
                key = f"{pid}_f{n:03d}"
                crop = g["sha256"]
                box = g["box"]
                position = {
                    "id": key,
                    "page_id": pid,
                    "image_sha256": p["image_sha256"],
                    "figure_on_page": n,
                    "box_px": box,
                    "crop_sha256": crop,
                }
                require(placements.pop(key) == position, "figure placement")
                record = readings[crop]
                require(
                    record["retrieval_only"] is True
                    and record["box_px"] == box
                    and record["image_sha256"] == p["image_sha256"],
                    "crop reading mismatch",
                )
                seen.add(crop)
                value = validate({k: record[k] for k in ("regions", "status")})
                text = search_string(value)
                require(
                    exported.get(crop) == ({"id": crop, "text": text} if text else None),
                    "confirmed regions",
                )
                ok = sum(not r[-1] for r in record["regions"])
                stats["placements_with_labels"] += int(bool(text))
                stats["excluded_placements_regions"] += len(record["regions"]) - ok
                require(
                    g["caption"].strip() and g["caption_origin"] in ("printed", "generated", "recovered"),
                    "caption",
                )
                origins[g["caption_origin"]] += 1
                stats["cross_page_captions"] += int(g["caption_source_page"] != p["page_num"])
                props = {
                    k: g[k]
                    for k in (
                        "kind",
                        "crop_status",
                        "caption_origin",
                        "caption_source_page",
                        "caption_model",
                    )
                }
                print(
                    encode(dict(**position, **props, confirmed=ok, reading_status=record["status"])),
                    file=f_out,
                )
                add("caption", g["caption"], box, figure_id=key, **props)
                for r, region in enumerate(record["regions"]):
                    if region[5]:
                        continue
                    add(
                        "lettering",
                        region[4],
                        page_box(region[:4], box),
                        figure_id=key,
                        region_num=r,
                        box_per_mille=region[:4],
                        retrieval_only=True,
                    )
    require(not placements and seen == set(readings) and set(exported) <= seen, "leftover records")
    stats["unique_windows"] = len(cache)
    result = {
        "counts": dict(stats),
        "channels": dict(fields),
        "caption_origins": dict(origins),
        "pages_by_doc_lang": dict(langs),
    }
    return result


def freeze(log):
    out = [A / "pages.jsonl", A / "figures.jsonl", A / "units.jsonl", TMP / "windows.jsonl"]
    result = units(*read_edition(log), out)
    stats, fields = Counter(result["counts"]), Counter(result["channels"])
    print(result, flush=True)
    require(
        (
            fields["caption"],
            fields["table"],
            fields["editor"],
            stats["blank_pages"],
            stats["placements_with_labels"],
            stats["excluded_crop_regions"],
        )
        == EDITION["coverage"],
        "edition coverage",
    )
    log["outputs"].update({f.name: digest(f) for f in out})
    save(A / "source-manifest.json", dict(**result, hashes=log["outputs"], inputs=log["inputs"]))


if __name__ == "__main__":
    with stage(
        "sources",
        {
            "token_limit": LIMIT,
            "overlap": OVERLAP,
            "ocr": "final-only",
            "uncertain": False,
            "split_access": False,
        },
    ) as m:
        freeze(m)
