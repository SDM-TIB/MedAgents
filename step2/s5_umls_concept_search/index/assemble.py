"""S2 · Slides 16–19 · UMLS index · Rejoin every span to the original page or crop, then construct the local CUI index."""

import os
import shutil
import sqlite3
import time
from collections import Counter

import numpy as np

from step2.s5_umls_concept_search.index.common import (
    BASE,
    CORPUS,
    EDITION,
    FIGURES,
    TMP,
    WORK,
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
from step2.s5_umls_concept_search.index.linking import Vocabulary, decide
from step2.s5_umls_concept_search.index.recognize import FIELDS
from step2.s5_umls_concept_search.index.texts import plain


def gpu_files():
    marker = load(WORK / "gpu.json")
    gpu = WORK / marker["lease"] / "result"  # "lease" names the folder of the GPU stage run
    require(digest(gpu / "worker.json") == marker["manifest"], "GPU result")
    return gpu


def fill_sources(db):
    pages = {p["page_id"]: p for p in rows(A / "pages.jsonl")}
    figures = {p["id"]: p for p in rows(A / "figures.jsonl")}
    db.executemany(
        "insert into page values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            (
                p["page_id"],
                p["doc_id"],
                p["family_id"],
                p["lang"],
                p["page_num"],
                p["printed_page"],
                p["source_sha256"],
                p["source_page_num"],
                p["source_page_id"],
                p["image_sha256"],
                p["image_relpath"],
                p["width_px"],
                p["height_px"],
                p["body_sha256"],
                p["empty"],
                encode(p["section_path"]),
            )
            for p in pages.values()
        ),
    )
    db.executemany(
        "insert into figure values(?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            (
                g["id"],
                g["page_id"],
                g["figure_on_page"],
                g["crop_sha256"],
                encode(g["box_px"]),
                g["crop_status"],
                g["kind"],
                g["caption_origin"],
                g["caption_source_page"],
                g["caption_model"],
                g["reading_status"],
                g["confirmed"],
            )
            for g in figures.values()
        ),
    )
    db.commit()


def concepts(db, files):
    vocab = Vocabulary(A / "aliases.sqlite", I / "bioelx/tokenizer.json")
    ids = np.load(files / "top_ids.npy", allow_pickle=False)
    scores = np.load(files / "top_scores.npy", allow_pickle=False)
    terms = list(rows(files / "terms.jsonl"))
    require(
        ids.shape == scores.shape == (len(terms), 32)
        and ids.dtype == np.int32
        and scores.dtype == np.float32,
        "ids",
    )
    require(
        np.isfinite(scores).all()
        and (scores[:, :-1] >= scores[:, 1:]).all()
        and abs(scores).max() <= 1.002,
        "scores",
    )
    require((ids >= 0).all() and (ids < load(A / "aliases.json")["rows"]).all(), "name ids")
    require((np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), "duplicate candidates")
    required = np.unique(ids)
    print("Preparing", len(required), "candidate names for", len(terms), "forms", flush=True)
    byid = {}
    for s in range(0, len(required), 8192):
        vs = [vocab.alias(int(i)) for i in required[s : s + 8192]]
        byid.update((v.id, v) for v in vs)
        lengths = [len(x.ids) > 25 for x in vocab.t.encode_batch_fast([v.name for v in vs])]
        db.executemany(
            "insert into alias values(?,?,?,?,?)",
            (
                (v.id, v.name, ",".join(v.cuis), ",".join(v.active), trunc)
                for v, trunc in zip(vs, lengths, strict=True)
            ),
        )
        db.executemany(
            "insert into alias_cui values(?,?,?)",
            ((v.id, cui, cui in v.active) for v in vs for cui in v.cuis),
        )
    db.commit()
    decision = Counter()
    lookup = {}
    for tid, (i, name, truncated) in enumerate(terms):
        require(tid == i and name not in lookup and name == name.strip().lower() and name, "term")
        require(vocab.truncated(name) == truncated, "mention token count")
        lookup[name] = tid
        candidates = [(byid[int(j)], float(score)) for j, score in zip(ids[tid], scores[tid], strict=True)]
        d = decide(name, truncated, candidates, vocab.exact(name), vocab.truncated)
        decision[d.reason] += 1
        db.execute(
            """insert into term values(?,?,?,?,?,?,?,?) on conflict(tid) do update set
               reason=excluded.reason, cui=excluded.cui, alias_id=excluded.alias_id,
               score=excluded.score, margin=excluded.margin
               where term.reason='pending' and term.surface=excluded.surface and term.truncated=excluded.truncated""",
            (tid, name, truncated, d.reason, d.cui, d.alias_id, d.score, d.margin),
        )
        db.executemany(
            "insert into candidate values(?,?,?,?)",
            ((tid, j, a.id, s) for j, (a, s) in enumerate(candidates, 1)),
        )
    db.commit()
    vocab.close()
    print("Terms", dict(decision), flush=True)
    return lookup


def window_tags(files, lookup):
    tags = []
    inputs = list(rows(TMP / "windows.jsonl"))
    labels = {name for name, _, _ in FIELDS}
    seen = set()
    count = 0
    for i, (ident, detected) in enumerate(rows(files / "ner.jsonl")):
        require(ident == i and i < len(inputs), "window id")
        s = inputs[i]
        window = []
        for a, b, label, score in detected:
            require(0 <= a < b <= len(s) and label in labels and 0 <= score <= 1, "raw span")
            name = s[a:b].strip().lower()
            tid = lookup[name]
            seen.add(tid)
            window.append((a, b, label, score, tid))
            count += 1
        tags.append(window)
    require(
        count == load(files / "worker.json")["spans"]
        and len(tags) == len(inputs)
        and len(seen) == len(lookup),
        "NER coverage",
    )
    return inputs, tags


def cell_spans(uid, raw):
    """Match literal HTML cells. Ordinals in source order, no implied column geometry for merged cells."""
    import re

    stack = []
    counts = Counter()
    for token in re.finditer(r"<(/?)(table|tr|th|td)\b[^<>]*>", raw, re.IGNORECASE):
        tag = token[2].lower()
        if token[1]:
            require(stack and stack[-1]["tag"] == tag, "HTML structure")
            frame = stack.pop()
            if tag in ("td", "th"):
                yield (
                    uid,
                    frame["row"],
                    frame["col"],
                    tag,
                    frame["start"],
                    token.start(),
                    frame["table"],
                    frame["depth"],
                )
                counts["closed"] += 1
        elif tag == "table":
            counts["tables"] += 1
            stack.append(
                {"tag": tag, "table": counts["tables"], "depth": sum(x["tag"] == "table" for x in stack)}
            )
        elif tag == "tr":
            require(stack and stack[-1]["tag"] == "table", "table structure")
            counts["row"] += 1
            stack.append({"tag": tag, "row": counts["row"], "col": 0})
        else:
            require(stack and stack[-1]["tag"] == "tr", "row structure")
            row = stack[-1]
            table = stack[-2]
            row["col"] += 1
            stack.append(
                {
                    "tag": tag,
                    "row": row["row"],
                    "col": row["col"],
                    "start": token.end(),
                    "table": table["table"],
                    "depth": table["depth"],
                }
            )
    require(
        not stack and counts["closed"] == len(re.findall(r"<t[dh]\b", raw, re.IGNORECASE)), "cell match"
    )


def table_locations(raw, cells, mentions):
    import re

    captions = [
        m.span(1)
        for m in re.finditer(r"<caption\b[^>]*>(.*?)</caption\s*>", raw, re.IGNORECASE | re.DOTALL)
    ]
    first = re.search(r"<table\b", raw, re.IGNORECASE).start()
    last = max(m.end() for m in re.finditer(r"</table\s*>", raw, re.IGNORECASE))
    for mid, _, _, _, _, a, b, *_ in mentions:
        inside = [cell for cell in cells if cell[4] <= a < b <= cell[5]]
        if inside:
            _, row, col, tag, _, _, tab, depth = max(inside, key=lambda x: x[7])
            yield mid, "cell", tab, depth, row, col, tag
        else:
            if any(left <= a < b <= right for left, right in captions):
                part = "caption"
            elif b <= first:
                part = "before"
            elif a >= last:
                part = "after"
            elif any(x[4] < b and a < x[5] for x in cells):
                part = "boundary"
            else:
                part = "other"
            yield mid, part, None, None, None, None, None


def mentions(db, files, lookup):
    inputs, tags = window_tags(files, lookup)
    used = set()
    n = 0
    for i, u in enumerate(rows(A / "units.jsonl")):
        require(u["uid"] == i, "unstable unit")
        db.execute(
            "insert into unit values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                i,
                u["page_id"],
                u["channel"],
                u.get("block_id"),
                u.get("block_num"),
                u.get("block_type"),
                u.get("page_start"),
                u.get("figure_id"),
                u.get("region_num"),
                encode(u["box_px"]),
                encode(u.get("box_per_mille")),
                encode(u.get("figure_refs", [])),
                u["raw"],
                u["text"],
                encode(u["windows"]),
            ),
        )
        if u["channel"] == "table":
            cells = list(cell_spans(i, u["raw"]))
            db.executemany("insert into cell values(?,?,?,?,?,?,?,?)", cells)
        text, trace = plain(u["raw"], u["channel"] not in ("caption", "lettering"), True)
        require(text == u["text"], "reversible model rendering")
        merged = {}
        prev = 0
        for wid, start, stop in u["windows"]:
            require(
                0 <= start <= prev < stop <= len(text) and text[start:stop] == inputs[wid], "model window"
            )
            prev = stop
            used.add(wid)
            for x, y, label, score, tid in tags[wid]:
                a, b = x + start, y + start
                require(lookup[text[a:b].strip().lower()] == tid, "surface mismatch")
                labs, wids = merged.setdefault((a, b, tid), ({}, set()))
                labs[label] = max(labs.get(label, 0), score)
                wids.add(wid)
        require(prev == len(text) or not text.strip(), "unit suffix")
        data = []
        for (a, b, tid), (labs, wids) in sorted(merged.items()):
            left = trace[a][0]
            right = trace[b - 1][1]
            require(0 <= left < right <= len(u["raw"]), "raw alignment")
            data.append((n, i, tid, a, b, left, right, encode(labs), encode(sorted(wids))))
            n += 1
        db.executemany("insert into mention values(?,?,?,?,?,?,?,?,?)", data)
        if u["channel"] == "table":
            db.executemany(
                "insert into table_location values(?,?,?,?,?,?,?)", table_locations(u["raw"], cells, data)
            )
        if i % 10000 == 0:
            print("Units", i, "mentions", n, flush=True)
    require(used == set(range(len(inputs))), "unused windows")
    db.commit()


def postings(db):
    db.execute("""insert into posting
      select t.cui,p.image_sha256,max(u.channel='ocr'),max(u.channel='table'),max(u.channel='editor'),
        max(u.channel='caption'),max(u.channel='lettering'),max(coalesce(f.caption_origin='printed' and u.channel='caption',0)),
        max(coalesce(f.caption_origin='recovered' and u.channel='caption',0)),max(coalesce(f.caption_origin='generated' and u.channel='caption',0)),
        max(t.reason='exact'),max(t.reason='semantic')
      from mention m join term t on t.tid=m.tid join unit u on u.uid=m.uid join page p on p.page_id=u.page_id
        left join figure f on f.figure_id=u.figure_id where t.cui is not null group by t.cui,p.image_sha256""")
    db.commit()
    db.execute("analyze")
    db.commit()


def summary(db):
    def group(sql):
        c = db.execute(sql)
        return [dict(zip([x[0] for x in c.description], r, strict=True)) for r in c]

    result = {
        name: db.execute(f"select count(*) from {name}").fetchone()[0]
        for name in [
            "page",
            "unit",
            "figure",
            "alias",
            "term",
            "mention",
            "candidate",
            "posting",
            "cell",
            "table_mentions",
        ]
    }
    for key, query in {
        "linked_mentions": "select count(*) from mention join term using(tid) where cui is not null",
        "cuis": "select count(distinct cui) from posting",
        "linked_images": "select count(distinct image_sha256) from posting",
        "linked_pages": "select count(distinct page_id) from page_concepts",
        "linked_figures": "select count(distinct figure_id) from links where cui is not null",
        "distinct_images": "select count(distinct image_sha256) from page",
        "documents": "select count(distinct doc_id) from page",
        "blank_pages": "select count(*) from page where empty",
        "linked_terms": "select count(*) from term where cui is not null",
        "active_alias_pairs": "select count(*) from alias_cui where active",
    }.items():
        result[key] = db.execute(query).fetchone()[0]
    result["by_table_position"] = group(
        "select part,count(*) as mentions,count(cui) as linked from table_location join mention using(mid) join term using(tid) group by part order by part"
    )
    result["by_reason"] = group("""select reason,count(distinct tid) as terms,count(*) as mentions
        from term join mention using(tid) group by reason order by reason""")
    result["by_channel"] = (
        group("""select channel,count(distinct uid) as units,count(distinct case when tid is not null then uid end) as units_with_mentions,
        count(distinct case when cui is not null then uid end) as units_with_cui,
        count(mid) as mentions,count(cui) as linked,count(distinct cui) as cuis,count(distinct case when cui is not null then page_id end) as pages
        from unit left join mention using(uid) left join term using(tid) group by channel order by channel""")
    )
    result["by_doc_language"] = group("""select lang,count(distinct p.page_id) as pages,
        count(distinct case when t.cui is not null then p.page_id end) as linked_pages,count(m.mid) as mentions,count(t.cui) as linked,
        count(distinct t.cui) as cuis from page p left join unit u using(page_id) left join mention m using(uid) left join term t using(tid)
        group by lang order by lang""")
    return result


def assemble(path, log, files):
    src = load(A / "source-manifest.json")
    meta = load(files / "worker.json")
    input_files = {
        **{
            name: A / name
            for name in (
                "aliases.sqlite",
                "aliases.json",
                "source-manifest.json",
                "figures.jsonl",
                "units.jsonl",
                "pages.jsonl",
            )
        },
        "windows.jsonl": TMP / "windows.jsonl",
        "schema.sql": BASE / "schema.sql",
        "worker.json": files / "worker.json",
        **{name: files / name for name in meta["outputs"] if name != "kb.f16.npy"},
    }
    log["inputs"].update({name: digest(p) for name, p in input_files.items()})
    for name, h in src["hashes"].items():
        require(log["inputs"][name] == h, "local " + name)
    require(log["inputs"]["aliases.sqlite"] == load(A / "aliases.json")["sha256"], "vocabulary")
    require(log["inputs"]["windows.jsonl"] == meta["input"]["hashes"]["windows.jsonl"], "NER edition")
    for name, decl in meta["outputs"].items():
        if name != "kb.f16.npy":
            require(log["inputs"][name] == decl["sha256"], "raw " + name)
    require(not path.exists(), "output exists")
    ready = False
    if (TMP / "positions.json").exists():
        positions = load(TMP / "positions.json")
        current = {
            **log["inputs"],
            "texts.py": digest(BASE / "texts.py"),
            "assemble.py": digest(BASE / "assemble.py"),
        }
        ready = all(current.get(k) == v for k, v in positions["inputs"].items())
        if ready:
            require(digest(TMP / "positions.sqlite") == positions["sha256"], "positions checksum")
            shutil.copyfile(TMP / "positions.sqlite", path)
            log["inputs"]["positions.sqlite"] = positions["sha256"]
    db = sqlite3.connect(path)
    try:
        if not ready:
            db.executescript((BASE / "schema.sql").read_text())
        else:
            db.executescript(
                "pragma foreign_keys=on; pragma journal_mode=off; pragma synchronous=off; pragma temp_store=file; pragma cache_size=-150000;"
            )
            print("Verified and reused all source offsets", flush=True)
        context = {
            "schema": "UMLS-private-1",
            "run": WORK.name,
            "corpus_sha256": CORPUS,
            "figures_sha256": FIGURES,
            "umls": "2026AA",
            "source_manifest": log["inputs"]["source-manifest.json"],
            "aliases": load(A / "aliases.json"),
            "worker_manifest": log["inputs"]["worker.json"],
            "kb_fp16": meta["outputs"]["kb.f16.npy"],
            "protocol": meta["input"]["protocol"],
            "model_revisions": meta["input"]["revisions"],
            "role": "search_only",
            "labels_used": False,
            "fields": meta["fields"],
            "candidate_count": 32,
            "offsets": "unicode code points [start,end)",
        }
        db.executemany("insert into metadata values(?,?)", ((k, encode(v)) for k, v in context.items()))
        if not ready:
            fill_sources(db)
        lookup = concepts(db, files)
        require(
            not db.execute("select 1 from term where reason='pending' limit 1").fetchone(),
            "unlinked provisional term",
        )
        if not ready:
            mentions(db, files, lookup)
        postings(db)
        require(
            db.execute("pragma integrity_check").fetchall() == [("ok",)]
            and not db.execute("pragma foreign_key_check").fetchall(),
            "sqlite consistency",
        )
        stats = summary(db)
        require(
            stats["page"] == src["counts"]["pages"]
            and stats["unit"] == src["counts"]["units"]
            and stats["candidate"] == stats["term"] * 32
            and stats["cuis"] > 0,
            "counts",
        )
        require(
            stats["cell"] == EDITION["cells"] and stats["figure"] == EDITION["figures"], "visual coverage"
        )
        print(encode(stats), flush=True)
    finally:
        db.close()
    dest = A / "index.sqlite"
    require(not dest.exists() and not (A / "index.json").exists(), "sealed index")
    path.chmod(0o400)
    os.link(path, dest)
    path.unlink()
    log["outputs"][dest.name] = digest(dest)
    save(A / "index.json", {"stats": stats, "metadata": context, "sha256": log["outputs"][dest.name]})


if __name__ == "__main__":
    with stage(
        "assemble",
        {"aliases": 32, "vote": "binary by image and concept", "candidate_scope": "raw+conservative"},
    ) as log:
        assemble(TMP / time.strftime("assembly-%Y%m%dT%H%M%SZ.sqlite", time.gmtime()), log, gpu_files())
