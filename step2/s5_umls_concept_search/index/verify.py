"""S2 · Slides 16–19 · UMLS index · Independent corpus rejoin, posting checks and exhaustive CPU vector checks, without any questions."""

import collections
import hashlib
import json
import math
import sqlite3

import numpy as np

from step2.s5_umls_concept_search.index.assemble import gpu_files
from step2.s5_umls_concept_search.index.common import (
    CORPUS,
    EDITION,
    FIGURES,
    ROOT,
    SEED,
    A,
    digest,
    encode,
    load,
    require,
    rows,
    save,
    stage,
)
from step2.s5_umls_concept_search.index.linking import connect
from step2.s5_umls_concept_search.index.texts import plain


def numeric(gpu, info):
    """Check all stored vector norms, all returned products, and exhaustive top-32 for fixed technical probes."""
    arrays = {
        name: np.load(gpu / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        for name in ("top_ids", "top_scores", "mentions.f16", "kb.f16")
    }
    matrix = arrays["kb.f16"]
    queries = arrays["mentions.f16"]
    ids = arrays["top_ids"]
    ranks = arrays["top_scores"]
    nq, nk = info["terms"], info["input"]["aliases"]
    require(
        matrix.shape == (nk, 1024) and queries.shape == (nq, 1024) and ids.shape == ranks.shape == (nq, 32),
        "array dimensions",
    )
    require(
        matrix.dtype == queries.dtype == np.float16 and ids.dtype == np.int32 and ranks.dtype == np.float32,
        "vector dtypes",
    )
    require(np.max(np.abs(np.linalg.norm(queries.astype("f4"), axis=1) - 1)) < 0.001, "query unit length")
    require(np.all(ids >= 0) and np.all(ids < nk) and np.isfinite(ranks).all(), "valid neighbors")
    require(
        (np.diff(np.sort(ids, axis=1), axis=1) > 0).all() and (ranks[:, :-1] >= ranks[:, 1:]).all(),
        "candidate uniqueness",
    )
    ii = ids.ravel()
    lookup = np.argsort(ii, kind="stable")
    ordered = ii[lookup]
    terms = {n: i for i, n, _ in rows(gpu / "terms.jsonl")}
    chosen = {
        terms[s]
        for s in (
            "vorhofflimmern",
            "atrial fibrillation",
            "hypertension",
            "hypertonie",
            "aortenstenose",
            "aortic stenosis",
        )
        if s in terms
    }
    chosen.update(map(int, np.random.default_rng(SEED).choice(nq, size=min(nq, 18), replace=False)))
    probes = np.array(sorted(chosen), dtype=np.int32)
    checks = queries[probes].astype("f4").T.copy()
    best = np.empty((0, len(probes)), dtype=np.float32)
    worst = 0.0
    n = 0
    lo = 1.0
    hi = 1.0
    step = 32768
    for start in range(0, nk, step):
        stop = min(start + step, nk)
        data = matrix[start:stop].astype("f4")
        norms = np.linalg.norm(data, axis=1)
        require(np.isfinite(norms).all(), "invalid KB vector")
        lo = min(lo, float(norms.min()))
        hi = max(hi, float(norms.max()))
        p = lookup[n : np.searchsorted(ordered, stop)]
        n += len(p)
        if len(p):
            check = np.einsum(
                "ij,ij->i", data[ii[p] - start], queries[p // 32].astype("f4"), optimize=False
            )
            worst = max(worst, float(np.max(np.abs(check - ranks.ravel()[p]))))
        dots = data @ checks
        best = np.concatenate((best, dots), axis=0)
        best = np.partition(best, -32, axis=0)[-32:].copy()
        if (start // step + 1) % 64 == 0:
            print("Matrix check", stop, n, flush=True)
    deviation = float(np.max(np.abs(ranks[probes] - np.sort(best, axis=0)[::-1].T)))
    require(
        0.999 < lo <= hi < 1.001 and worst < 3e-5 and deviation < 3e-5 and n == ids.size,
        "raw product verification",
    )
    return {
        "vectors": nk,
        "mention_vectors": nq,
        "products_checked": n,
        "norm_range": [lo, hi],
        "max_product_delta": worst,
        "exhaustive_query_rows": probes.tolist(),
        "max_exhaustive_score_delta": deviation,
        "tolerance": 3e-5,
    }


def rejoin(db, root=ROOT):
    """Compare every unit with the raw installed OCR or confirmed crop. Keep crop and text geometry separate."""
    source = root / "build/corpus/corpus.sqlite"
    figfolder = root / "build/figure-ocr-v1/edition"
    require(
        digest(source) == CORPUS and digest(figfolder / "manifest.json") == FIGURES,
        "active edition changed",
    )
    require(
        digest(figfolder / "readings.jsonl")
        == load(figfolder / "manifest.json")["outputs_sha256"]["readings.jsonl"],
        "readings changed",
    )
    data = connect(source)
    crops = {r["crop_sha256"]: r for r in rows(figfolder / "readings.jsonl")}
    seen = set()
    pages = 0
    count = 0
    regions = 0
    checked_mentions = 0
    origins = collections.Counter()
    expected = collections.defaultdict(int)
    caption_sids = set()
    db.row_factory = sqlite3.Row
    sql = """select u.*,f.figure_on_page from unit u left join figure f on u.figure_id=f.figure_id where u.page_id=? order by u.uid"""
    for pid, body, blocks, plots in data.execute(
        "select page_id,content_md,layout_json,figures from page_ocr order by page_id"
    ):
        p = db.execute("select * from page where page_id=?", (pid,)).fetchone()
        require(
            p
            and p["body_sha256"] == hashlib.sha256(body.encode()).hexdigest()
            and p["empty"] == (not body.strip()),
            "page text",
        )
        blocks = json.loads(blocks)
        plots = json.loads(plots)
        pages += 1
        pending = {("block", j) for j, b in enumerate(blocks) if b["text"] and b["type"] != "figure"}
        for n, g in enumerate(plots, 1):
            pending.add(("caption", n))
            pending.update(
                ("lettering", n, r) for r, x in enumerate(crops[g["sha256"]]["regions"]) if not x[-1]
            )
        for u in db.execute(sql, (pid,)):
            uid = u["uid"]
            channel = u["channel"]
            raw = u["raw_text"]
            n = u["figure_on_page"]
            count += 1
            if n is None:
                j = u["block_num"]
                b = blocks[j]
                require(
                    b["text"] == raw and b["id"] == u["block_id"] and b["type"] == u["block_type"],
                    "block",
                )
                require(
                    channel == {"table": "table", "figure_text": "editor"}.get(b["type"], "ocr"),
                    "section",
                )
                require(body[u["page_start"] : u["page_start"] + len(raw)] == raw, "page offsets")
                box = b["box"]
                pending.remove(("block", j))
            else:
                g = plots[n - 1]
                f = db.execute("select * from figure where figure_id=?", (u["figure_id"],)).fetchone()
                require(
                    f["page_id"] == pid
                    and f["crop_sha256"] == g["sha256"]
                    and json.loads(f["crop_box_px_json"]) == g["box"],
                    "figure",
                )
                if channel == "caption":
                    require(
                        g["caption"] == raw
                        and f["caption_origin"] == g["caption_origin"]
                        and f["caption_source_page"] == g["caption_source_page"],
                        "caption",
                    )
                    box = g["box"]
                    pending.remove(("caption", n))
                    origins[g["caption_origin"]] += 1
                    seen.add(g["sha256"])
                else:
                    require(channel == "lettering", "region channel")
                    regions += 1
                    r = u["region_num"]
                    x = crops[g["sha256"]]["regions"][r]
                    require(
                        x[4] == raw and not x[5] and json.loads(u["box_per_mille_json"]) == x[:4],
                        "confirmed labels",
                    )
                    l, t, right, bottom = g["box"]
                    width = right - l
                    height = bottom - t
                    box = [
                        l + math.floor(width * x[0] / 1000),
                        t + math.floor(height * x[1] / 1000),
                        l + math.ceil(width * x[2] / 1000),
                        t + math.ceil(height * x[3] / 1000),
                    ]
                    pending.remove(("lettering", n, r))
            require(json.loads(u["box_px_json"]) == box, "box mismatch")
            text, trace = plain(raw, n is None, True)
            require(text == u["model_text"], "model input")
            for m in db.execute(
                """select m.*,t.surface,t.cui,t.reason from mention m join term t on t.tid=m.tid where m.uid=?""",
                (uid,),
            ):
                checked_mentions += 1
                a, b = m["start"], m["end"]
                require(
                    0 <= a < b <= len(text) and text[a:b].strip().lower() == m["surface"],
                    "mention offsets",
                )
                require(
                    m["raw_start"] == trace[a][0] and m["raw_end"] == trace[b - 1][1], "source interval"
                )
                if m["cui"]:
                    flag = 1 << ["ocr", "table", "editor", "caption", "lettering"].index(channel)
                    if channel == "caption":
                        flag |= 1 << (5 + ["printed", "recovered", "generated"].index(g["caption_origin"]))
                        caption_sids.add(u["figure_id"])
                    flag |= 256 if m["reason"] == "exact" else 512
                    expected[(m["cui"], p["image_sha256"])] |= flag
        require(not pending, "unprocessed source unit")
    data.close()
    require(
        seen == set(crops)
        and pages == EDITION["pages"]
        and count == EDITION["units"]
        and regions == EDITION["confirmed_regions"],
        "corpus coverage",
    )
    postings = 0
    for row in db.execute("select * from posting"):
        bits = sum(int(v) << j for j, v in enumerate(tuple(row)[2:]))
        require(expected.pop((row["cui"], row["image_sha256"])) == bits, "deduplicated source flags")
        postings += 1
    require(
        not expected and checked_mentions == db.execute("select count(*) from mention").fetchone()[0],
        "postings coverage",
    )
    return {
        "pages": pages,
        "units": count,
        "confirmed_regions": regions,
        "caption_origins": dict(origins),
        "crops": len(seen),
        "captions_with_cui": len(caption_sids),
        "mentions": checked_mentions,
        "postings": postings,
    }


def consistency(db):
    db.row_factory = None
    require(db.execute("pragma integrity_check").fetchall() == [("ok",)], "structural integrity")
    require(not db.execute("pragma foreign_key_check").fetchall(), "foreign keys")
    checks = {
        "rejected_with_cui": "select count(*) from term where reason not in ('exact','semantic') and cui is not null",
        "truncated_with_cui": "select count(*) from term where truncated and cui is not null",
        "absent_candidate": """select count(*) from term t where cui is not null and not exists
             (select 1 from candidate c join alias_cui x using(alias_id)
              where c.tid=t.tid and c.alias_id=t.alias_id and x.cui=t.cui and x.active=1 and t.score=c.score)""",
        "ambiguous_link": """select count(*) from term t join alias a on t.alias_id=a.id where t.cui<>a.active or a.truncated""",
        "invalid_semantic": """select count(*) from term where reason='semantic' and (margin<0.03 or score<0.85)""",
        "invalid_exact": """select count(*) from term t join alias a on t.alias_id=a.id
                 where t.reason='exact' and (t.margin<=0.001 or t.score<0.99 or t.surface<>a.name)""",
        "lost_labels": """select count(*) from figure f where confirmed<>(select count(*) from unit u
            where u.figure_id=f.figure_id and u.channel='lettering')""",
        "missing_caption": """select count(*) from figure f where 1<>(select count(*) from unit u
            where u.figure_id=f.figure_id and u.channel='caption')""",
        "table_without_cells": """select count(*) from unit u where channel='table' and
            not exists(select 1 from cell c where c.uid=u.uid)""",
        "multiple_inner_cells": """select count(*) from (select mid from table_mentions group by mid having count(*)>1)""",
        "missing_table_position": """select count(*) from mention m join unit u using(uid) left join table_location l on m.mid=l.mid
            where (u.channel='table')<>(l.mid is not null)""",
        "incorrect_table_position": """select count(*) from table_location l left join table_mentions x on x.mid=l.mid where
           (l.part='cell')<>(x.mid is not null) or l.row_ordinal<>x.row_ordinal or l.cell_ordinal<>x.cell_ordinal""",
        "unsafe_figures": """select count(*) from unit where channel='lettering' and
               (region_num is null or box_per_mille_json='null' or page_start is not null)""",
        "wrong_cardinality": """select count(*) from (select tid from candidate group by tid having count(*)<>32)""",
        "out_of_image": """select count(*) from unit u join page p using(page_id) where
            json_extract(u.box_px_json,'$[0]')<0 or json_extract(u.box_px_json,'$[1]')<0 or
            json_extract(u.box_px_json,'$[2]')>width_px or json_extract(u.box_px_json,'$[3]')>height_px""",
    }
    values = {name: db.execute(sql).fetchone()[0] for name, sql in checks.items()}
    print("Quality checks", values, flush=True)
    require(not any(values.values()), "integrity checks")
    return values


def main():
    gpu = gpu_files()
    raw = load(gpu / "worker.json")
    idx = load(A / "index.json")
    with stage(
        "verify",
        {
            "seed": SEED,
            "products": "all",
            "exhaustive": "random and predefined terms",
            "tolerance": 0.00003,
        },
    ) as m:
        m["inputs"] = {
            "index.sqlite": digest(A / "index.sqlite"),
            "worker.json": digest(gpu / "worker.json"),
            "source-manifest.json": digest(A / "source-manifest.json"),
        }
        require(idx["sha256"] == m["inputs"]["index.sqlite"], "database changed")
        for n, s in raw["outputs"].items():
            m["inputs"][n] = digest(gpu / n)
            require(
                m["inputs"][n] == s["sha256"] and (gpu / n).stat().st_size == s["bytes"], "raw checksum"
            )
        require(
            load(gpu / "pilot.json")["passed"]
            and idx["metadata"]["worker_manifest"] == m["inputs"]["worker.json"],
            "pilot",
        )
        db = connect(A / "index.sqlite")
        links = rejoin(db)
        print("Rejoined", links, flush=True)
        checks = consistency(db)
        db.close()
        vectors = numeric(gpu, raw)
        result = {
            "sha256": idx["sha256"],
            "integrity": checks,
            "sources": links,
            "vector_checks": vectors,
        }
        save(A / "verification.json", result)
        m["outputs"]["verification.json"] = digest(A / "verification.json")
        print("Passed", encode(result), flush=True)


if __name__ == "__main__":
    main()
