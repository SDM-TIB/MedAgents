"""S2 · Slides 16–19 · UMLS index · Reconstruct positions concurrently with the independent UMLS vocabulary embedding."""

import sqlite3
import sys
from pathlib import Path

from step2.s5_umls_concept_search.index.assemble import fill_sources, mentions
from step2.s5_umls_concept_search.index.common import BASE, TMP, A, digest, require, rows, save, stage
from step2.s5_umls_concept_search.index.verify import rejoin


def prepare(files):
    dbpath = TMP / "positions.sqlite"
    require(not dbpath.exists(), "sealed")
    with stage("positions", {"scope": "positions only, no candidates or assertions of identity"}) as log:
        log["inputs"] = {
            p.name: digest(p)
            for p in (
                files / "terms.jsonl",
                files / "ner.jsonl",
                BASE / "schema.sql",
                A / "pages.jsonl",
                A / "figures.jsonl",
                A / "units.jsonl",
                TMP / "windows.jsonl",
                BASE / "texts.py",
                BASE / "assemble.py",
            )
        }
        db = sqlite3.connect(dbpath)
        try:
            db.executescript((BASE / "schema.sql").read_text())
            fill_sources(db)
            terms = list(rows(files / "terms.jsonl"))
            db.executemany("insert into term(tid,surface,truncated,reason) values(?,?,?,'pending')", terms)
            lookup = {name: i for i, name, flag in terms}
            db.commit()
            mentions(db, files, lookup)
            require(not db.execute("pragma foreign_key_check").fetchall(), "provisional references")
            rejoined = rejoin(db)
            print("Source positions", rejoined, flush=True)
        finally:
            db.close()
        dbpath.chmod(0o400)
        log["outputs"]["positions.sqlite"] = digest(dbpath)
        save(
            TMP / "positions.json",
            {"inputs": log["inputs"], "sha256": log["outputs"]["positions.sqlite"], "checked": rejoined},
        )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(strict=True))
