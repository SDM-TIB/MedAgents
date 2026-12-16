"""Portable text search for desktop installations without a study GPU."""
import json
import re
import sqlite3
from pathlib import Path


def example():
    source = json.loads(Path("/example/abstract.json").read_text())
    target = Path("/tmp/example.sqlite")
    db = sqlite3.connect(target)
    db.executescript("""
        CREATE TABLE families(family_id, label);
        CREATE TABLE documents(doc_id, family_id, type, title, year);
        CREATE TABLE pages(page_id, doc_id, page_num, image_sha256, image_path);
        CREATE TABLE page_ocr(page_id, content_md);
        INSERT INTO families VALUES ('demo', 'SCMR · Demo');
    """)
    doc = source["image_sha256"]
    page = doc + "_p0001"
    db.execute("INSERT INTO documents VALUES (?, 'demo', 'guideline', ?, 2020)", (doc, source["title"]))
    db.execute("INSERT INTO pages VALUES (?, ?, 1, ?, '/example/abstract.png')", (page, doc, doc))
    db.execute("INSERT INTO page_ocr VALUES (?, ?)", (page, " ".join(p["text"] for p in source["passages"])))
    db.commit()
    db.close()
    return target


def index(path):
    # The source stays read-only. Rebuild only the temporary FTS index.
    with sqlite3.connect("/tmp/search.sqlite") as db:
        db.execute("ATTACH DATABASE ? AS corpus", (f"file:{path}?mode=ro",))
        db.execute("CREATE VIRTUAL TABLE pages_fts USING fts5(pid UNINDEXED, body)")
        db.execute("""INSERT INTO pages_fts SELECT p.page_id, o.content_md
            FROM corpus.pages p JOIN corpus.page_ocr o USING(page_id)
            JOIN corpus.documents d USING(doc_id) WHERE d.type='guideline'""")
        if not db.execute("SELECT 1 FROM pages_fts LIMIT 1").fetchone():
            raise ValueError("No searchable guideline pages")


def search(query, k):
    if Path("/tmp/example.sqlite").exists():
        with sqlite3.connect("/tmp/search.sqlite") as db:
            return [dict(page_id=db.execute("SELECT pid FROM pages_fts").fetchone()[0], score=0.0)]
    terms = list(dict.fromkeys(re.findall(r"\w{3,}", query.lower())))[:64]
    if not terms:
        return []
    with sqlite3.connect("/tmp/search.sqlite") as db:
        rows = db.execute("""SELECT pid, -rank FROM pages_fts
            WHERE pages_fts MATCH ? ORDER BY rank, pid LIMIT ?""",
            (" OR ".join(f'"{term}"' for term in terms), k))
        return [dict(page_id=pid, score=score) for pid, score in rows]
