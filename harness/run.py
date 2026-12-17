"""Ask one question against an authorized local CardioCite corpus."""
import argparse
from contextlib import closing, redirect_stdout
import json
import os
from pathlib import Path
import re
import sqlite3
import sys


class LocalSearch:
    """One temporary FTS5 index shared by initial retrieval and tool calls."""

    def __init__(self, path):
        # SQLite removes the temporary database when the connection closes.
        self.db = sqlite3.connect("", uri=True, check_same_thread=False)
        try:
            self.db.execute("ATTACH DATABASE ? AS corpus", (path.as_uri() + "?mode=ro",))
            self.db.execute("CREATE VIRTUAL TABLE pages_fts USING fts5(pid UNINDEXED, body)")
            self.db.execute("""
                INSERT INTO pages_fts SELECT p.page_id, o.content_md
                FROM corpus.pages p JOIN corpus.page_ocr o USING(page_id)
                JOIN corpus.documents d USING(doc_id)
                WHERE d.type='guideline' AND trim(o.content_md) <> ''
            """)
            self.db.commit()
            self.db.execute("DETACH DATABASE corpus")
            if not self.db.execute("SELECT 1 FROM pages_fts LIMIT 1").fetchone():
                raise ValueError("No searchable guideline pages")
        except Exception:
            self.close()
            raise

    def search(self, query, k):
        from agent.harness.retrieval import Hit

        terms = list(dict.fromkeys(re.findall(r"\w{3,}", query.lower())))[:64]
        if not terms:
            return []
        rows = self.db.execute("""
            SELECT pid, -rank FROM pages_fts WHERE pages_fts MATCH ?
            ORDER BY rank, pid LIMIT ?
        """, (" OR ".join(f'"{term}"' for term in terms), k))
        return [Hit(pid, score) for pid, score in rows]

    def close(self):
        self.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="read-only corpus SQLite file")
    parser.add_argument("--socket", type=Path, help="Unix search socket instead of local FTS5")
    parser.add_argument("--search-only", action="store_true", help="return ranked IDs without a model call")
    parser.add_argument("question")
    args = parser.parse_args()
    corpus = args.corpus.resolve()
    if not corpus.is_file() or any(c in str(corpus) for c in "?#"):
        parser.error("provide a corpus file with no '?' or '#' in its path")
    if not args.question.strip():
        parser.error("provide a non-empty question")
    if not args.search_only:
        for key in ("CC_ENDPOINT", "CC_MODEL", "CC_API_KEY"):
            if not os.environ.get(key, "").strip():
                parser.error(f"set {key} for answer generation")

    with redirect_stdout(sys.stderr):
        import research
        from agent.harness import config

        # research.answer uses module-level defaults for a single question.
        config.DEFAULT_CORPUS = corpus
        if args.socket:
            research.SOCKET = str(args.socket)
        else:
            research.Channel = lambda: LocalSearch(corpus)
        if args.search_only:
            with closing(research.Channel()) as channel:
                hits = channel.search(args.question, config.load_budget()["search"]["top_k"])
                result = {"results": [vars(hit) for hit in hits]}
        else:
            result = research.answer(args.question, lambda event: None)
    print(json.dumps(result, ensure_ascii=False))
    return int(result.get("status") == "error")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, sqlite3.Error, ValueError) as exc:
        sys.exit(f"CardioCite: {exc}")
