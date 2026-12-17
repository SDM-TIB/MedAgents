"""Stand-in for the external retrieval program, for tests with the synthetic corpus only.

Same command line and output as the real interface:

    python fake_retrieval.py search --query TEXT --k K --db corpus.sqlite
    -> JSON list of {"page_id", "image_sha256", "score", "rank"} on standard output

Ranking is plain token overlap; it says nothing about the real search.
"""
import argparse
import json
import re
import sqlite3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["search"])
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--db", required=True)
    args = parser.parse_args()
    tokens = set(re.findall(r"\w+", args.query.lower()))
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    rows = conn.execute("SELECT p.page_id, p.image_sha256, o.content_md FROM pages p "
                        "JOIN page_ocr o ON o.page_id = p.page_id ORDER BY p.page_id").fetchall()
    scored = []
    for page_id, image_sha256, text in rows:
        words = re.findall(r"\w+", text.lower())
        score = sum(1 for w in words if w in tokens) / (len(words) + 20)
        scored.append((score, page_id, image_sha256))
    scored.sort(key=lambda item: (-item[0], item[1]))
    print(json.dumps([{"page_id": pid, "image_sha256": sha, "score": round(score, 6), "rank": rank}
                      for rank, (score, pid, sha) in enumerate(scored[: args.k], 1)]))


if __name__ == "__main__":
    main()
