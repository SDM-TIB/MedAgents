"""S2 · Slides 16–19 · UMLS index · Model-specific packed strings, no documents, labels, or term identifiers."""

import sqlite3

import numpy as np
from tokenizers import Tokenizer

from step2.s5_umls_concept_search.index.common import TMP, A, I, digest, load, require, save, stage

TOKENIZER = "19425429850acef2764884a635271f2b46a055be54dd7a60eef02dd6b86414ac"


def tokenize(aliases, tokenizer, dest, size):
    """Pack every name in id order. Returns the row count and the number of names cut at 25 tokens."""
    tok = Tokenizer.from_file(str(tokenizer))
    tok.enable_truncation(25)
    tok.enable_padding(pad_id=1, pad_token="<pad>", length=25)
    db = sqlite3.connect(aliases.as_uri() + "?mode=ro&immutable=1", uri=True)
    queries = db.execute("select id, name from alias order by id")
    require(not dest.exists(), "Refuse to replace packed tokens")
    arr = np.lib.format.open_memmap(dest, mode="w+", dtype="<i4", shape=(size, 25))
    n = trunc = 0
    while batch := queries.fetchmany(8192):
        require(batch[0][0] == n and batch[-1][0] == n + len(batch) - 1, "unstable ids")
        enc = tok.encode_batch_fast([x[1] for x in batch])
        vals = np.array([v.ids for v in enc], dtype=np.int32)
        require(
            vals.shape == (len(batch), 25) and (vals[:, 0] == 0).all() and (vals == 2).any(1).all(),
            "input tokens",
        )
        trunc += sum(bool(v.overflowing) for v in enc)
        arr[n : n + len(batch)] = vals
        n += len(batch)
        if (n % 524288) == 0:
            print(n, flush=True)
    arr.flush()
    db.close()
    require(n == size, "packing mismatch")
    return n, trunc


def main():
    cfg = load(A / "aliases.json")
    with stage(
        "tokenize", {"max_length": 25, "pad": 1, "truncate": "right", "size": cfg["rows"], "threads": 4}
    ) as log:
        f = I / "bioelx" / "tokenizer.json"
        log["inputs"].update(tokenizer=digest(f), aliases=digest(A / "aliases.sqlite"))
        require(log["inputs"]["aliases"] == cfg["sha256"], "invalid term database")
        require(log["inputs"]["tokenizer"] == TOKENIZER, "tokenizer")
        dest = TMP / "kb.npy"
        n, trunc = tokenize(A / "aliases.sqlite", f, dest, cfg["rows"])
        log["outputs"]["kb.npy"] = digest(dest)
        save(TMP / "kb.json", {"sha256": log["outputs"]["kb.npy"], "rows": n, "truncated": trunc})
        print("Done", n, trunc)


if __name__ == "__main__":
    main()
