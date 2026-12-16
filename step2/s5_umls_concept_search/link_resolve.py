"""S2 · Slides 16–19 · Resolve known and new forms to CUIs with the v1 decisions, without inference."""

import argparse
import json
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path


def neighbors(row, size):
    ids, scores = row["ids"], row["scores"]
    if (
        type(row["truncated"]) is not bool
        or len(ids) != 32
        or len(set(ids)) != 32
        or not all(type(i) is int and 0 <= i < size for i in ids)
        or not all(type(s) is float and -1.002 <= s <= 1.002 for s in scores)
    ):
        raise ValueError("Invalid candidate set")
    pairs = list(zip(ids, scores, strict=True))
    if pairs != sorted(pairs, key=lambda p: (-p[1], p[0])):
        raise ValueError("Invalid candidate order")
    return pairs


def resolve(query, edition, names, unknown, candidates):
    root, a, gpu, worker, idx = query.locate(edition)
    # Check membership again before calling lookup. Passing an unknown term to
    # the packaged lookup would ask the host to load the neural models.
    with closing(query.connect(a / "index.sqlite")) as db:
        known = {n for n in names if db.execute("select 1 from term where surface=?", (n,)).fetchone()}
    if sorted(names - known) != unknown:
        raise ValueError("Cache partition changed")
    result = query.lookup(root, a, gpu, worker, idx, known, "cuda", True)
    if unknown:
        aliases = query.checked(gpu / "aliases.sqlite", idx["metadata"]["aliases"]["sha256"])
        with closing(query.Vocabulary(aliases, root / "inputs/bioelx/tokenizer.json")) as vocabulary:
            for name, row in zip(unknown, candidates, strict=True):
                pairs = neighbors(row, worker["input"]["aliases"])
                hits = [(vocabulary.alias(i), s) for i, s in pairs]
                decision = query.decide(
                    name, row["truncated"], hits, vocabulary.exact(name), vocabulary.truncated
                )
                result[name] = {
                    **asdict(decision),
                    "source": "computed",
                    "candidates": [
                        {"alias_id": alias.id, "score": s, "active": list(alias.active)}
                        for alias, s in hits
                    ],
                }
    elif candidates:
        raise ValueError("Unexpected candidates")
    return result, idx["sha256"]


def assemble(items, spans, decisions, sha):
    for item, regions in zip(items, spans, strict=True):
        mentions = []
        for start, end, labels in regions:
            text = item["text"][start:end]
            mentions.append(
                dict(start=start, end=end, text=text, labels=labels, **decisions[text.strip().lower()])
            )
        yield {
            "id": item["id"],
            "cuis": sorted({m["cui"] for m in mentions if m["cui"]}),
            "mentions": mentions,
            "index_sha256": sha,
            "device": "cuda",
            "precision": "bf16",
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("edition", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("root", type=Path, help="Repository root (the caller runs this file isolated)")
    args = cli.parse_args()
    sys.path.insert(0, str(args.root))
    from step2.s5_umls_concept_search.index import query

    items = query.read(args.run / "requests.json")
    query.validate_requests(items)
    spans = query.read(args.run / "detect.json")["rows"]
    unknown = query.read(args.run / "unknown.json")
    candidates = query.read(args.run / "search.json")["rows"] if unknown else []
    names = {x["text"][a:b].strip().lower() for x, row in zip(items, spans, strict=True) for a, b, _ in row}
    decisions, sha = resolve(query, args.edition, names, unknown, candidates)
    with (args.run / "links.jsonl").open("x") as out:
        for record in assemble(items, spans, decisions, sha):
            print(json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False), file=out)


if __name__ == "__main__":
    main()
