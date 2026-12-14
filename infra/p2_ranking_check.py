"""Independent offline replay of the twelve neural P2 development channels.

Input is one prepared index (``build/search-prepare-*``) whose GPU workers exported full item rankings.
From ``items.json`` and ``gpu/{dense,late}-{text,image}/rankings.jsonl`` alone the check rebuilds, question
by question, the partition by unit, the collapse to distinct images with both tie-breaks, the top ten with
scores, the ranks of all target images and every fusion that consists of neural channels only. With a
finished evaluation it compares these with ``responses.jsonl`` and verifies the hashes that bind the run
to the index and to the ranking files. This command never opens the text or image exports or vectors
and imports no primary ranking code. The optional dev file is read to extract target hashes. The separate
full check can supply independently computed lexical rankings for the mixed fusions.

    .venv/bin/python infra/p2_ranking_check.py build/search-prepare-ID \
        --run runs/search-evaluate-ID --dev benchmark/dev.jsonl

Exit status: 0 agreement (or complete reconstruction without a run), 1 the run deviates, 2 input rejected
as inconsistent, 3 incomplete (pending GPU sources or gaps).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from hashlib import sha256
from pathlib import Path

RRF_K = 60
TOP = 10
SENTINEL = -1e9  # Score of the late worker's empty document. Dropped for late sources only.
UNITS = {"text": ("page", "chunk", "context", "caption"), "image": ("image", "crop")}
SOURCES = {f"{family}-{modality}": (family, modality) for family in ("dense", "late") for modality in UNITS}
NEURAL = tuple(f"{family}_{unit}" for family, modality in SOURCES.values() for unit in UNITS[modality])
BM25 = tuple(f"bm25_{unit}" for unit in UNITS["text"])
BM25 += ("bm25_en_page", "bm25_en_chunk", "bm25_en_caption")
MODEL_FIELDS = ("model_key", "hf_repo_id", "hf_revision", "similarity_fn")
DEV_KEY = "benchmark/dev.jsonl"
QUERY_ID = re.compile(rb'\{"query_id":"([^"\\]+)"')
SHOWN = 40  # Deviations and gaps printed by the text report. The JSON report keeps all of them.
NOT_VERIFIABLE = (
    "Fusions with a BM25 component are skipped. Their full lexical rankings need the private question "
    + "and index texts, which this check never opens.",
    "Scores are taken from rankings.jsonl as measured. Encoding, similarity and vectors are not replayed.",
    "The unit map is items.json. Its agreement with text.jsonl and image.jsonl is bound by hash only.",
    "The text/table and figure strata need crop boxes. Only the ranks of all target images are rebuilt.",
    "Fused scores use the float sum of 1/(60+rank) terms. An exact rational sum can differ in the last bit.",
    "Recall, MRR, intervals and the selection are the task of infra/p2_statistics_check.py, the seven "
    + "BM25 channels the task of infra/lexical_check.py.",
)


class Rejected(ValueError):
    """The input is not a consistent set of measured rankings or does not belong to the run."""


def need(condition, message: str) -> None:
    if not condition:
        raise Rejected(message)


def digest(path: Path) -> str:
    stream = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            stream.update(block)
    return stream.hexdigest()


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Rejected(f"Unreadable {path.name}: {error}") from None


def scan(path: Path, key) -> tuple[str, dict]:
    """One pass over a JSONL file: SHA-256 and the byte offset of every keyed line."""
    stream, offsets, position = sha256(), {}, 0
    with path.open("rb") as file:
        for number, line in enumerate(file, start=1):
            stream.update(line)
            try:
                name = key(line)
            except (ValueError, KeyError, TypeError) as error:
                raise Rejected(f"{path.name} line {number}: malformed ({type(error).__name__})") from None
            if name is not None:
                need(name not in offsets, f"{path.name} line {number}: repeated record {name}")
                offsets[name] = position
            position += len(line)
    return stream.hexdigest(), offsets


def line_at(path: Path, offset: int) -> dict:
    with path.open("rb") as file:
        file.seek(offset)
        return json.loads(file.readline())


# Inputs


def load_items(index: Path) -> tuple[dict, dict[str, tuple[str, str, str]]]:
    """Unit, page and image hash per item. The file must be the one sealed by index.json."""
    meta = read_json(index / "index.json")
    need(isinstance(meta, dict) and meta.get("run_id") == index.name, "index.json names another index")
    files = meta.get("files") or {}
    need(files.get("items.json") == digest(index / "items.json"), "items.json is not sealed by index.json")
    items = {}
    for key, item in read_json(index / "items.json").items():
        try:
            unit, page, image = item["unit"], item["page_id"], item["image_sha256"]
        except (KeyError, TypeError):
            raise Rejected(f"items.json: malformed item {key}") from None
        need(isinstance(page, str) and isinstance(image, str), f"items.json: untyped item {key}")
        need(any(unit in units for units in UNITS.values()), f"items.json: unknown unit of {key}")
        items[key] = (unit, page, image)
    return meta, items


def query_id(line: bytes) -> str:
    """The worker writes query_id first. Any other layout falls back to parsing the whole line."""
    found = QUERY_ID.match(line)
    name = found.group(1).decode() if found else json.loads(line)["query_id"]
    need(isinstance(name, str), "untyped query_id")
    return name


def load_source(index: Path, name: str, meta: dict, items: dict) -> dict:
    """A finished worker export with its offsets, or the reason why it is still pending."""
    family, modality = SOURCES[name]
    folder = index / "gpu" / name
    source = {"name": name, "family": family, "modality": modality, "pending": None}
    source["ids"] = {key for key, item in items.items() if item[0] in UNITS[modality]}
    if not (folder / "manifest.json").is_file() or not (folder / "rankings.jsonl").is_file():
        return {**source, "pending": "manifest.json or rankings.jsonl is missing"}
    manifest = read_json(folder / "manifest.json")
    need(isinstance(manifest, dict), f"{name}: invalid manifest")
    if manifest.get("status") != "completed" or manifest.get("aborts"):
        return {**source, "pending": f"worker status {manifest.get('status')!r}"}
    try:
        inputs, model = manifest["inputs"], manifest["model"]
        bound = manifest["artifacts"]["rankings_jsonl_sha256"]
        top_k = manifest["parameters"]["top_k"]
    except (KeyError, TypeError):
        raise Rejected(f"{name}: incomplete manifest") from None
    need(model.get("family") == family and inputs.get("modality") == modality, f"{name}: other model")
    need(top_k == 0, f"{name}: the export is not a full ranking")
    need(inputs.get("corpus_count") == len(source["ids"]), f"{name}: item count differs from items.json")
    files = meta.get("files") or {}
    need(
        inputs.get("corpus_sha256") == files.get(f"{modality}.jsonl")
        and inputs.get("query_sha256") == files.get("queries.jsonl"),
        f"{name}: corpus or queries are not the files sealed by index.json",
    )
    sha, offsets = scan(folder / "rankings.jsonl", query_id)
    need(sha == bound, f"{name}: rankings.jsonl differs from its manifest")
    need(len(offsets) == inputs.get("query_count"), f"{name}: number of rankings differs from the manifest")
    return {
        **source,
        "path": folder / "rankings.jsonl",
        "offsets": offsets,
        "rankings_sha256": sha,
        "manifest_sha256": digest(folder / "manifest.json"),
        "model": {field: model.get(field) for field in MODEL_FIELDS},
    }


def components(method: str) -> list[str] | None:
    """Parts of a fusion name, or None for a name the protocol cannot produce."""
    parts = method.removeprefix("rrf+").split("+")
    valid = method.startswith("rrf+") and len(parts) in (2, 3) and parts == sorted(set(parts))
    return parts if valid and set(parts) <= set(BM25 + NEURAL) else None


def load_run(run: Path, index: Path, meta: dict, sources: dict) -> dict:
    """Accept a finished evaluation bound to this index and to the local ranking files."""
    manifest = read_json(run / "manifest.json")
    need(isinstance(manifest, dict), "Invalid run manifest")
    need(manifest.get("phase") == "evaluate" and manifest.get("abort") is None, "Not a finished evaluation")
    name = run.resolve().name
    need(name.startswith("search-evaluate-") and manifest.get("run_id") == name, "Unexpected run identity")
    bound = manifest.get("inputs_sha256") or {}
    need((manifest.get("parameters") or {}).get("index") == index.name, "The run names another index")
    need(bound.get("index") == digest(index / "index.json"), "The run binds another index.json")
    need(bound.get("source") == meta.get("source"), "Run and index bind different source files")
    outputs = manifest.get("outputs_sha256") or {}
    need(outputs.get("gpu.json") == digest(run / "gpu.json"), "gpu.json is missing or was changed")
    gpu = read_json(run / "gpu.json")
    for key, source in sources.items():
        entry = gpu.get(key) or {}
        if source["pending"]:
            continue  # Reported as a gap. A finished run cannot rest on this unfinished local export.
        need(entry.get("rankings") == source["rankings_sha256"], f"The run used other {key} rankings")
        need(entry.get("manifest") == source["manifest_sha256"], f"The run used another {key} manifest")
        need(entry.get("revision") == source["model"]["hf_revision"], f"{key}: model revision differs")

    def key(line: bytes):
        row = json.loads(line)
        method, qid = row["method"], row["question_id"]
        need(isinstance(method, str) and isinstance(qid, str), "untyped method or question")
        counts[method] = counts.get(method, 0) + 1
        return None if method in BM25 else (method, qid)

    counts: dict[str, int] = {}
    sha, offsets = scan(run / "responses.jsonl", key)
    need(outputs.get("responses.jsonl") == sha, "responses.jsonl is missing or was changed")
    return {
        "manifest": manifest,
        "path": run / "responses.jsonl",
        "offsets": offsets,
        "methods": counts,
        "responses_sha256": sha,
    }


def load_targets(path: Path, meta: dict) -> dict[str, list[str]]:
    """Sorted distinct target image hashes per question. No other field of dev.jsonl is kept."""
    need(path.name == "dev.jsonl", "Only the locked development file dev.jsonl is accepted")
    bound = ((meta.get("source") or {}).get("files") or {}).get(DEV_KEY)
    need(path.is_file() and bound == digest(path), "dev.jsonl is not the file bound by the index")
    targets = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
                qid = row["question_id"]
                hashes = sorted({region["image_sha256"] for region in row["evidence"]})
                need(isinstance(qid, str) and qid not in targets, "invalid or duplicated question")
                need(all(isinstance(sha, str) for sha in hashes), "invalid evidence image")
            except (ValueError, KeyError, TypeError) as error:
                reason = error if isinstance(error, Rejected) else type(error).__name__
                raise Rejected(f"dev.jsonl line {number}: {reason}") from None
            targets[qid] = hashes
    return targets


# Reconstruction


def partition(record: dict, source: dict, items: dict) -> dict[str, list[tuple[float, str, str]]]:
    """Split one full item ranking by unit before any page rank exists. Validate it on the way."""
    name, family, ids = source["name"], source["family"], source["ids"]
    for field, value in source["model"].items():
        need(record.get(field) == value, f"{name}: {field} differs from the worker manifest")
    need(record.get("modality") == source["modality"], f"{name}: modality differs")
    hits = record.get("hits")
    need(isinstance(hits, list) and len(hits) == len(ids), f"{name}: truncated ranking")
    need(record.get("total_candidates") == record.get("top_k") == len(ids), f"{name}: candidate count")
    scored = {f"{family}_{unit}": [] for unit in UNITS[source["modality"]]}
    seen, previous = set(), math.inf
    for rank, hit in enumerate(hits, start=1):
        try:
            key, score = hit["id"], hit["score"]
            need(hit["rank"] == rank and key in ids and key not in seen, f"{name}: rank or item at {rank}")
        except (KeyError, TypeError):
            raise Rejected(f"{name}: malformed hit at {rank}") from None
        need(type(score) in (float, int) and math.isfinite(score), f"{name}: non-finite score at {rank}")
        need(previous >= score, f"{name}: scores are not sorted at {rank}")
        seen.add(key)
        previous = score
        if family == "late" and score == SENTINEL:
            continue
        unit, page, image = items[key]
        scored[f"{family}_{unit}"].append((score, page, image))
    return scored


def collapse(scored) -> tuple[list[tuple[float, str, str]], int]:
    """Best item score per image, smallest page on equal scores, images by score then ascending hash.

    Returns (negated score, image, page) in rank order and the number of images whose page was decided by
    the page tie-break.
    """
    best: dict[str, tuple[float, str]] = {}
    tied = set()
    for score, page, image in scored:
        current = best.get(image)
        if current is None or -score < current[0]:
            best[image] = (-score, page)
            tied.discard(image)
        elif -score == current[0] and page != current[1]:
            best[image] = (-score, min(page, current[1]))
            tied.add(image)
    return sorted((negated, image, page) for image, (negated, page) in best.items()), len(tied)


def fuse(rankings: list[list[tuple[float, str, str]]]) -> list[tuple[float, str, str]]:
    """Reciprocal rank fusion over full lists. The page of the best single rank represents an image."""
    votes: dict[str, list[float]] = {}
    pages: dict[str, tuple[int, str]] = {}
    for ranking in rankings:
        for rank, (_, image, page) in enumerate(ranking, start=1):
            votes.setdefault(image, []).append(1.0 / (RRF_K + rank))
            pages[image] = min(pages.get(image, (rank, page)), (rank, page))
    return sorted((-math.fsum(parts), image, pages[image][1]) for image, parts in votes.items())


def rebuild(method: str, qid: str, ranking: list, targets: list[str] | None) -> dict:
    """The comparable part of a per-question record: length, top ten and ranks of all target images."""
    record = {
        "method": method,
        "question_id": qid,
        "n_ranked": len(ranking),
        "hits": [
            {"page_id": page, "image_sha256": image, "score": -negated}
            for negated, image, page in ranking[:TOP]
        ],
    }
    if targets is not None:
        places = {image: rank for rank, (_, image, _) in enumerate(ranking, start=1)}
        record["target_ranks"] = [places.get(image) for image in targets]
    return record


def image_ties(ranking: list) -> tuple[int, int]:
    """Adjacent images with equal scores: in the whole list, and touching the top ten."""
    pairs = [i for i in range(len(ranking) - 1) if ranking[i][0] == ranking[i + 1][0]]
    return len(pairs), sum(i < TOP for i in pairs)


def differences(rebuilt: dict, reported: dict) -> list[str]:
    """Readable differences between a rebuilt record and the row of responses.jsonl."""
    found = []
    if reported.get("n_ranked") != rebuilt["n_ranked"]:
        found.append(f"n_ranked reported {reported.get('n_ranked')!r}, got {rebuilt['n_ranked']}")
    hits = reported.get("hits")
    if not isinstance(hits, list) or len(hits) != len(rebuilt["hits"]):
        found.append(f"top ten has another length than {len(rebuilt['hits'])}")
    else:
        for rank, (theirs, ours) in enumerate(zip(hits, rebuilt["hits"], strict=True), start=1):
            if theirs != ours:
                fields = [f for f in ours if not isinstance(theirs, dict) or theirs.get(f) != ours[f]]
                extra = [] if not isinstance(theirs, dict) else sorted(set(theirs) - set(ours))
                found.append(f"top ten differs first at rank {rank} in {', '.join(fields + extra)}")
                break
    if "target_ranks" in rebuilt:
        metrics = reported.get("metrics") or {}
        ranks = metrics.get("all", {}).get("ranks", []) if isinstance(metrics, dict) else None
        if ranks != rebuilt["target_ranks"]:
            found.append(f"target ranks reported {ranks!r}, got {rebuilt['target_ranks']!r}")
    return found


def check(
    index: Path, run: Path | None = None, dev: Path | None = None, out: Path | None = None, *, lexical=None
) -> dict:
    """Return the complete report. Raise ``Rejected`` for inconsistent input."""
    index = index.resolve()
    meta, items = load_items(index)
    sources = {name: load_source(index, name, meta, items) for name in SOURCES}
    ready = [source for source in sources.values() if not source["pending"]]
    reported = None if run is None else load_run(run, index, meta, sources)
    targets = None if dev is None else load_targets(dev, meta)
    if out is not None:
        folder = out.resolve().parent
        protected = [index] + ([] if run is None else [run.resolve()])
        inside = any(root == folder or root in folder.parents for root in protected)
        sealed = any((folder / name).exists() for name in ("manifest.json", "index.json"))
        need(not inside and not sealed, "The output would be written into an index or a run")
        need(not out.exists(), "The output file exists already")

    deviations, gaps = (
        [],
        [f"{s['name']}: pending, {s['pending']}" for s in sources.values() if s["pending"]],
    )
    lexical = {} if lexical is None else lexical
    need(set(lexical) <= set(BM25), "Unexpected external channel")
    methods = {} if reported is None else reported["methods"]
    fusions, skipped = {}, {}
    for method in sorted(set(methods) - set(BM25 + NEURAL)):
        parts = components(method)
        if parts is None:
            deviations.append(f"responses.jsonl: unexpected method {method}")
        elif set(parts) <= set(NEURAL) | lexical.keys():
            fusions[method] = parts
        else:
            skipped[method] = [part for part in parts if part in BM25]
    for method in NEURAL:
        if reported is not None and method not in methods:
            gaps.append(f"responses.jsonl: no record of {method}")

    order = list(dict.fromkeys(qid for source in ready for qid in source["offsets"]))
    for method, supplied in lexical.items():
        need(set(supplied) == set(order), f"{method}: lexical and neural queries differ")
    for source in ready:
        for qid in order:
            if qid not in source["offsets"]:
                gaps.append(f"{source['name']}: no ranking for question {qid}")
    if targets is not None and ready:
        for qid in sorted(set(targets) ^ set(order)):
            gaps.append(f"question {qid} is only in {'dev.jsonl' if qid in targets else 'the rankings'}")

    channels = {
        method: {"questions": 0, "ranked_min": None, "ranked_max": None, "page_ties": 0, "image_ties": 0}
        | {"image_ties_top": 0, "compared": 0, "identical": 0, "target_ranks": 0}
        for method in (*NEURAL, *fusions)
    }
    pending = set() if reported is None else set(reported["offsets"])
    stream = None
    if out is not None:
        stream = os.fdopen(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8")
    try:
        for qid in order:  # One question at a time. Nothing but counters survives the iteration.
            rankings, ties = {}, {}
            for source in ready:
                if qid not in source["offsets"]:
                    continue
                record = line_at(source["path"], source["offsets"][qid])
                need(record.get("query_id") == qid, f"{source['name']}: query order changed while reading")
                for method, scored in partition(record, source, items).items():
                    rankings[method], ties[method] = collapse(scored)
            channels_for_fusion = {**rankings, **{m: r[qid] for m, r in lexical.items()}}
            for method, parts in fusions.items():
                if all(part in channels_for_fusion for part in parts):
                    rankings[method], ties[method] = fuse([channels_for_fusion[part] for part in parts]), 0
            wanted = None if targets is None else targets.get(qid)
            for method, ranking in rankings.items():
                rebuilt = rebuild(method, qid, ranking, wanted)
                stats = channels[method]
                size, (everywhere, top) = len(ranking), image_ties(ranking)
                stats["questions"] += 1
                stats["ranked_min"] = (
                    size if stats["ranked_min"] is None else min(stats["ranked_min"], size)
                )
                stats["ranked_max"] = (
                    size if stats["ranked_max"] is None else max(stats["ranked_max"], size)
                )
                stats["page_ties"] += ties[method]
                stats["image_ties"] += everywhere
                stats["image_ties_top"] += top
                stats["target_ranks"] += "target_ranks" in rebuilt
                if stream is not None:
                    stream.write(json.dumps(rebuilt, sort_keys=True, separators=(",", ":")) + "\n")
                if reported is None:
                    continue
                if (method, qid) not in reported["offsets"]:
                    if method in methods:
                        gaps.append(f"responses.jsonl: no record of {method} for question {qid}")
                    continue
                pending.discard((method, qid))
                found = differences(rebuilt, line_at(reported["path"], reported["offsets"][method, qid]))
                stats["compared"] += 1
                stats["identical"] += not found
                deviations += [f"{method} {qid}: {text}" for text in found]
    except BaseException:
        if stream is not None:
            out.unlink()  # A partial reconstruction must not look like a result.
        raise
    finally:
        if stream is not None:
            stream.close()
    unchecked: dict[str, int] = {}
    for method, _ in pending:
        if method in channels:
            unchecked[method] = unchecked.get(method, 0) + 1
    gaps += [
        f"responses.jsonl: {n} records of {m} could not be rebuilt" for m, n in sorted(unchecked.items())
    ]

    if deviations:
        verdict = "deviations"
    elif gaps:
        verdict = "incomplete"
    else:
        verdict = "reconstructed" if reported is None else "agreement"
    return {
        "index": index.name,
        "run": None if reported is None else reported["manifest"]["run_id"],
        "commit": None if reported is None else reported["manifest"].get("commit"),
        "verdict": verdict,
        "inputs_sha256": {
            "index.json": digest(index / "index.json"),
            "items.json": meta["files"]["items.json"],
            **{f"gpu/{s['name']}/rankings.jsonl": s["rankings_sha256"] for s in ready},
            **({} if reported is None else {"responses.jsonl": reported["responses_sha256"]}),
            **({} if dev is None else {DEV_KEY: meta["source"]["files"][DEV_KEY]}),
        },
        "counts": {
            "items": len(items),
            "sources_ready": len(ready),
            "questions": len(order),
            "answerable": None if targets is None else sum(bool(targets.get(qid)) for qid in order),
        },
        "channels": [{"method": method, **stats} for method, stats in channels.items()],
        "skipped_fusions": skipped,
        "deviations": deviations,
        "gaps": gaps,
        "notes": []
        if targets is not None
        else ["dev.jsonl was not supplied. Target ranks stay unchecked."],
        "not_verifiable": list(NOT_VERIFIABLE if skipped else NOT_VERIFIABLE[1:]),
        "output": None if out is None else str(out),
    }


def render(report: dict) -> str:
    counts = report["counts"]
    columns = ("questions", "ranked_min", "ranked_max", "page_ties", "image_ties", "image_ties_top")
    columns += ("compared", "identical", "target_ranks")
    lines = [
        f"P2 ranking check · {report['index']} · run {report['run']} · commit {report['commit']}",
        f"Verdict: {report['verdict'].upper()} ({len(report['deviations'])} deviations, "
        + f"{len(report['gaps'])} gaps)",
        f"Sources ready: {counts['sources_ready']}/{len(SOURCES)}, questions {counts['questions']}, "
        + f"answerable {counts['answerable']}, items {counts['items']}",
        "",
        "\t".join(("method", *columns)),
    ]
    for row in report["channels"]:
        lines.append("\t".join(["" if row[c] is None else str(row[c]) for c in ("method", *columns)]))
    skipped = [f"{name} (needs {', '.join(parts)})" for name, parts in report["skipped_fusions"].items()]
    sections = (
        ("Skipped fusions", skipped),
        ("Deviations", report["deviations"]),
        ("Gaps", report["gaps"]),
        ("Notes", report["notes"]),
        ("Not verifiable", report["not_verifiable"]),
    )
    for title, entries in sections:
        lines += ["", f"{title}: {len(entries)}", *("- " + text for text in entries[:SHOWN])]
        if len(entries) > SHOWN:
            lines.append(f"- … {len(entries) - SHOWN} more, see --json")
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("index", type=Path, help="build/search-prepare-* directory with gpu/ exports")
    parser.add_argument("--run", type=Path, help="finished runs/search-evaluate-* directory to compare")
    parser.add_argument("--dev", type=Path, help="locked benchmark/dev.jsonl, read for target hashes only")
    parser.add_argument("--out", type=Path, help="new JSONL file for the rebuilt per-question records")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    options = parser.parse_args(arguments)
    try:
        report = check(options.index, options.run, options.dev, options.out)
    except Rejected as error:
        print(f"REJECTED: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True) if options.json else render(report))
    return {"deviations": 1, "incomplete": 3}.get(report["verdict"], 0)


if __name__ == "__main__":
    sys.exit(main())
