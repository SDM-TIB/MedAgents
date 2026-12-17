"""S6 · Stage 6 · Allocate whole document families to dev or test and write the hash lock.

Input:  the verified candidates from stage 3 and the family table of S2
Output: dev.jsonl (51 pairs), test.jsonl (57 pairs), evidence.tsv, verification.tsv, LOCK.sha256
Run:    python -m step1.s6_question_set.stage6_split.split

Lock independently screened graph pairs once, with family-disjoint allocation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from step1.s6_question_set.stage5_image_check.read import (
    AUDIENCES,
    CACHE,
    CANDIDATES,
    MODELS,
    PAGES,
    ensure,
    index,
    page_path,
    rows,
    tsv,
)
from core.record import ROOT, run, sha, write
from core.vision import digest

SEED = 20261213
OUT = ROOT / "step1/s6_question_set"
LOCK = OUT / "LOCK.sha256"
FIGURES = ROOT / "build/question_figures/candidates.jsonl"
CATALOG = [PAGES, ROOT / "step1/s1_split_dedup/documents.tsv", ROOT / "step1/s2_document_families/families.tsv"]
SPLITS = ("dev", "test")


def order(*keys):
    return hashlib.sha256("|".join(map(str, (SEED, *keys))).encode("utf-8")).hexdigest()


def normalize(wording):
    return " ".join(
        re.sub(r"[^\w%<>≥≤+-]+", " ", unicodedata.normalize("NFKC", wording.casefold())).split()
    )


def duplicate_filter(items):
    registered = set()
    seen = set()
    kept = []
    for r in sorted(items, key=lambda q: order("dedup", q["seed_id"])):
        seed = r["seed_id"]
        ensure(seed not in registered, "duplicate seed ID")
        registered.add(seed)
        pair = {normalize(r["question_" + a]) for a in AUDIENCES}
        ensure("" not in pair, "missing question")
        if pair & seen:
            continue
        seen.update(pair)
        kept.append(r)
    return kept


def contribution(r):
    yes = r["answerable"]
    return (
        int(yes),
        int(not yes),
        int(yes and r["evidence_statements_required"] > 1),
        int(yes and any(b["kind"] == "figure" for b in r["evidence"])),
    )


def allocate(items):
    """Minimize the exact, pre-registered greedy imbalance. No random restarts."""
    counts = defaultdict(list)
    for r in items:
        counts[r["family_id"]].append(contribution(r))
    vectors = {fam: (*(sum(k) for k in zip(*v, strict=True)), 1) for fam, v in counts.items()}
    ensure(len(vectors) > 1, "not enough families")
    total = tuple(map(sum, zip(*vectors.values(), strict=True)))
    delta = [0] * len(total)
    assignments = {}
    for fam in sorted(vectors, key=lambda f: (-sum(vectors[f][:2]), order("order", f))):

        def key(split, fam=fam):
            shift = 1 if split == "dev" else -1
            imbalance = sum(
                Fraction((i + shift * j) ** 2, n**2)
                for i, j, n in zip(delta, vectors[fam], total, strict=True)
                if n
            )
            return imbalance, order("side", fam, split)

        side = min(SPLITS, key=key)
        assignments[fam] = side
        for i, v in enumerate(vectors[fam]):
            delta[i] += v if side == "dev" else -v
    return assignments


def criteria(r, audience):
    """Score only the requested target. Do not require repeating question premises."""
    if not r["answerable"]:
        return []
    reference = r["reference_answer" + ("_patient" if audience == "patient" else "")].strip()
    if r["task_type"] == "mh_compare":
        parts = reference.split(";")
        ensure(
            len(parts) == 2 and all("class " in s.lower() for s in parts), "malformed comparison reference"
        )
    else:
        parts = [reference]
    reader = (
        " An unambiguous plain-language equivalent with the same strength and direction is sufficient."
        if audience == "patient"
        else ""
    )
    return [
        f"Give the requested fact in its stated setting ({s.strip().rstrip('.')}).{reader}" for s in parts
    ]


def expand(r, side):
    fields = (
        "seed_id",
        "family_id",
        "answerable",
        "origin",
        "derived",
        "task_type",
        "statement_ids",
        "hops_declared",
        "evidence_statements_required",
        "evidence",
        "verbalizer",
        "verification_id",
    )
    shared = {k: r[k] for k in fields}
    for a in AUDIENCES:
        ref = r["reference_answer" + ("_patient" if a == "patient" else "")]
        qid = order("question", r["seed_id"], a)[:20]
        yield {
            **shared,
            "question_id": qid,
            "question": r["question_" + a].strip(),
            "split": side,
            "audience": a,
            "language": "en",
            "reference": ref if r["answerable"] else None,
            "criteria": criteria(r, a),
        }


def validate(items):
    splits = {name: [q for q in items if q["split"] == name] for name in SPLITS}
    ensure(sum(map(len, splits.values())) == len(items), "unexpected partition")
    ensure(len({q["question_id"] for q in items}) == len(items), "duplicate question")
    for name in SPLITS:
        group = splits[name]
        ensure(any(r["answerable"] for r in group), "no positives")
        ensure(
            all(
                r["answerable"] == bool(r["evidence"]) == bool(r["reference"]) == bool(r["criteria"])
                for r in group
            ),
            "ambiguous abstention",
        )
        paired = defaultdict(list)
        for q in group:
            paired[q["seed_id"]].append(q)
        for pair in paired.values():
            ensure(len(pair) == 2 and {p["audience"] for p in pair} == set(AUDIENCES), "broken pair")
            for key in ("family_id", "answerable", "evidence", "verification_id"):
                ensure(pair[0][key] == pair[1][key], "mismatched assignment")
    for key in ("seed_id", "family_id", "statement_ids", "question", "images", "documents"):

        def values(group, key=key):
            if key == "question":
                return {normalize(q["question"]) for q in group}
            if key == "statement_ids":
                return {s for q in group for s in q[key]}
            if key == "images":
                return {b["image_sha256"] for r in group for b in r["evidence"]}
            if key == "documents":
                return {b["page_id"].rsplit("_p", 1)[0] for r in group for b in r["evidence"]}
            return {r[key] for r in group}

        ensure(values(splits["dev"]).isdisjoint(values(splits["test"])), f"leakage in {key}")
    return splits


def check_region(b, family, pages):
    p = pages[b["page_id"]]
    ensure(b["kind"] in ("text", "figure", "table"), "unsupported region")
    ensure(
        p["image_sha256"] == b["image_sha256"]
        and p["image_relpath"] == b["image"]
        and p["family_id"] == family,
        "evidence lineage",
    )
    page_path(p)
    x, y, r, d = b["box"]
    ensure(
        all(type(v) is int for v in b["box"])
        and 0 <= x < r <= int(p["width_px"])
        and 0 <= y < d <= int(p["height_px"]),
        "rectangle",
    )


def technical_failures():
    """Only recognize documented exhaustion of both format attempts. Transport errors stop the lock."""
    errors = defaultdict(list)
    for file in sorted((ROOT / "runs").glob("*-verify-*/outcomes.jsonl")):
        folder = file.parent
        start = json.loads((folder / "start.json").read_bytes())
        if start["parameters"]["batch"] != "main" or not (folder / "manifest.json").is_file():
            continue
        m = json.loads((folder / "manifest.json").read_bytes())
        ensure(m["outputs_sha256"]["outcomes.jsonl"] == sha(file), "verification digest")
        for record in rows(file):
            if record["reason"] != "incomplete" or record.get("error") not in {
                "JSONDecodeError",
                "ValueError",
                "KeyError",
                "TypeError",
                "AttributeError",
            }:
                continue
            seed = record["seed_id"]
            for f in (folder / seed).glob("*-2-response-*.json"):
                # Only the task that exhausted the format allowance is unresolved.
                # A sibling such as synonym expansion may have succeeded on attempt two.
                stage = f.name.rsplit("-2-response-", 1)[0]
                accepted_name = f"{seed}/{stage}-answer.json"
                if accepted_name in m["outputs_sha256"]:
                    ensure(sha(folder / accepted_name) == m["outputs_sha256"][accepted_name], "accepted record")
                    continue
                ensure(sha(f) == m["outputs_sha256"][str(f.relative_to(folder))], "rejected record")
                raw = json.loads(f.read_bytes())
                if raw.get("status") == 200 and raw.get("response", {}).get("choices"):
                    errors[seed].append((folder.name, record["error"], sha(f)))
    return errors


def decision(r, errors, run_inputs):
    seed = r["qid"]
    ensure(re.fullmatch(r"[a-zA-Z0-9._-]{1,90}", seed), "invalid seed")
    path = CACHE / "main" / (seed + ".json")
    if not path.is_file():
        ensure(len(errors[seed]) == 1, f"unfinished review {seed}")
        name, code, fingerprint = errors[seed][0]
        run_inputs.add(ROOT / "runs" / name / "manifest.json")
        return {
            "seed_id": seed,
            "verified": False,
            "reason": "invalid_review_format",
            "run_id": name,
            "review_error": code,
            "fingerprint": fingerprint,
        }
    check = json.loads(path.read_bytes())
    folder = ROOT / "runs" / check["run_id"]
    manifest = folder / "manifest.json"
    job = json.loads(manifest.read_bytes())
    expected = job["outputs_sha256"][seed + "/result.json"]
    saved = folder / seed / "result.json"
    ensure(sha(saved) == expected and json.loads(saved.read_bytes()) == check, "review drift")
    ensure(
        check["models"] == MODELS and check["seed_id"] == seed and check["input_sha256"] == digest(r),
        "seed drift",
    )
    ensure(check["fingerprint"] == job["parameters"]["fingerprint"], "wrong batch")
    run_inputs.update([path, manifest])
    return check


def collect(inputs):
    errors = technical_failures()
    eligible = []
    ledger = {}
    run_inputs = set()
    pages, _ = index()
    families = {row["family_id"] for row in tsv(CATALOG[2])}
    for path in inputs:
        for r in rows(path):
            seed = r["qid"]
            ensure(seed not in ledger, "duplicate candidate")
            c = decision(r, errors, run_inputs)
            audit = {
                "seed_id": seed,
                "origin": r["origin"],
                "task_type": r["task_type"],
                "derived": r.get("derived") or "",
                "candidate_run": r["run_id"],
                "candidate_sha256": digest(r),
                "verification_run": c["run_id"],
                "decision": c["reason"],
                "review_sha256": digest(c),
                "locator": MODELS["locator"],
                "reader": MODELS["reader"],
                "negative_controls": ",".join(c.get("negative_controls", [])),
                "split": "",
                "family_id": "",
            }
            ledger[seed] = audit
            if not c["verified"]:
                continue
            ensure(c["family_id"] in families, "family")
            evidence = c["evidence"]
            positive = r["origin"] != "gap"
            ensure(bool(evidence) == positive, "positive requires a region")
            if positive:
                cb = r["closed_book"]
                ensure(
                    cb["n_graded_expert"] == cb["n_graded_patient"] == 3
                    and cb["n_correct_expert"] < 3
                    and not cb["trivial_3of3"],
                    "failed closed book",
                )
                ensure(c["reason"] == "two_readers", "missing reader")
                for b in evidence:
                    check_region(b, c["family_id"], pages)
                if r["origin"] == "kg_figure" and not any(b["kind"] == "figure" for b in evidence):
                    audit["decision"] = "not_graphical"
                    continue
            else:
                ensure(
                    c["reason"] == "two_negative_readers" and len(c["negative_controls"]) >= 3,
                    "incomplete negative audit",
                )
                ensure(pages[c["negative_controls"][0]]["family_id"] == c["family_id"], "negative anchor")
            eligible.append(
                {
                    **r,
                    "seed_id": seed,
                    "family_id": c["family_id"],
                    "evidence": evidence,
                    "answerable": positive,
                    "verbalizer": r["verbalization"]["model_returned"],
                    "verification_id": audit["review_sha256"],
                }
            )
    kept = duplicate_filter(eligible)
    accepted = {r["seed_id"] for r in kept}
    for r in eligible:
        if r["seed_id"] not in accepted:
            ledger[r["seed_id"]]["decision"] = "duplicate_question"
    return kept, ledger, run_inputs


def write_tsv(path, records):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def totals(items):
    return {
        "formulations": len(items),
        "pairs": len(items) // 2,
        "families": len({q["family_id"] for q in items}),
        "pairs_by_origin": dict(Counter(q["origin"] for q in items if q["audience"] == "expert")),
        "primary_pairs": sum(q["answerable"] and q["audience"] == "expert" for q in items),
        "figure_pairs": sum(
            q["audience"] == "expert" and any(b["kind"] == "figure" for b in q["evidence"]) for q in items
        ),
        "distinct_evidence_images": len({b["image_sha256"] for q in items for b in q["evidence"]}),
    }


def lock_stage(dry=False):
    immutable = CATALOG + sorted((ROOT / "protocols").glob("P1*.md")) + [ROOT / "protocols/P1.sha256"]
    exports = ["dev.jsonl", "test.jsonl", "evidence.tsv", "verification.tsv"]
    ensure(
        not any((OUT / file).exists() for file in exports + ["LOCK.sha256"]),
        "already locked or partial export",
    )
    inputs = [CANDIDATES, FIGURES]
    for line in (ROOT / "protocols/P1.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        ensure(sha(ROOT / name) == expected, "P1 file changed " + name)
    eligible, ledger, run_inputs = collect(inputs)
    from step1.s6_question_set.stage5_image_check.final_edition_veto import check_edition

    eligible, checks = check_edition(eligible, ledger, run_inputs)
    assignment = allocate(eligible)
    items = []
    for r in eligible:
        split = assignment[r["family_id"]]
        ledger[r["seed_id"]].update(split=split, family_id=r["family_id"])
        items.extend(expand(r, split))
    items.sort(key=lambda q: q["question_id"])
    partitions = validate(items)
    summary = {name: totals(q) for name, q in partitions.items()}
    summary["overall"] = totals(items)
    summary["screening"] = dict(Counter(d["decision"] for d in ledger.values()))
    ensure(
        summary["overall"]["primary_pairs"] >= 50, "need additional verified hard pairs before allocation"
    )
    print(json.dumps(summary, indent=2))
    if dry:
        return
    with run(
        "split",
        [Path(__file__), *inputs, *sorted(run_inputs), *immutable],
        {"rule": "P1-split 1.0", "veto": "P1-native-check 1.0"},
        MODELS,
    ) as folder:
        write(folder / "summary.json", summary)
        write(folder / "assignment.json", assignment)
        write(folder / "gap-confirmation.json", checks)
        for name, group in partitions.items():
            with (folder / (name + ".jsonl")).open("x", encoding="utf-8") as f:
                for q in group:
                    f.write(json.dumps(q, sort_keys=True, ensure_ascii=False) + "\n")
        write_tsv(folder / "verification.tsv", [ledger[s] for s in sorted(ledger)])
        write_tsv(
            folder / "evidence.tsv",
            [
                {
                    "question_id": q["question_id"],
                    "region": i,
                    "page_id": b["page_id"],
                    "box": json.dumps(b["box"], separators=(",", ":")),
                    "kind": b["kind"],
                    "image_sha256": b["image_sha256"],
                    "verification_id": q["verification_id"],
                }
                for q in items
                for i, b in enumerate(q["evidence"], 1)
            ],
        )
        with (folder / LOCK.name).open("x") as lock:
            for path in sorted(immutable + [OUT / n for n in exports]):
                check = sha(folder / path.name if path.parent == OUT else path)
                print(f"{check}  {path.relative_to(ROOT)}", file=lock)
        for name in exports + [LOCK.name]:
            # Publish copies: release edits can never mutate the private run's inodes.
            with (OUT / name).open("xb") as f:
                f.write((folder / name).read_bytes())
            ensure(sha(OUT / name) == sha(folder / name), "export write failure")
            os.chmod(OUT / name, 0o444)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run", action="store_true", help="Report once after verification, before locking"
    )
    lock_stage(parser.parse_args().dry_run)
