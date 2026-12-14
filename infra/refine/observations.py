"""Measure observable agent behaviour from sealed responses, never submit model calls."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path
from statistics import median

from eval import stats
from eval.core import ROOT, read, require, rows, sha, write, write_rows
from infra.record import run
from infra.refine import cohort, trace_audit as traces
from infra.refine.wide_cache import METHOD

ORIGINAL = "df3e5e0adfefde249cd103e4efb3d8d0478e6eea9915ecc6e5d8b8580abf835f"
MEASURES = (
    "decision",
    "abstention",
    "answered",
    "first_ten",
    "first_all",
    "retrieved",
    "inspected",
    "cited",
    "exact",
    "document",
    "images_for_citations",
)
POSITIVE = MEASURES[2:]


def observe(q, row, events):
    """Distinguish page presence, image delivery and citation. None is a semantic grade."""
    qid = q["question_id"]
    require(
        row["question_id"] == qid
        and events
        and all(e["question_id"] == qid and e["run_id"] == row["run_id"] for e in events),
        "Trace identity mismatch",
    )
    finals = [e for e in events if e["type"] == "final" and e["source"] == "loop"]
    require(
        len(finals) == 1
        and all(finals[0].get(k) == row.get(k) for k in ("status", "claims", "error_type")),
        "Different final response",
    )
    gold = {p["page_id"] for p in q["evidence"]}
    hits = traces.searches(events)
    first = hits[0]["page_ids"] if hits else []
    any_hit = {p for event in hits for p in event["page_ids"]}
    images = traces.delivered(events)
    claims = row["claims"]
    cited = {p for c in claims for p in c["pages"]}
    has_claims = row["status"] == "answered" and bool(claims)
    linked = has_claims and all(c["pages"] for c in claims) and not row.get("pages_unknown")
    gap = row["status"] == "insufficient" and not claims
    answerable = q["answerable"]
    require(answerable == bool(gold), "Missing or unexpected reference pages")

    def docs(page_ids):
        return {p.rsplit("_p", 1)[0] for p in page_ids}

    tools = [e for e in events if e["type"] == "tool_result"]
    actions = Counter(e["name"] for e in events if e["type"] == "tool_call" and e.get("client") != "stage")
    prompt_images = {
        img["page_id"]
        for e in events
        if e["type"] == "prompt"
        for img in e.get("images", [])
        if img.get("page_id")
    }
    return {
        "question_id": qid,
        "family_id": q["family_id"],
        "audience": q["audience"],
        "answerable": answerable,
        "decision": has_claims if answerable else gap,
        "abstention": gap,
        "answered": has_claims,
        "first_ten": bool(gold) and gold <= set(first[:10]),
        "first_all": bool(gold) and gold <= set(first),
        "retrieved": bool(gold) and gold <= any_hit,
        "inspected": bool(gold) and gold <= images,
        "cited": linked and gold <= cited,
        "exact": linked and gold == cited,
        "document": linked and docs(gold) <= docs(cited),
        "images_for_citations": linked and cited <= images,
        "cited_without_image": bool(cited - images),
        "critical_miss": "no_answer"
        if not has_claims
        else "all_cited"
        if gold <= cited
        else "seen"
        if gold <= images
        else "retrieved"
        if gold <= any_hit
        else "not_retrieved",
        "status": row["status"],
        "error": row["error_type"],
        "searches": row["searches_used"],
        "tool_errors": sum(e["status"] != "ok" for e in tools),
        "actions": dict(actions),
        "prompt_image_pages": len(prompt_images),
        "extra_image_pages": len(images - prompt_images),
        "cites_extra_image": bool(cited & (images - prompt_images)),
        "initial_page_ids": first[:10],
        "image_pages": len(images),
        "cited_pages": len(cited),
        "claims": len(claims),
        "seconds": row["elapsed_seconds"],
        "max_reference_rank": max((first.index(p) + 1 for p in gold), default=None)
        if gold <= set(first)
        else None,
    }


def denominator(data, measure):
    if measure == "decision":
        return data
    return [r for r in data if r["answerable"] == (measure != "abstention")]


def summary(data):
    rates = {}
    for m in MEASURES:
        selected = denominator(data, m)
        rates[m] = [sum(r[m] for r in selected), len(selected)]
    rates.update(
        errors=sum(r["status"] not in ("answered", "insufficient") for r in data),
        tool_errors=sum(r["tool_errors"] for r in data),
        searches=sum(r["searches"] for r in data),
        questions_with_tools=sum(bool(r.get("actions")) for r in data),
        questions_with_more_search=sum(r["searches"] > 1 for r in data),
        with_more_images=sum(r.get("extra_image_pages", 0) > 0 for r in data),
        cites_more_images=sum(bool(r.get("cites_extra_image")) for r in data),
        max_searches=max(r["searches"] for r in data),
        median_seconds=median(r["seconds"] for r in data),
        answers_citing_unseen_images=sum(r["cited_without_image"] for r in data),
        losses=Counter(r["critical_miss"] for r in data if r["answerable"]),
    )
    return rates


def compare(left, right):
    stats.pair_rows(left, right)
    result = {}
    for m in MEASURES:
        pairs = stats.pair_rows(denominator(left, m), denominator(right, m))
        result[m] = stats.paired(pairs, field=m)
    return result


def collect(folder, arm, questions, scope):
    require(folder.resolve().parent == ROOT / "runs" and not folder.is_symlink(), "Expected a local run")
    manifest = folder / "manifest.json"
    meta = read(manifest)
    original = sha(manifest) == ORIGINAL
    require(
        meta["run_id"] == folder.name
        and meta["abort"] is None
        and meta["inputs_sha256"]["retrieval/FROZEN.yaml"] == sha(traces.FROZEN),
        "Changed or aborted run",
    )
    require(meta["parameters"]["scope"] == scope and arm in traces.ARMS, "Incompatible arm or scope")
    path = traces.checked(folder, meta, arm + "-responses.jsonl")
    responses = rows(path)
    require(
        len(responses) == len(questions) and {r["question_id"] for r in responses} == questions.keys(),
        "Wrong or incomplete roster",
    )
    [name] = {r["run_id"] for r in responses}
    require(Path(name).name == name and name not in ("..", "."), "Invalid generation path")
    home = (ROOT / "runs" / name) if original else (folder / name)
    inputs = [manifest, path]
    if original:
        ref = home / "manifest.json"
        require(sha(ref) == meta["inputs_sha256"][str(ref.relative_to(ROOT))], "Wrong baseline")
        meta = read(ref)
        inputs.append(ref)
    else:
        require(name == folder.name + "-" + arm, "Wrong agent arm")
    data = []
    for row in responses:
        q = questions[row["question_id"]]
        require(
            row["stage"] == arm.split("_")[1]
            and row["model"] == ("qwen4" if arm.startswith("open") else "astra"),
            "Wrong system",
        )
        require(row["trace"] == "traces/" + q["question_id"] + ".jsonl", "Wrong trace name")
        tr = (
            traces.checked(home, meta, row["trace"])
            if original
            else traces.checked(folder, meta, name + "/" + row["trace"])
        )
        inputs.append(tr)
        data.append(observe(q, row, rows(tr)))
    return inputs, data


def measure(folder, arm, baseline=None):
    questions = cohort.working()
    scope = "work"
    inputs, data = collect(folder, arm, questions, scope)
    params = {"source": folder.name, "arm": arm, "scope": scope}
    if baseline:
        old_files, old = collect(baseline, arm, questions, scope)
        inputs.extend(old_files)
        params["baseline"] = baseline.name
    inputs.extend(
        [
            Path(__file__),
            Path(cohort.__file__),
            Path(stats.__file__),
            Path(traces.__file__),
            METHOD,
            cohort.DEV,
            traces.FROZEN,
        ]
    )
    with run("refine-observed", inputs, params) as output:
        write_rows(output / "observations.jsonl", data)
        all_cases = summary(data)
        groups = {
            field: {
                v: summary([r for r in data if r[field] == v]) for v in sorted({r[field] for r in data})
            }
            for field in ("family_id", "audience")
        }
        write(output / "summary.json", {"overall": all_cases, **groups})
        if baseline:
            write(output / "paired.json", compare(old, data))
        print(all_cases)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("arm", choices=traces.ARMS)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    measure(args.folder, args.arm, args.baseline)
