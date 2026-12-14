"""Trace selected development questions from first search through image delivery and citation."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from eval.core import loads, read, require, rows, write_rows
from infra.record import ROOT, run, sha, write
from infra.refine.cohort import DEV, DEV_HASH, PLAN, working

LINEAGE = ROOT / "build/paper/development-4/provenance.json"
LINEAGE_HASH = "fd856e4421ada135e0547b8af6d563360e357e729504d45a0f57543270ad1acb"
FROZEN = ROOT / "retrieval/FROZEN.yaml"
PAGES = ROOT / "corpus/pages.tsv"
ARMS = ("astra_s2", "astra_s3", "open_s2", "open_s3")
ID = re.compile(rb'"question_id"\s*:\s*"([a-f0-9]{20})"')


def subset(path, ids):
    """Do not unpack answers or evaluations for the other families."""
    allowed = {i.encode() for i in ids}
    result = {}
    with path.open("rb") as stream:
        for line in stream:
            match = ID.search(line)
            require(match is not None, "Missing identifier")
            if match[1] not in allowed:
                continue
            row = loads(line)
            i = row["question_id"]
            require(i in ids and i not in result, "Invalid selected row")
            result[i] = row
    require(result.keys() == set(ids), "Incomplete selected arm")
    return result


def checked(folder, meta, name):
    file = folder / name
    require(sha(file) == meta["outputs_sha256"][name], "Changed output")
    return file


def original(arm, ids):
    require(arm in ARMS and sha(LINEAGE) == LINEAGE_HASH, "Unknown development publication")
    lineage = read(LINEAGE)
    sid = lineage["panels"]["dev"]["arms"][arm]
    description = lineage["runs"][sid]
    gen = description["generation"]
    source = ROOT / "runs" / gen["run_id"]
    review = ROOT / "runs" / sid
    for folder, record in ((source, gen), (review, description)):
        require(sha(folder / "manifest.json") == record["manifest_sha256"], "Changed original manifest")
    manifest = read(source / "manifest.json")
    scores = read(review / "manifest.json")
    require(manifest["state"] == "completed" and not scores["abort"], "Interrupted original")
    require(manifest["retrieval"]["frozen_sha256"] == sha(FROZEN), "Search drift")
    require(
        manifest["benchmark"]["sha256"] == DEV_HASH and scores["parameters"]["split"] == "dev",
        "Wrong original split",
    )
    require(scores["inputs_sha256"]["benchmark/dev.jsonl"] == DEV_HASH, "Wrong scoring input")
    require(scores["inputs_sha256"]["corpus/pages.tsv"] == sha(PAGES), "Catalogue drift")
    responses = checked(source, manifest, "responses.jsonl")
    require(scores["inputs_sha256"][str(responses.relative_to(ROOT))] == sha(responses), "Wrong pairing")
    records = subset(responses, ids)
    judgments = subset(checked(review, scores, "scores.jsonl"), ids)
    traces = {i: checked(source, manifest, f"traces/{i}.jsonl") for i in ids}
    return source, review, records, judgments, traces


def searches(trace):
    return [
        e
        for e in trace
        if e["type"] == "tool_result"
        and e["name"] == "search_corpus"
        and e["status"] == "ok"
        and e.get("page_ids")
    ]


def delivered(trace):
    return {
        image["page_id"]
        for e in trace
        if e["type"] in ("tool_result", "prompt")
        for image in e.get("images", [])
        if image.get("page_id")
    }


def diagnose(q, response, score, trace):
    """Question counts overlap. A reference page is not the only possibly valid support."""
    gt = {e["page_id"] for e in q["evidence"]}
    hits = searches(trace)
    first = set(hits[0]["page_ids"]) if hits else set()
    any_hit = {p for e in hits for p in e["page_ids"]}
    images = delivered(trace)
    cited = {p for claim in response["claims"] for p in claim["pages"]}
    audit = score.get("evidence_result") or {}
    content = score.get("content_result") or {}
    verdicts = [x["verdict"] for x in audit.get("atoms", [])]
    supported = bool(verdicts) and set(verdicts) == {"supported"}
    unused = any(audit.get("unused_citations", {}).values())
    return {
        "question_id": q["question_id"],
        "answerable": q["answerable"],
        "audience": q["audience"],
        "family_id": q["family_id"],
        "searches": len(hits),
        "starts_verbatim": bool(hits) and hits[0]["query"] == q["question"],
        "first_complete": bool(gt) and gt <= first,
        "ever_complete": bool(gt) and gt <= any_hit,
        "reference_images_delivered": bool(gt) and gt <= images,
        "reference_seen_but_missing": bool(gt) and gt <= images and not gt <= cited,
        "reference_cited": bool(gt) and gt <= cited,
        "reference_exact": bool(gt) and gt == cited and all(c["pages"] for c in response["claims"]),
        "extra": bool(cited - gt),
        "cited_without_image": bool(cited - images),
        "claims": len(response["claims"]),
        "citation_count": sum(len(c["pages"]) for c in response["claims"]),
        "all_criteria_met": bool(content) and all(c["verdict"] == "met" for c in content["criteria"]),
        "positive_factual_flag": content.get("no_factual_error") is True,
        "all_atoms_supported": supported,
        "unused_only": supported and unused,
        "unused": unused,
        "atoms": len(verdicts),
        "supported_atoms": verdicts.count("supported"),
        "judge_error": bool(score["judge_errors"]),
        "decision": score["decision"],
        "strict": score["strict"],
        "content": score["content_pass"] is True,
        "evidence": score["evidence_pass"] is True,
        "audience_pass": score["audience_pass"] is True,
    }


def counts(data):
    return dict(
        sum(
            (
                Counter({k: int(v) for k, v in row.items() if isinstance(v, int)})
                for row in data
                if row["answerable"]
            ),
            Counter(),
        )
    )


def audit():
    questions = working()
    arms = {arm: original(arm, questions) for arm in ARMS}
    inputs = [DEV, PLAN, LINEAGE, FROZEN, PAGES, Path(__file__), Path(__file__).with_name("cohort.py")]
    for gen, review, _, _, _ in arms.values():
        inputs.extend((gen / "manifest.json", review / "manifest.json"))
    with run("refine-traces", inputs, {"scope": "work", "arms": list(ARMS)}) as folder:
        summary = {}
        for arm, (_, _, rs, judgments, paths) in arms.items():
            items = [diagnose(q, rs[i], judgments[i], rows(paths[i])) for i, q in questions.items()]
            write_rows(folder / f"{arm}.jsonl", items)
            write_rows(folder / f"{arm}-responses.jsonl", [rs[i] for i in questions])
            summary[arm] = counts(items)
            print(arm, summary[arm])
        write(folder / "summary.json", summary)


if __name__ == "__main__":
    audit()
