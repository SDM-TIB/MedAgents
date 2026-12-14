"""Check the registered page indicators against the saved answer and tool traces.

Run offline after phase closure. The independent statistics check starts at the
indicator rows. This check ends there. It reconstructs page access from the
trace, reuses the registered P5 status classifier and never calls a judge.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

from eval import decision
from eval.core import ROOT, read, require, sha
from infra import citation_check, record
from infra.study_design import LOCK, location
from paper import citation_audit
from retrieval.records import lock_hashes, rows, verify


def exposed_pages(events, response, catalogue):
    """Match the harness rule: search hits and explicitly read pages count.

    Adjacent page identifiers in navigation hints do not count as reads.
    This is tool-boundary exposure, not a claim that a model read the text.
    """
    exposed = set()
    final = 0
    for event in events:
        require(
            all(event[key] == response[key] for key in ("run_id", "question_id")),
            "Trace belongs to another response",
        )
        kind = (event["source"], event["type"])
        if kind == ("loop", "final"):
            final += 1
            require(
                all(event[key] == response[key] for key in ("status", "claims")),
                "Different final answer in trace",
            )
        if kind != ("tools", "tool_result") or event["status"] != "ok":
            continue
        require(not final, "Tool result after final answer")
        if event["name"] == "search_corpus":
            exposed.update(event["page_ids"])
        elif event["name"] == "read_page":
            page = event["page_id"]
            require(page in catalogue and event["image_sha256"] == catalogue[page], "Wrong page image")
            exposed.add(page)
    require(final == 1 and exposed <= catalogue.keys(), "Incomplete trace or unknown result")
    return exposed


def reconstruct(response, status, targets, catalogue, exposed):
    """Walk every citation. An uncited claim blocks exact agreement even if another claim covers all pages."""
    require(targets and targets <= catalogue.keys(), "Missing or unknown reference")
    obtained = Counter()
    complete = status == "answered" and bool(response["claims"])
    bad = False
    if status == "answered":
        for claim in response["claims"]:
            if not claim["pages"]:
                complete = False
            for page in claim["pages"]:
                if page in catalogue and page in exposed:
                    obtained[page] += 1
                else:
                    bad = True
    images = {catalogue[page] for page in obtained}
    missing = sum(obtained[page] == 0 for page in targets)
    extra = any(page not in targets for page in obtained)
    return {
        "any_page": missing < len(targets),
        "all_pages": missing == 0,
        "all_images": all(catalogue[page] in images for page in targets),
        "invalid": bad,
        "extra": extra,
        "cited": bool(obtained),
        "exact": complete and missing == 0 and not extra and not bad,
    }


def by_question(path):
    data = {}
    for entry in rows(path):
        qid = entry["question_id"]
        require(qid not in data, "Duplicate question")
        data[qid] = entry
    return data


def check_arm(score, response, reported, targets, catalogue):
    answers = by_question(response)
    scores = by_question(score)
    require(answers.keys() == scores.keys(), "Incomplete pairing")
    eligible = {qid for qid, row in scores.items() if row["answerable"]}
    require(eligible == reported.keys() == (answers.keys() & targets.keys()), "Wrong denominator")
    meta = read(response.parent / "manifest.json")
    require(meta["run_id"] == response.parent.name and meta["state"] == "completed", "Unfinished arm")
    verify(response, meta["outputs_sha256"][response.name])
    counts = Counter()
    for qid, row in scores.items():
        answer = answers[qid]
        status = decision.classify(answer)
        require(
            status == row["status"] and answer["run_id"] == meta["run_id"], "Wrong answer status or run"
        )
        trace = response.parent / answer["trace"]
        require(trace.parent == response.parent / "traces" and trace.resolve() == trace, "Indirect trace")
        verify(trace, meta["outputs_sha256"][answer["trace"]])
        exposed = exposed_pages(rows(trace), answer, catalogue)
        cited = {page for claim in answer["claims"] for page in claim["pages"]}
        require(cited - exposed == set(answer.get("pages_unseen") or []), "Inconsistent unseen citations")
        if qid not in eligible:
            continue
        counts[status] += 1
        expected = reconstruct(answer, status, targets[qid], catalogue, exposed)
        expected.update({key: row[key] for key in citation_check.IDENTITY})
        require(expected == reported[qid], "Indicator differs from raw source")
    return {"traces": len(answers), "rows": len(reported), "answerable_status": dict(counts)}


def read_targets(phase, reference, catalogue):
    """Read only the locked reference source for this phase."""
    evidence = (
        citation_audit.table(reference)
        if phase == "test"
        else (dict(item, question_id=q["question_id"]) for q in rows(reference) for item in q["evidence"])
    )
    targets = defaultdict(set)
    for item in evidence:
        page = item["page_id"]
        require(page in catalogue and catalogue[page] == item["image_sha256"], "Wrong reference image")
        targets[item["question_id"]].add(page)
    return dict(targets)


def inspect(audit):
    folder = (ROOT / audit).resolve(strict=True)
    require(folder.parent == ROOT / "runs", "Expected a private citation audit")
    findings = citation_check.Findings()
    bound = citation_check.check_binding(folder, None, None, findings)
    require(bound is not None and not findings.items, "Invalid citation audit binding")
    manifest, plan = bound
    phase = manifest["parameters"]["phase"]
    inputs = manifest["inputs_sha256"]
    (design,) = [
        ROOT / Path(p).parent for p in inputs if p.endswith("/plan.json") and "-citation-design-" in p
    ]
    sources = citation_audit.completed(phase, citation_audit.registered(design))
    require(sources.keys() == set(plan["arms"]), "Unmatched audit arms")

    def bound_input(path):
        require(path.resolve() == path, "Indirect input")
        verify(path, inputs[path.relative_to(ROOT).as_posix()])
        return path

    lock = bound_input(ROOT / LOCK)
    require(sha(lock) == plan["benchmark"], "Different benchmark")
    hashes = lock_hashes(lock)
    catalogue_path = bound_input(ROOT / citation_audit.CATALOGUE)
    reference = bound_input(ROOT / ("benchmark/dev.jsonl" if phase == "dev" else "benchmark/evidence.tsv"))
    for source in (catalogue_path, reference):
        verify(source, hashes[source.relative_to(ROOT).as_posix()])
    files = [
        Path(__file__),
        Path(citation_check.__file__),
        Path(decision.__file__),
        Path(citation_audit.__file__),
        folder / "manifest.json",
        bound_input(location(phase) / "complete.json"),
        lock,
        catalogue_path,
        reference,
    ]
    for arm, (score, response) in sources.items():
        files.extend(
            (
                bound_input(score),
                bound_input(response),
                response.parent / "manifest.json",
                folder / f"{arm}.jsonl",
            )
        )
    with record.run("citation-sources", files, {"phase": phase, "selection": False}) as out:
        pages = list(citation_audit.table(catalogue_path))
        catalogue = {p["page_id"]: p["image_sha256"] for p in pages}
        require(len(catalogue) == len(pages), "Duplicate page")
        targets = read_targets(phase, reference, catalogue)
        results = {}
        for arm, (score, response) in sources.items():
            reported = citation_check.read_rows(folder / f"{arm}.jsonl", arm, findings)
            require(reported is not None and not findings.items, "Invalid recorded rows")
            results[arm] = check_arm(score, response, reported, targets, catalogue)
        record.write(
            out / "audit.json", {"phase": phase, "arms": results, "metrics": citation_check.METRICS}
        )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    inspect(parser.parse_args().audit)
