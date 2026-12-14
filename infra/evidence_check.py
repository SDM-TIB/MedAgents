"""Verify a private results edition down to its original files, without new model calls.

The saved judgments remain unchanged. Each link is an accounting check.
Matching a rectangle to a cited page cannot establish that its contents are true.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from infra import record, source_lineage
from infra.p5_level_check import projected
from infra.source_lineage import indexed, tsv
from paper import build
from paper.provenance import CHAIN
from paper.spec import NAME
from retrieval.records import ROOT, digest, encode, read, require, rows

RANK_TABLES = frozenset(("p2_dev_retrieval", "p2_dev_figure_text", "p2_dev_concepts"))
IDENTITY = ("page_id", "doc_id", "image_sha256", "source_sha256", "page_num", "printed_page")
LINK = ("run_id", "question_id", "claim_id", "atom_id", "verdict", "cited_pages")


def source_rows(root, name, reference):
    """Join the answers originally presented to the judge and the archived scores by question."""
    generator = reference["generation"]["run_id"]
    require(NAME.fullmatch(name) and NAME.fullmatch(generator), "Unexpected run identifier")
    folder = root / "runs" / name
    response = Path("runs") / generator / "responses.jsonl"
    score = folder / "scores.jsonl"
    for path in (folder / "manifest.json", score, root / response):
        require(path.resolve() == path and path.is_file(), "Missing or redirected run artifact")
    require(digest(folder / "manifest.json") == reference["manifest_sha256"], "Changed score manifest")
    meta = read(folder / "manifest.json")
    require(meta["abort"] is None and meta["run_id"] == name, "Incomplete or different score run")
    for catalog in (source_lineage.DOCUMENTS, source_lineage.PAGES):
        require(digest(root / catalog) == meta["inputs_sha256"][catalog], "Different page catalogue")
    require(
        str(response) == meta["parameters"]["responses"]
        and digest(root / response) == meta["inputs_sha256"][str(response)],
        "Changed answer file",
    )
    require(
        digest(score)
        == meta["outputs_sha256"]["scores.jsonl"]
        == reference["files_sha256"]["scores.jsonl"],
        "Changed score file",
    )
    answers = indexed(rows(root / response), "question_id")
    scores = indexed(rows(score), "question_id")
    require(answers.keys() == scores.keys(), "Different assignment sets")
    for qid, row in scores.items():
        yield qid, answers[qid], row


def check_atom(atom, claims, pages):
    """Check that the pages assessed for an atom are exactly those of its own claim."""
    cid = atom["claim_id"]
    require(atom["atom_id"].startswith(cid + "."), "Atom under a different claim")
    if cid == "U":
        require(not atom["pages"], "An unlinked proposition inherited a citation")
    else:
        require(cid in claims and claims[cid] == atom["pages"], "Different citations on the original claim")
    require(
        sorted(atom["missing_pages"]) == sorted(pid for pid in atom["pages"] if pid not in pages),
        "Wrong list of unknown pages",
    )
    require(
        bool(atom["regions"]) == (atom["verdict"] in {"supported", "contradicted"}),
        "Missing or unexpected rectangle",
    )


def location(region, citations, pages):
    """Resolve the region through the independent catalogue before projecting its pixel coordinates."""
    pid = region["page_id"]
    require(pid in pages and pid in citations, "Region outside the claim's citations")
    page = pages[pid]
    for key in (*IDENTITY, "source_page_num", "width_px", "height_px"):
        value = region[key]
        require(page[key] == ("" if value is None else str(value)), f"Invalid region {key}")
    projected(region)
    require(all(type(n) is int for n in region["box"]), "Noninteger pixel position")
    return (*[page[k] for k in IDENTITY], encode(region["box"]))


def join_question(name, qid, answer, score, pages, counts):
    """Return one expected row per region, retaining one blank location for every other atom."""
    counts["assignments"] += 1
    if not score.get("evidence_result"):
        return
    counts["with_evidence_result"] += 1
    claims = {f"C{i}": c["pages"] for i, c in enumerate(answer["claims"], start=1)}
    original = indexed(score["atoms"], "atom_id")
    judged = indexed(score["evidence_result"]["atoms"], "atom_id")
    require(original.keys() == judged.keys(), "Different atom identifiers")
    for aid, atom in judged.items():
        require(all(atom[k] == v for k, v in original[aid].items()), "Atom changed during assessment")
        check_atom(atom, claims, pages)
        counts["assessed_atoms"] += 1
        counts["unlinked_atoms"] += atom["claim_id"] == "U"
        head = (name, qid, atom["claim_id"], aid, atom["verdict"], " ".join(atom["pages"]))
        if not atom["regions"]:
            counts["without_region"] += 1
            yield head + ("",) * (len(IDENTITY) + 1)
        for region in atom["regions"]:
            counts["regions"] += 1
            counts["different_source_position"] += region["source_page_num"] != region["page_num"]
            yield head + location(region, atom["pages"], pages)


def check_chain(root, folder, meta, pages):
    """Compare multisets to detect both missing and repeated rows, including identical boxes."""
    chain = folder / CHAIN
    require(
        not chain.is_symlink() and chain.is_file() and digest(chain) == meta["outputs_sha256"][CHAIN],
        "Need the original private evidence chain",
    )
    printed = Counter(tuple(row[k] for k in (*LINK, *IDENTITY, "box")) for row in tsv(chain))
    expected, counts = Counter(), Counter()
    for name, reference in meta["runs"].items():
        if reference["kind"] == "score":
            counts["score_runs"] += 1
            for qid, answer, score in source_rows(root, name, reference):
                expected.update(join_question(name, qid, answer, score, pages, counts))
    require(counts["score_runs"] and expected == printed, "Printed chain differs from the original records")
    counts["chain_rows"] = printed.total()
    return dict(counts)


def trace_row(task):
    """Use the same interface as the command line. Discard all IDs and text after verification."""
    folder, table, row, cells = task
    counts = Counter(rows=1)
    inspected = False
    for cell in cells:
        column = cell["column"]
        lines = build.trace(folder, table, row, column)
        require(
            lines[0].endswith(": " + cell["text"]) and any(x.startswith("source: ") for x in lines),
            "Cannot trace a sourced cell",
        )
        counts["sourced_cells"] += 1
        if not cell["questions"] and table not in RANK_TABLES:
            counts["source_only"] += 1
            continue
        denominators = [int(x.split()[1]) for x in lines if x.startswith("questions: ")]
        ids = [x.split("\t")[0].strip() for x in lines if x.startswith("  ") and "\t" in x]
        require(
            ids and denominators == [len(ids)] and len(set(ids)) == len(ids), "Invalid cell denominator"
        )
        counts["cells_with_contributions"] += 1
        if not inspected:
            detail = build.trace(folder, table, row, column, ids[0])
            marker = "target ranks " if table in RANK_TABLES else "evidence chain of "
            require(any(marker in x for x in detail), "Missing individual contribution")
            counts["rows_with_sample"] += 1
            inspected = True
    return counts


def check_cells(folder, tables, workers):
    tasks = []
    for name, table in tables.items():
        groups = {}
        for cell in table["cells"]:
            groups.setdefault(cell["row"], []).append(cell)
        tasks.extend((folder, name, key, values) for key, values in groups.items())
    counts = Counter(tables=len(tables))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(trace_row, tasks):
            counts.update(result)
    require(counts["sourced_cells"] > 0, "No sourced cells")
    return dict(counts)


def audit(folder: Path, spec: Path, workers: int):
    """Use only the original, trusted private build. The release intentionally lacks the chain."""
    require(1 <= workers <= 8, "Choose one to eight local workers")
    folder = folder.resolve(strict=True)
    require(folder.is_relative_to(ROOT / "build"), "Use a private build directory")
    spec = spec.resolve(strict=True)
    require(spec.is_relative_to(ROOT) and spec.suffix == ".json", "Expected a local study specification")
    require(build.git_state().get("dirty") is False, "Use a clean study checkout")
    inputs = [
        spec,
        folder / build.PROVENANCE,
        folder / CHAIN,
        Path(__file__),
        Path(source_lineage.__file__),
    ]
    inputs.extend(ROOT / name for name in source_lineage.INPUTS)
    params = {"workers": workers, "question_sample": "first in each eligible row", "model_calls": 0}
    with record.run("evidence-check", inputs, params) as out:
        checked = build.check(folder, spec)
        require(checked["rebuilt"] and not checked["absent"], "Incomplete local edition")
        meta = read(folder / build.PROVENANCE)
        pages, catalog = source_lineage.verify(ROOT)
        summary = {
            "status": checked["status"],
            "catalogue": catalog,
            "chain": check_chain(ROOT, folder, meta, pages),
            "traces": check_cells(folder, meta["tables"], workers),
        }
        record.write(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables", type=Path, required=True, help="Complete private table directory under build/"
    )
    parser.add_argument(
        "--spec", type=Path, required=True, help="Exact input specification used to build the tables"
    )
    parser.add_argument("--workers", type=int, default=3, help="Local processes for cell tracing")
    args = parser.parse_args()
    print(json.dumps(audit(args.tables, args.spec, args.workers), sort_keys=True))


if __name__ == "__main__":
    main()
