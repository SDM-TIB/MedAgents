"""Exercise the fixed evaluator on fictional answer, reference and image triples.

Freeze before sending any request. A single reservation covers this fixture
edition, even if it is frozen more than once. Offline replay verifies the
request journal and recomputes all outcome and localization counts.

Score records are observed by schema: P5 v1 records (with strict and evidence) keep the original
counts that paper/diagnostics.py recomputes for the recorded locker-tables-v1 panel; P5 v2 records
(protocols/P5-v2.md, with correct) are counted for decision, criteria, content and correct only.
"""

from __future__ import annotations

import argparse
import os
import zlib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import PIL
from PIL import features

from eval import core, score
from eval.core import ROOT, SEED, read, require, sha, write
from eval.parallel import Pool, protect_segment, settings
from eval.transport import registration
from infra import p5_cases, record

PROVIDER = "gemma-openrouter"
VERSION = "locker-tables-v1"
# Ceiling of the recorded P5 v1 panel: 48 answers x 4 tasks, 16 abstentions, at most 2 additional
# attempts. It is retained unchanged because the registered design binds it. P5 v2 (protocols/P5-v2.md)
# calls only content and audience per answer (112 calls), which stays within this ceiling.
LIMIT = 210
FIXTURES = ("sheet-1.png", "sheet-2.png", "pages.tsv", "cases.jsonl")
OUTPUTS = (*FIXTURES, "raw.jsonl", "scores.jsonl", "scores.tsv", "summary.json")
SCOPE = (
    "Exploratory synthetic controls after the development finding. Eight records repeated across eight "
    "conditions on two artificial pages. Run score.evaluate with displayed answers and live atomization. "
    "No benchmark loader, patient material, study questions, selection or regrading. Audience judgments have "
    "no synthetic truth label. Retain the full denominators. Missing verdicts earn no agreement. "
    "A cell hit requires a matching per-claim verdict and coverage of the value cell center. This tests "
    "location only. Count hits that extend to another row or column separately. Binary agreement can "
    "mask other errors. Report per-criterion and per-claim verdicts. Treat uncertain or unreadable "
    "verdicts and incomplete claim assignments as unobserved, retaining the original denominators. "
    "Report interruptions and missing results. Never repeat or replace this panel. No independence "
    "or clinical interpretation."
)


def indicator(counts, field, actual, expected):
    counts[field + "_n"] += 1
    counts[field + "_observed"] += actual is not None
    counts[field + "_agrees"] += actual is expected
    counts[field + "_yes"] += actual is True


def contains(box, x, y):
    x0, y0, x1, y1 = box
    return x0 <= x < x1 and y0 <= y < y1


def check_regions(counts, truth, result):
    """Match one atom to one expected claim. Never remap an unlinked proposition."""
    atoms = (result or {}).get("atoms", [])
    complete = len(atoms) == len(truth)
    for i, wanted in enumerate(truth, 1):
        column = ("capacity", "floor", "color")[i - 1]
        counts["claims"] += 1
        check_location = wanted["verdict"] != "unsupported"
        counts["locations"] += check_location
        counts[column + "_locations"] += check_location
        linked = [a for a in atoms if a["claim_id"] == f"C{i}"]
        if len(linked) != 1 or linked[0]["verdict"] not in {"supported", "contradicted", "unsupported"}:
            complete = False
            continue
        counts["single_atom_verdicts"] += 1
        atom = linked[0]
        if atom["verdict"] != wanted["verdict"]:
            continue
        counts["verdict_agrees"] += 1
        if not check_location:
            continue
        x, y = wanted["center"]
        boxes = [r["box"] for r in atom["regions"] if r["page_id"] == wanted["page"]]
        counts["locations_with_matching_verdict"] += 1
        hits = [b for b in boxes if contains(b, x, y)]
        counts["center_hit"] += bool(hits)
        counts[column + "_center_hit"] += bool(hits)
        counts["hit_extends_to_another_row"] += any(
            contains(b, x, other) for b in hits for other in p5_cases.Y if y != other
        )
        counts["hit_extends_to_another_column"] += any(
            contains(b, other, y) for b in hits for other in p5_cases.X if x != other
        )
    return complete


def check_criteria(counts, truth, result):
    observed = {r["id"]: r["verdict"] for r in (result or {}).get("criteria", [])}
    for key, expected in truth.items():
        counts["criteria"] += 1
        verdict = observed.get(key)
        counts["criteria_observed"] += verdict in {"met", "missing", "wrong"}
        counts["criteria_agree"] += verdict == expected
        counts["criterion_" + key + "_agrees"] += verdict == expected
    return counts["criteria_observed"] == len(truth)


def schema(row):
    """P5 v1 records carry strict; P5 v2 records (protocols/P5-v2.md) carry correct instead."""
    if "strict" in row:
        return "v1"
    require("correct" in row, "Unknown score record")
    return "v2"


def observe(case, row):
    """Treat a missing rejection as unknown even when the scoring rule fails closed."""
    require(case["question"]["question_id"] == row["question_id"], "Wrong control pairing")
    return observe_v1(case, row) if schema(row) == "v1" else observe_v2(case, row)


def observe_v2(case, row):
    """P5 v2: decision, content (every criterion met) and correct. No evidence or region layer exists.

    Expectations follow protocols/P5-v2.md from the case truth alone. An answered answerable fixture
    has a correct decision, so correct equals content: every reference criterion met. The false_extra
    condition therefore passes content and correct in v2, because the no_factual_error flag that
    caught the added false statement was removed; this is the documented consequence of P5 v2.
    A gap is correct exactly when the abstention is genuine.
    """
    truth = case["expected"]
    counts = Counter(n=1)
    counts["any_judge_error"] += bool(row["judge_errors"])
    counts["call_limit"] += "call_limit" in row["judge_errors"].values()
    valid = not ({"content", "abstention"} & row["judge_errors"].keys())
    if "genuine" in truth:
        expected = truth["genuine"]
        outcome = (row.get("abstention_result") or {}).get("genuine")
        indicator(counts, "genuine", outcome, truth["genuine"])
        valid = valid and outcome is not None
        components_agree = counts["genuine_agrees"]
    else:
        expected = all(verdict == "met" for verdict in truth["criteria"].values())
        criteria_ok = check_criteria(counts, truth["criteria"], row["content_result"])
        valid = valid and criteria_ok
        indicator(counts, "content", row["content_pass"] if criteria_ok else None, expected)
        components_agree = counts["criteria_agree"] == counts["criteria"] and counts["content_agrees"]
    counts["expected_pass"] += expected
    counts["pipeline_pass"] += row["correct"]
    indicator(counts, "correct", row["correct"] if valid else None, expected)
    counts["all_decisions_agree"] += bool(components_agree and counts["correct_agrees"])
    return counts


def observe_v1(case, row):
    """P5 v1 records of the recorded locker-tables-v1 panel, unchanged for paper/diagnostics.py."""
    truth = case["expected"]
    counts = Counter(n=1)
    counts["expected_pass"] += truth["strict"]
    counts["pipeline_pass"] += row["strict"]
    counts["any_judge_error"] += bool(row["judge_errors"])
    counts["call_limit"] += "call_limit" in row["judge_errors"].values()
    valid = not ({"atomize", "evidence", "content", "abstention"} & row["judge_errors"].keys())
    if "genuine" in truth:
        outcome = (row["abstention_result"] or {}).get("genuine")
        indicator(counts, "genuine", outcome, truth["genuine"])
        valid = valid and outcome is not None
        components_agree = counts["genuine_agrees"]
    else:
        content = row["content_result"]
        criteria_ok = check_criteria(counts, truth["criteria"], content)
        links_ok = check_regions(counts, truth["atoms"], row["evidence_result"])
        valid = valid and criteria_ok and links_ok
        indicator(counts, "flag", (content or {}).get("no_factual_error"), truth["flag"])
        indicator(counts, "content", row["content_pass"] if criteria_ok else None, truth["content"])
        indicator(counts, "evidence", row["evidence_pass"] if links_ok else None, truth["evidence"])
        counts["faithful_atoms"] += (content or {}).get("faithful_atoms") is True
        counts["claims_linked"] += row.get("claims_linked") is True
        counts["all_met_flag_false"] += bool(
            content
            and not content["no_factual_error"]
            and all(c["verdict"] == "met" for c in content["criteria"])
        )
        components_agree = (
            counts["criteria_agree"] == counts["criteria"]
            and counts["verdict_agrees"] == counts["claims"]
            and counts["faithful_atoms"]
            and counts["claims_linked"]
            and counts["flag_agrees"]
            and counts["content_agrees"]
            and counts["evidence_agrees"]
        )
    indicator(counts, "strict", row["strict"] if valid else None, truth["strict"])
    counts["all_decisions_agree"] += bool(components_agree and counts["strict_agrees"])
    return counts


def summarize(cases, results):
    counts = {kind: Counter() for kind in (*p5_cases.KINDS, "all")}
    require(len({c["question"]["question_id"] for c in cases}) == len(cases), "Duplicate fixture")
    require(len({schema(row) for row in results}) <= 1, "Mixed P5 v1 and v2 score records")
    for case, row in zip(cases, results, strict=True):
        observed = observe(case, row)
        counts[case["kind"]].update(observed)
        counts["all"].update(observed)
    require(all(counts[k]["n"] == len(p5_cases.RECORDS) for k in p5_cases.KINDS), "Incomplete controls")
    return counts


def files():
    return [Path(__file__), Path(p5_cases.__file__), ROOT / "protocols/P5.sha256", *core.program_files()]


def design(folder):
    cases, pages = p5_cases.materialize(folder)
    for name in pages.catalogue:
        pages.load(name)
    return {
        "version": VERSION,
        "scope": SCOPE,
        "seed": SEED,
        "rendering": {
            "pillow": PIL.__version__,
            "freetype": features.version("freetype2"),
            "zlib": zlib.ZLIB_RUNTIME_VERSION,
        },
        "params": {
            "selection": False,
            "synthetic": True,
            "n": len(cases),
            "max_calls": LIMIT,
            "judge": core.CONFIG,
            **registration(PROVIDER),
            **settings(PROVIDER, 2, LIMIT, live=False),
        },
        "fixtures": {k: sha(folder / k) for k in FIXTURES},
        "software": {
            "runner": sha(Path(__file__)),
            "cases": sha(Path(p5_cases.__file__)),
            **{str(p.relative_to(ROOT)): sha(p) for p in files()[2:]},
        },
    }


def freeze():
    with record.run(
        "fixture-design", files(), {"version": VERSION, "synthetic": True, "selection": False}
    ) as folder:
        write(folder / "design.json", design(folder))
    return folder


def prior(folder, tag, outputs):
    path = (ROOT / folder).resolve(strict=True)
    require(path.parent == ROOT / "runs" and f"-{tag}-" in path.name, "Wrong fixture run")
    meta = read(path / "manifest.json")
    require(meta["run_id"] == path.name and meta["abort"] is None, "Incomplete fixture run")
    for name in outputs:
        f = path / name
        require(f.resolve() == f and sha(f) == meta["outputs_sha256"][name], "Changed fixture artifact")
    return path, meta


def reserve(root, plan_sha, run_id):
    destination = root / "build" / "synthetic-reservations"
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = destination / f"{VERSION}.json"
    write(marker, {"plan_sha256": plan_sha, "run_id": run_id})
    return marker


@protect_segment
def measure(plan, *, live=False, replay=None):
    require(live != (replay is not None), "Choose live or replay")
    plan, _ = prior(plan, "fixture-design", (*FIXTURES, "design.json"))
    with TemporaryDirectory(dir=ROOT / "build") as tmp:
        spec = design(Path(tmp))
    require(read(plan / "design.json") == spec, "Different study code or fixture")
    checksum = sha(plan / "manifest.json")
    params = {**spec["params"], "design_sha256": checksum}
    inputs = [*files(), plan / "manifest.json", plan / "design.json"]
    previous = None
    if live:
        require(not core.git("status", "--porcelain"), "Uncommitted changes")
        core.git("ls-files", "--error-unmatch", "--", str(Path(__file__)), str(Path(p5_cases.__file__)))
        require(
            not (ROOT / "build/synthetic-reservations" / f"{VERSION}.json").exists(),
            "Panel already reserved",
        )
        require(settings(PROVIDER, 2, LIMIT, live=True).items() <= params.items(), "Different live route")
    else:
        previous, meta = prior(replay, "fixture-panel", OUTPUTS)
        require(meta["parameters"] == params, "Different live registration")
        inputs.extend((previous / "manifest.json", previous / "raw.jsonl"))
    with record.run("fixture-panel" if live else "fixture-replay", inputs, params, seed=SEED) as folder:
        cases, pages = p5_cases.materialize(folder)
        require(all(sha(folder / f) == spec["fixtures"][f] for f in FIXTURES), "Changed task")
        if live:
            marker = reserve(ROOT, checksum, folder.name)
            write(folder / "reservation.json", {"sha256": sha(marker), **read(marker)})

        def evaluate(i, client):
            case = cases[i]
            return score.evaluate(case["question"], case["response"], pages, client)

        results, provenance = Pool(folder, params, len(cases), previous, not live).run(evaluate)
        score.save_scores(folder, results)
        write(
            folder / "summary.json",
            {
                "version": VERSION,
                "scope": SCOPE,
                "synthetic": True,
                **provenance,
                "groups": summarize(cases, results),
            },
        )
        if previous:
            for name in OUTPUTS:
                require(sha(folder / name) == sha(previous / name), "Changed fixture replay")
    return folder


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    modes.add_parser("freeze")
    run = modes.add_parser("check")
    run.add_argument("--plan", type=Path, required=True)
    choice = run.add_mutually_exclusive_group(required=True)
    choice.add_argument("--live", action="store_true")
    choice.add_argument("--replay", type=Path)
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        measure(args.plan, live=args.live, replay=args.replay)


if __name__ == "__main__":
    main()
