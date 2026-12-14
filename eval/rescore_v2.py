"""Offline P5-v2 re-scoring of existing sealed score and comparison runs (0 model calls).

Removes `evidence_pass`, `strict` and the faulty `no_factual_error` flag, computing
`content_pass = all(criterion.verdict == 'met')` and `correct = decision and (content_pass if answerable else True)`
into new separate versioned run directories under `runs/` without modifying prior runs.
"""

from __future__ import annotations

import argparse
import os
from copy import deepcopy
from pathlib import Path

from eval import ab_skills, core, score, stats

PROTOCOL_V2 = core.ROOT / "protocols/P5-v2.md"


def _root_run(run_name: str) -> str:
    """Follow rescore_from pointers back to the original sealed P5-v1 run."""
    seen: set[str] = set()
    cur = run_name
    while cur not in seen:
        seen.add(cur)
        manifest = core.read(core.ROOT / "runs" / cur / "manifest.json")
        parent = (manifest.get("parameters") or {}).get("rescore_from")
        if not parent:
            return cur
        cur = parent
    return cur


def _disclosed_test_attempts(arms: list[dict], comparisons: list[dict]) -> dict[str, str]:
    """Disclose all earlier recorded test score/compare runs in runs/ for registered IDs."""
    selected_score = {a["id"]: a["run"] for a in arms}
    selected_cmp = {c["id"]: c["run"] for c in comparisons}
    disclosed: dict[str, str] = {}
    for kind, selected in (("score", selected_score), ("compare", selected_cmp)):
        for folder in sorted((core.ROOT / "runs").glob(f"eval-{kind}-*")):
            start_path = folder / "start.json"
            if not start_path.is_file():
                continue
            meta = core.read(start_path)
            params = meta.get("parameters") or {}
            arm = params.get("arm")
            if meta.get("kind") != kind or params.get("split") != "test" or arm not in selected:
                continue
            if folder.name == selected[arm]:
                continue
            if params.get("rescore_protocol") == "P5-v2":
                disclosed[folder.name] = (
                    "Superseded intermediate P5-v2 offline rescore run recorded before clean verified build"
                )
            else:
                disclosed[folder.name] = (
                    "Original sealed P5-v1 run superseded offline by P5-v2 rescore (protocols/P5-v2.md)"
                )
    return disclosed


def _rescore_row(row: dict) -> dict:
    out = deepcopy(row)
    for obsolete in (
        "evidence_pass",
        "evidence_result",
        "strict",
        "atoms",
        "claims_linked",
        "unseen_citations",
    ):
        out.pop(obsolete, None)
    errors = {k: v for k, v in (out.get("judge_errors") or {}).items() if k not in ("atomize", "evidence")}
    out["judge_errors"] = errors
    if out.get("answerable") and out.get("status") == "answered":
        cr = out.get("content_result")
        if isinstance(cr, dict):
            cr = deepcopy(cr)
            cr.pop("no_factual_error", None)
            cr.pop("faithful_atoms", None)
            crits = cr.get("criteria") or []
            passed = bool(crits) and all(c.get("verdict") == "met" for c in crits)
            cr["pass"] = passed
            out["content_result"] = cr
            out["content_pass"] = passed
        else:
            out["content_pass"] = None
        out["correct"] = bool(out["decision"] and out["content_pass"])
    else:
        out["content_pass"] = None
        out["correct"] = bool(out["decision"] and not out["answerable"])
    return out


def _rescore_arm(old_run_name: str) -> str:
    old_dir = core.ROOT / "runs" / old_run_name
    old_manifest = core.read(old_dir / "manifest.json")
    old_summary = core.read(old_dir / "summary.json")
    old_rows = core.rows(old_dir / "scores.jsonl")
    old_audit = core.rows(old_dir / "response_audit.jsonl")

    new_rows = [_rescore_row(r) for r in old_rows]
    params = deepcopy(old_manifest["parameters"])
    params["rescore_from"] = old_run_name
    params["rescore_protocol"] = "P5-v2"

    inputs = [
        Path(__file__),
        PROTOCOL_V2,
        old_dir / "manifest.json",
        old_dir / "scores.jsonl",
    ]
    for rel in sorted(old_manifest["inputs_sha256"]):
        candidate = core.ROOT / rel
        if candidate.is_file():
            inputs.append(candidate)

    with core.run("score", inputs, params) as folder:
        core.write_rows(folder / "response_audit.jsonl", old_audit)
        score.save_scores(folder, new_rows)
        core.write(folder / "inspected_images.json", [])
        summary = stats.summarize(new_rows)
        for keep in (
            "generator",
            "generator_metadata",
            "judge_calls",
            "judge_tasks",
            "judge_assignments",
            "judge_registration",
            "meaning",
        ):
            if keep in old_summary:
                summary[keep] = old_summary[keep]
        summary.update(
            route_sensitivity=stats.route_sensitivity(new_rows, params["judge_provider"]),
            response_audit_entries=len(old_audit),
            human_calibration="pending",
            complete_judgments=not old_audit and not summary["judge_errors"],
        )
        core.write(folder / "summary.json", summary)
        return folder.name


def _rescore_compare(old_cmp_name: str, arm_map: dict[str, str]) -> str:
    old_dir = core.ROOT / "runs" / old_cmp_name
    old_manifest = core.read(old_dir / "manifest.json")
    old_summary = core.read(old_dir / "summary.json")
    params = deepcopy(old_manifest["parameters"])
    base_new = arm_map[params["baseline"]]
    cand_new = arm_map[params["candidate"]]
    params["baseline"] = base_new
    params["candidate"] = cand_new
    params["rescore_from"] = old_cmp_name
    params["rescore_protocol"] = "P5-v2"

    base_dir = core.ROOT / "runs" / base_new
    cand_dir = core.ROOT / "runs" / cand_new
    base_rows = core.rows(base_dir / "scores.jsonl")
    cand_rows = core.rows(cand_dir / "scores.jsonl")
    base_sum = core.read(base_dir / "summary.json")
    cand_sum = core.read(cand_dir / "summary.json")
    pairs = stats.pair_rows(base_rows, cand_rows)

    inputs = [
        Path(__file__),
        PROTOCOL_V2,
        old_dir / "manifest.json",
        base_dir / "manifest.json",
        base_dir / "scores.jsonl",
        cand_dir / "manifest.json",
        cand_dir / "scores.jsonl",
    ]
    if params.get("skills"):
        inputs.append(old_dir / "preferences.jsonl")
    for rel in sorted(old_manifest["inputs_sha256"]):
        candidate = core.ROOT / rel
        if candidate.is_file() and not rel.startswith("runs/"):
            inputs.append(candidate)

    with core.run("compare", inputs, params) as folder:
        summary = stats.comparison(pairs)
        summary["baseline"] = base_new
        summary["candidate"] = cand_new
        source = params.get("judge_provider") or old_manifest["parameters"].get("judge_provider", "gemma-openrouter")
        summary["route_sensitivity"] = stats.paired_route_sensitivity(pairs, source)
        summary["arm_judge_switches"] = old_summary.get("arm_judge_switches", {})
        summary["complete_judgments"] = bool(base_sum["complete_judgments"] and cand_sum["complete_judgments"])
        summary["human_calibration"] = "pending"
        core.write_rows(
            folder / "deltas.jsonl",
            [
                {
                    **{k: x[k] for k in ("question_id", "family_id", "audience", "answerable")},
                    "baseline_route": x["judge_group"],
                    "candidate_route": y["judge_group"],
                    "baseline": x["correct"],
                    "candidate": y["correct"],
                    "delta": int(y["correct"]) - int(x["correct"]),
                }
                for x, y in pairs
            ],
        )
        if params.get("skills"):
            ratings = core.rows(old_dir / "preferences.jsonl")
            core.write_rows(folder / "preferences.jsonl", ratings)
            clean = not (base_sum["response_audit_entries"] or cand_sum["response_audit_entries"])
            summary["skills"] = ab_skills.skill_summary(pairs, ratings, complete=clean)
            summary["preference_route_sensitivity"] = stats.route_sensitivity(
                [r for r in ratings if r["answerable"]], source, field="preference"
            )
            for keep in ("judge_calls", "judge_tasks", "judge_assignments", "judge_registration"):
                if keep in old_summary:
                    summary[keep] = old_summary[keep]
            if any((r.get("reason") or "").startswith("judge_error/") for r in ratings):
                summary["complete_judgments"] = False
        core.write_rows(folder / "raw.jsonl", [])
        core.write(folder / "summary.json", summary)
        return folder.name


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=core.ROOT / "paper/spec.json")
    parser.add_argument("--out-spec", type=Path, default=None)
    args = parser.parse_args(argv)

    spec_path = args.spec if args.spec.is_absolute() else core.ROOT / args.spec
    out_path = (
        spec_path
        if args.out_spec is None
        else (args.out_spec if args.out_spec.is_absolute() else core.ROOT / args.out_spec)
    )
    spec = core.read(spec_path)
    new_spec = deepcopy(spec)
    arm_map: dict[str, str] = {}

    for panel in new_spec["panels"]:
        print(f"=== Panel: {panel['id']} ({panel['split']}) ===")
        for arm in panel["arms"]:
            root_name = _root_run(arm["run"])
            if root_name not in arm_map:
                arm_map[root_name] = _rescore_arm(root_name)
            arm["run"] = arm_map[root_name]
            s = core.read(core.ROOT / "runs" / arm["run"] / "summary.json")
            c = s["correct"]
            ca = s["correct_answerable"]
            cg = s["correct_abstention"]
            print(
                f"  {arm['label']:42s} | correct={s['correct_count']:3d}/{s['n']} ({c['estimate']*100:5.1f}%) "
                f"| ans={ca['estimate']*100:5.1f}% | gaps={cg['count']}/{cg['denominator']}"
            )
        for cmp_entry in panel["comparisons"]:
            root_cmp = _root_run(cmp_entry["run"])
            cmp_entry["run"] = _rescore_compare(root_cmp, arm_map)
            cs = core.read(core.ROOT / "runs" / cmp_entry["run"] / "summary.json")
            d = cs["correct_delta"]
            print(
                f"  CMP {cmp_entry['label']:45s} | delta={d['estimate']*100:+5.1f}pp (+{d['improved']}/-{d['worsened']})"
            )
        if panel["split"] == "test":
            disclosed = _disclosed_test_attempts(panel["arms"], panel["comparisons"])
            if disclosed:
                panel["disclosed_attempts"] = disclosed

    out_path.write_text(core.canonical(new_spec) + "\n", encoding="utf-8")
    print(f"\nUpdated {out_path} with P5-v2 runs.")


if __name__ == "__main__":
    os.umask(0o077)
    main()
