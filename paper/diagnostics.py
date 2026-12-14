"""Bind private diagnostic runs to one aggregate-only study supplement.

The content checks were added after a development observation. They qualify
the interpretation of the original automatic scores and never replace them.
"""

from __future__ import annotations

import re

from eval import core
from eval.core import read, require, sha

OUTPUT = "diagnostics.json"
PHASES = ("screen", "dev", "test")
GENERATORS = ("delivery", "launch", "content")
TABLE_CONTROLS = {
    "fixture_design": ("fixture-design", "design.json"),
    "fixture_measurement": ("fixture-panel", "summary.json"),
    "fixture_replay": ("fixture-replay", "summary.json"),
}
SOURCES = {
    "control": ("content-control", "summary.json"),
    "control_replay": ("content-replay", "summary.json"),
    "labels": ("label-pilot", "summary.json"),
    "labels_replay": ("label-replay", "summary.json"),
    "qualification": ("measurement-qualification", "scope.json"),
    "plan": ("citation-design", "plan.json"),
    "dev_alignment": ("dev-alignment", "summary.json"),
    **{f"{kind}_{phase}": (kind + "-audit", "audit.json") for kind in GENERATORS for phase in PHASES},
    **{f"citation_{phase}": ("citation-audit", "summary.json") for phase in ("dev", "test")},
    **TABLE_CONTROLS,
}


def keys_complete(names):
    """The later synthetic extension is a single, separately identifiable panel."""
    return isinstance(names, dict) and names.keys() in (
        SOURCES.keys(),
        SOURCES.keys() - TABLE_CONTROLS.keys(),
    )


def validate(pins):
    require(keys_complete(pins), "Incomplete diagnostic run set")
    for key, pin in pins.items():
        tag = SOURCES[key][0]
        require(
            isinstance(pin, dict)
            and pin.keys() == {"run", "sha256"}
            and re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-" + tag + r"-[a-f0-9]{10}", str(pin["run"]))
            and core.DIGEST.fullmatch(str(pin["sha256"])),
            "Invalid diagnostic run reference",
        )


def pin(names):
    require(keys_complete(names), "Missing diagnostic run names")
    entries = {key: {"run": name, "sha256": "0" * 64} for key, name in names.items()}
    validate(entries)
    for entry in entries.values():
        manifest = core.ROOT / "runs" / entry["run"] / "manifest.json"
        require(manifest.resolve() == manifest, "Indirect diagnostic manifest")
        entry["sha256"] = sha(manifest)
    return entries


def evidence(key, entry):
    folder = core.ROOT / "runs" / entry["run"]
    manifest = folder / "manifest.json"
    require(
        manifest.resolve() == manifest and sha(manifest) == entry["sha256"], "Diagnostic manifest changed"
    )
    meta = read(manifest)
    require(
        meta["run_id"] == folder.name
        and meta["abort"] is None
        and meta["parameters"]["selection"] is False,
        "Incomplete diagnostic or use in selection",
    )
    path = folder / SOURCES[key][1]
    require(path.resolve() == path and sha(path) == meta["outputs_sha256"][path.name], "Changed diagnostic")
    if key.endswith(PHASES):
        require(meta["parameters"]["phase"] == key.rsplit("_", 1)[1], "Wrong diagnostic phase")
    return meta, read(path)


def table_controls(sources):
    from infra import p5_controls as checker

    design, plan = sources["fixture_design"]
    run, summary = sources["fixture_measurement"]
    replay, _ = sources["fixture_replay"]
    design_path = core.ROOT / "runs" / design["run_id"]
    registered = sha(design_path / "manifest.json")
    require(
        plan["version"] == summary["version"] == checker.VERSION
        and run["parameters"] == replay["parameters"] == {**plan["params"], "design_sha256": registered}
        and plan["params"]["synthetic"] is True
        and plan["params"]["selection"] is False
        and plan["scope"] == summary["scope"] == checker.SCOPE,
        "Different synthetic extension",
    )
    for name in checker.OUTPUTS:
        expected = run["outputs_sha256"][name]
        if name in checker.FIXTURES:
            require(
                sha(design_path / name) == plan["fixtures"][name] == expected, "Changed synthetic input"
            )
        for meta in (run, replay):
            path = core.ROOT / "runs" / meta["run_id"] / name
            require(
                path.resolve() == path and sha(path) == meta["outputs_sha256"][name] == expected,
                "Synthetic replay disagrees",
            )
    folder = core.ROOT / "runs" / run["run_id"]
    counts = checker.summarize(core.rows(folder / "cases.jsonl"), core.rows(folder / "scores.jsonl"))
    require(counts == summary["groups"], "Changed synthetic counts")
    return {"scope": checker.SCOPE, "groups": counts}


def synthetic_runs(sources):
    for name in ("control", "labels"):
        run, data = sources[name]
        replay, _ = sources[name + "_replay"]
        require(
            run["parameters"] == replay["parameters"]
            and run["parameters"]["synthetic"] is True
            and data["synthetic"] is True,
            "Mismatched control settings",
        )
        for file in ("cases.jsonl", "raw.jsonl", "decisions.jsonl", "summary.json"):
            expected = run["outputs_sha256"][file]
            require(replay["outputs_sha256"][file] == expected, "Control replay disagrees")
            for meta in (run, replay):
                path = core.ROOT / "runs" / meta["run_id"] / file
                require(path.resolve() == path and sha(path) == expected, "Altered control artifact")
    controls = sources["control"][1]["groups"]
    pilot = sources["labels"][1]
    require(
        controls["all"]["n"] == 48
        and sum(r["n"] for k, r in controls.items() if k != "all") == 48
        and set(pilot["by_variant"]) == {"registered", "categorical"}
        and all(r["n"] == 32 for r in pilot["by_variant"].values()),
        "Unexpected control size",
    )
    return {
        "controls": controls,
        "pilot": pilot["by_variant"],
        "transitions": pilot["agreement_transitions"],
        **({"table_cases": table_controls(sources)} if "fixture_measurement" in sources else {}),
    }


def delivery(data):
    """Exclude the list of private question identifiers, even on divergent rankings."""
    return {
        "arms": data["arms"],
        "pairs": {name: {"n": row["n"], "counts": row["counts"]} for name, row in data["pairs"].items()},
        **{
            key: data[key]
            for key in ("distinct_queries", "repeated_queries", "repeated_with_different_rankings")
        },
    }


def check_design(sources, phase):
    """Keep the live audits tied to the exact design used by the score checks."""
    jobs = (*GENERATORS, *(() if phase == "screen" else ("citation",)))
    recorded = []
    for kind in jobs:
        manifest, _ = sources[f"{kind}_{phase}"]
        pins = manifest["inputs_sha256"]
        refs = [(name, digest) for name, digest in pins.items() if name.endswith(f"/{phase}/design.json")]
        require(len(refs) == 1, "Missing or ambiguous diagnostic design")
        recorded.append(refs[0])
    require(len(set(recorded)) == 1, "Diagnostics used different designs")
    name, expected = recorded[0]
    require(
        re.fullmatch(r"build/study/[a-f0-9]{64}/" + phase + "/design.json", name), "Unknown design path"
    )
    path = core.ROOT / name
    require(path.resolve() == path and sha(path) == expected, "Changed diagnostic design")


def phase_results(sources, phase, panel=None):
    check_design(sources, phase)
    data = sources[f"content_{phase}"][1]["arms"]
    launches = sources[f"launch_{phase}"][1]
    delivered = delivery(sources[f"delivery_{phase}"][1])
    require(
        data.keys() == launches["arms"].keys() and delivered["arms"].keys() <= data.keys(),
        "Missing diagnostic arm",
    )
    if panel is not None:
        expected = {}
        for key, run_name in panel["arms"].items():
            meta = read(core.ROOT / "runs" / run_name / "manifest.json")
            expected[key] = meta["parameters"].get("rescore_from", run_name)
        require({key: item["run"] for key, item in data.items()} == expected, "Different score runs")
    require(len(data) == (3 if phase == "screen" else 14), "Wrong diagnostic panel size")
    for arm, item in data.items():
        path = core.ROOT / "runs" / item["run"] / "manifest.json"
        require(
            path.resolve() == path
            and path.parent.parent == core.ROOT / "runs"
            and sha(path)
            == item["manifest_sha256"]
            == sources["content_" + phase][0]["inputs_sha256"].get(f"runs/{item['run']}/manifest.json"),
            "Mismatched diagnostic score",
        )
        counts = item["content"]
        require(
            counts["questions"] == launches["arms"][arm]["n"] == counts["answerable"] + counts["gaps"],
            "Different diagnostic denominators",
        )
    out = {"delivery": delivered, "launch": launches, "levels": data}
    if phase != "screen":
        meta, results = sources["citation_" + phase]
        plan, design = sources["plan"]
        require(
            meta["inputs_sha256"][f"runs/{plan['run_id']}/plan.json"] == plan["outputs_sha256"]["plan.json"]
            and set(results["arms"]) == set(design["arms"])
            and results["contrasts"].keys() == design["contrasts"].keys(),
            "Different citation design",
        )
        for arm, result in results["arms"].items():
            score = data[arm]
            require(
                meta["inputs_sha256"].get(f"runs/{score['run']}/manifest.json") == score["manifest_sha256"],
                "Different citation score run",
            )
            require(
                result["interval"]["n"] == score["content"]["answerable"],
                "Changed citation denominator",
            )
        out["citations"] = results
    return out


def gather(pins, panels):
    """Build only from a matched screen and test edition, preserving separate split labels."""
    validate(pins)
    require(set(panels) == {"dev_screen", "test"}, "Diagnostics require the primary edition")
    sources = {key: evidence(key, entry) for key, entry in pins.items()}
    plan = sources["plan"][1]
    require(
        plan["benchmark"] == panels["test"]["lock_sha256"] == panels["dev_screen"]["lock_sha256"],
        "Changed diagnostic lock",
    )
    qualification, scope = sources["qualification"]
    require(
        qualification["parameters"]["before_test"]
        and not qualification["parameters"]["changes_to_primary"]
        and scope["citation_plan"] == "runs/" + pins["plan"]["run"],
        "Different interpretation record",
    )
    for key in ("plan", "control", "control_replay", "content_screen"):
        ref = pins[key]
        require(
            qualification["inputs_sha256"][f"runs/{ref['run']}/manifest.json"] == ref["sha256"],
            "Detached interpretation record",
        )
    return {
        "schema": "cardiocite-diagnostics-v1",
        "scope": scope,
        "pins": pins,
        "synthetic": synthetic_runs(sources),
        "dev_alignment": sources["dev_alignment"][1],
        "screen": phase_results(sources, "screen", panels["dev_screen"]),
        "dev": phase_results(sources, "dev"),
        "test": phase_results(sources, "test", panels["test"]),
    }
