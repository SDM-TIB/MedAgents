"""Verify the locked study's event order from private receipts after closure.

Reads no question, response text or judge output. The timestamps come from
one host. They establish the recorded sequence, not independent proof of time.
This edition expects exactly one measurement and one replay per reservation.
"""

from datetime import datetime
from pathlib import Path

from eval.core import ROOT, read, require, sha
from infra import record
from infra.study_design import location


def ordered(*stamps):
    times = [datetime.fromisoformat(value) for value in stamps]
    require(all(t.utcoffset() is not None for t in times), "Missing time zone")
    require(times == sorted(times), "Out-of-order study events")


def check(area, seals, runs, fetch):
    """Fetch only named metadata. Return aggregate counts and the boundaries."""
    design = fetch(area / "design.json")
    evaluation = fetch(area / "evaluation.json")
    closure = fetch(area / "complete.json")
    dev = fetch(area.parent / "dev/complete.json", design["development_sha256"])
    require(
        design["phase"] == closure["phase"] == "test"
        and dev["phase"] == "dev"
        and closure["design_sha256"] == evaluation["design_sha256"] == sha(area / "design.json")
        and design["locks"]["benchmark"] == evaluation["lock_sha256"] == seals.name
        and evaluation["arms"].keys() == design["arms"].keys()
        and evaluation["comparisons"] == design["comparisons"]
        and fetch(seals / "plan.sha256") == sha(area / "evaluation.json"),
        "Design, split, seal or closure mismatch",
    )
    starts, finishes = {}, {}
    for key, arm in design["arms"].items():
        marker = fetch(area / f"generate-{key}.json")
        meta = fetch(runs / arm["run_id"] / "manifest.json")
        require(
            marker["run_id"] == arm["run_id"] == meta["run_id"]
            and marker["design_sha256"] == closure["design_sha256"]
            and meta["outputs_sha256"]["responses.jsonl"] == evaluation["arms"][key]
            and meta["state"] == "completed"
            and meta["git"]["commit"] == design["commit"],
            "Mismatched generation",
        )
        ordered(dev["completed"], marker["started"], meta["started"], meta["finished"])
        starts[key], finishes[key] = marker["started"], meta["finished"]
    for key, arm in design["arms"].items():
        if arm["source"]:
            ordered(finishes[arm["source"]], starts[key])
    last_answer = max(finishes.values(), key=datetime.fromisoformat)

    tasks = {f"score-{key}" for key in design["arms"]} | {f"compare-{key}" for key in design["comparisons"]}
    require(
        tasks
        == closure["receipts"].keys()
        == {p.stem for p in area.glob("*.started")}
        == {p.stem for p in seals.glob("*.json")},
        "Unmatched starts, reservations or receipts",
    )
    replayed, first_call = {}, {}
    for name in sorted(tasks, reverse=True):  # scores before comparisons
        kind, key = name.split("-", 1)
        receipt = fetch(area / f"{name}.json", closure["receipts"][name])
        initial = fetch(area / f"{name}.started")
        slot = fetch(seals / f"{name}.json")
        live = fetch(runs / receipt["run_id"] / "manifest.json", receipt["manifest_sha256"])
        replay = fetch(runs / receipt["replay"] / "manifest.json", receipt["replay_sha256"])
        require(
            slot["arm"] == live["parameters"]["arm"] == key
            and slot["kind"] == live["kind"] == kind
            and replay["kind"] == "replay"
            and live["run_id"] == receipt["run_id"] == replay["logical_run_id"] == live["logical_run_id"]
            and replay["run_id"] == receipt["replay"]
            and live["commit"] == replay["commit"] == design["commit"]
            and live["abort"] is None
            and replay["abort"] is None
            and live["outputs_sha256"]["summary.json"] == replay["outputs_sha256"]["summary.json"],
            "Mismatched evaluation",
        )
        ordered(
            last_answer,
            initial["created"],
            slot["reserved"],
            live["started"],
            live["finished"],
            replay["started"],
            replay["finished"],
            closure["completed"],
        )
        if kind == "compare":
            for role in ("baseline", "candidate"):
                arm = design["comparisons"][key][role]
                ordered(replayed["score-" + arm], initial["created"])
        first_call[name] = slot["reserved"]
        replayed[name] = replay["finished"]
    return {
        "arms": len(starts),
        "comparisons": len(design["comparisons"]),
        "reservations": len(tasks),
        "replays": len(replayed),
        "dev_closed": dev["completed"],
        "first_generation": min(starts.values(), key=datetime.fromisoformat),
        "last_answer": last_answer,
        "first_reservation": min(first_call.values(), key=datetime.fromisoformat),
        "test_closed": closure["completed"],
    }


def report():
    area = location("test")
    seals = ROOT / "build/eval-seals" / area.parent.name
    runs = ROOT / "runs"
    files = {}

    def fetch(path, expected=None):
        require(path.resolve() == path, "Indirect metadata file")
        if path.is_relative_to(runs):
            require(path.parent.parent == runs and path.name == "manifest.json", "Expected run metadata")
        else:
            require(path.parent in {area, area.parent / "dev", seals}, "Unexpected study path")
        content = sha(path)
        require(expected is None or content == expected, "Changed study receipt")
        files[path] = content
        return read(path)

    output = check(area, seals, runs, fetch)
    with record.run(
        "study-timing", [Path(__file__), *files], {"phase": "test", "selection": False}
    ) as folder:
        require(all(sha(path) == digest for path, digest in files.items()), "Metadata changed during check")
        record.write(folder / "audit.json", output)


if __name__ == "__main__":
    report()
