"""Load run artifacts for the paper, but only after integrity, design and aggregate checks.

P5 score and comparison runs are verified with the evaluator's own `checked_run` and their
aggregates are recomputed from the per-question rows with the evaluator's own statistics.
P2 results come from the two published freeze files. Nothing here calls a model or the network.
"""

from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass
from pathlib import Path

from eval import ab_skills, core, stats
from retrieval import records

from .guards import GuardError, Guards
from .spec import Entry, PanelSpec

RUNS = "runs"
LOCK = "benchmark/LOCK.sha256"
FROZEN = "retrieval/FROZEN.yaml"
DEV_RESULTS = "retrieval/dev_results.tsv"
FIGURE_TEXT_TABLE = "scores.tsv"  # same columns as retrieval/dev_results.tsv
P2_COLUMNS = (
    "method", "stratum", "reference", "n", "families", "recall_1", "recall_3", "recall_10", "mrr",
    "complete_10", "delta_10", "ci_low", "ci_high",
)  # fmt: skip
# The generation manifest holds prompts, budgets and paths. Only these facts reach the paper.
GENERATION_FACTS = ("run_id", "state", "stage", "images", "skills_mode", "seed", "git", "runtime_seconds")


@dataclass(frozen=True)
class ScoreRun:
    """One arm: a verified P5 score run with its per-question rows."""

    id: str
    label: str
    name: str
    manifest: dict
    summary: dict
    rows: tuple[dict, ...]
    generation: dict | None

    @property
    def params(self) -> dict:
        return self.manifest["parameters"]


@dataclass(frozen=True)
class CompareRun:
    """One paired comparison between two arms of the same panel."""

    id: str
    label: str
    name: str
    manifest: dict
    summary: dict
    baseline: ScoreRun
    candidate: ScoreRun
    skills: bool


@dataclass(frozen=True)
class Panel:
    spec: PanelSpec
    arms: tuple[ScoreRun, ...]
    comparisons: tuple[CompareRun, ...]
    plan_sha256: str | None
    other_attempts: dict[str, tuple[str, ...]]  # registered ID -> further recorded test runs

    @property
    def lock_sha256(self) -> str:
        return self.arms[0].manifest["inputs_sha256"][LOCK]


@dataclass(frozen=True)
class Retrieval:
    """The single frozen P2 search and its published development table."""

    frozen: dict
    rows: dict[tuple[str, str], dict]  # (method, stratum) -> row as published
    files: dict[str, str]
    evaluation_run_checked: bool


@dataclass(frozen=True)
class FigureText:
    """The separately reported BM25 figure-text channel. It never enters the primary table."""

    name: str
    manifest: dict
    rows: tuple[dict, ...]


# ---------------------------------------------------------------------------------------------
# P5 runs
# ---------------------------------------------------------------------------------------------


def _json(value):
    """Round-trip through canonical JSON so recomputed and recorded values compare exactly."""
    return core.loads(core.canonical(value))


def _checked(name: str, kind: str) -> dict:
    """Run folder hashes, completion state and unchanged inputs, exactly as P5 defines them."""
    folder = core.ROOT / RUNS / name
    if not folder.is_dir() or folder.is_symlink():
        raise GuardError("missing-run", f"{name} is not a run folder under {RUNS}/")
    try:
        return core.checked_run(folder, kind)
    except ValueError as exc:
        raise GuardError("run-integrity", f"{name}: {exc}") from exc
    except (KeyError, TypeError, OSError) as exc:
        raise GuardError("run-integrity", f"{name}: unreadable manifest ({type(exc).__name__})") from exc


def _replay(recorded: dict, recomputed: dict, name: str, guards: Guards) -> None:
    """A table cell must follow from the per-question rows, not from an edited summary."""
    changed = sorted(key for key, value in recomputed.items() if recorded.get(key) != _json(value))
    guards.hard(not changed, "aggregate-mismatch", f"{name}: summary differs from its rows in {changed}")


def _generation(manifest: dict) -> dict | None:
    """Facts about the answering run, taken from the manifest that the score run hashed."""
    relative = str(Path(manifest["parameters"]["responses"]).with_name("manifest.json"))
    if relative not in manifest["inputs_sha256"]:
        return None
    source = core.read(core.ROOT / relative)
    facts = {key: source.get(key) for key in GENERATION_FACTS}
    model = source.get("model") or {}
    facts["model"] = {key: model.get(key) for key in ("name", "model_id", "model_revision", "harness")}
    facts["frozen_search_sha256"] = (source.get("retrieval") or {}).get("frozen_sha256")
    facts["manifest_sha256"] = manifest["inputs_sha256"][relative]
    return facts


def _score(entry: Entry, split: str, guards: Guards) -> ScoreRun:
    manifest = _checked(entry.run, "score")
    folder = core.ROOT / RUNS / entry.run
    guards.hard(
        manifest["parameters"]["split"] == split,
        "wrong-split",
        f"{entry.run} was scored on {manifest['parameters']['split']}, the panel reports {split}",
    )
    summary = core.read(folder / "summary.json")
    rows = tuple(core.rows(folder / "scores.jsonl"))
    _replay(summary, stats.summarize(list(rows)), entry.run, guards)
    complete = not summary["response_audit_entries"] and not summary["judge_errors"]
    guards.hard(
        summary["complete_judgments"] is complete,
        "aggregate-mismatch",
        f"{entry.run}: the completeness flag contradicts the recorded judge errors",
    )
    generation = _generation(manifest)
    guards.soft(
        generation is None or generation["state"] == "completed",
        "generation-incomplete",
        f"{entry.id}: the answering run did not complete",
    )
    return ScoreRun(entry.id, entry.label, entry.run, manifest, summary, rows, generation)


def _compare(entry: Entry, split: str, arms: dict[str, ScoreRun], guards: Guards) -> CompareRun:
    manifest = _checked(entry.run, "compare")
    folder = core.ROOT / RUNS / entry.run
    params = manifest["parameters"]
    guards.hard(params["split"] == split, "wrong-split", f"{entry.run} compares {params['split']} runs")
    guards.hard(
        params["baseline"] in arms and params["candidate"] in arms,
        "comparison-outside-panel",
        f"{entry.run} compares runs that the panel does not report as arms",
    )
    baseline, candidate = arms[params["baseline"]], arms[params["candidate"]]
    summary = core.read(folder / "summary.json")
    try:
        pairs = stats.pair_rows(list(baseline.rows), list(candidate.rows))
    except ValueError as exc:
        raise GuardError("unpaired-arms", f"{entry.run}: {exc}") from exc
    _replay(summary, stats.comparison(pairs), entry.run, guards)
    if params["skills"]:
        ratings = core.rows(folder / "preferences.jsonl")
        clean = not (
            baseline.summary["response_audit_entries"] or candidate.summary["response_audit_entries"]
        )
        recomputed = {"skills": ab_skills.skill_summary(pairs, ratings, complete=clean)}
        _replay(summary, recomputed, entry.run, guards)
    return CompareRun(
        entry.id, entry.label, entry.run, manifest, summary, baseline, candidate, bool(params["skills"])
    )


def _hashed(run: ScoreRun, key: str) -> str | None:
    """The digest that a score run recorded for one of its input files."""
    return run.manifest["inputs_sha256"].get(key)


def _same(runs, describe, value, guards: Guards, code: str, *, soft=False) -> None:
    """All runs of a panel must agree on one recorded fact."""
    seen = {core.canonical(value(run)) for run in runs}
    check = guards.soft if soft else guards.hard
    check(len(seen) == 1, code, f"the runs of this panel differ in {describe}")


def _same_conditions(panel: PanelSpec, arms: tuple[ScoreRun, ...], guards: Guards) -> None:
    """Arms in one table share questions, lock, protocol, judge and code state."""
    _same(arms, "the question file", lambda r: _hashed(r, r.params["questions"]), guards, "mixed-questions")
    _same(arms, "the benchmark lock", lambda r: _hashed(r, LOCK), guards, "mixed-lock")
    _same(arms, "the P5 protocol", lambda r: r.manifest["protocol_sha256"], guards, "mixed-protocol")
    _same(arms, "the evaluator version", lambda r: r.manifest["version"], guards, "mixed-protocol")
    _same(arms, "the bootstrap seed", lambda r: r.manifest["seed"], guards, "mixed-seed")
    _same(
        arms,
        "the registered judge",
        lambda r: [r.params["judge"], r.params["judge_provider"], r.params["judge_fallback"]],
        guards,
        "mixed-judge",
    )
    _same(
        arms, "questions or families", lambda r: [r.summary["n"], r.summary["families"]], guards, "mixed-n"
    )
    _same(arms, "the Git commit", lambda r: r.manifest["commit"], guards, "mixed-commits", soft=True)
    dirty = sorted(run.id for run in arms if run.manifest["dirty"])
    guards.soft(not dirty, "dirty-tree", f"{panel.id}: scored from an uncommitted tree: {dirty}")
    lock = core.ROOT / LOCK
    guards.hard(
        lock.is_file() and core.sha(lock) == _hashed(arms[0], LOCK),
        "mixed-lock",
        f"{panel.id} was scored under a different benchmark lock than the current one",
    )


def _plan(panel: PanelSpec, arms, comparisons, guards: Guards) -> str | None:
    """On test, the tables must show the registered design. No more and, outside drafts, no less."""
    if panel.split != "test":
        guards.hard(
            all(run.params.get("plan") is None for run in arms),
            "unexpected-plan",
            f"{panel.id}: a development panel contains a run with a test plan",
        )
        return None
    path = core.ROOT / panel.plan
    try:
        plan, plan_sha256, _ = core.validate_test_plan(path, provider=arms[0].params["judge_provider"])
    except (ValueError, OSError) as exc:
        raise GuardError(
            "invalid-plan", f"{panel.id}: {exc if type(exc) is ValueError else 'unreadable'}"
        ) from exc
    for run in arms:
        recorded = run.params.get("plan")
        guards.hard(
            recorded is not None
            and os.path.normpath(recorded) == os.path.normpath(panel.plan)
            and _hashed(run, recorded) == plan_sha256,
            "plan-mismatch",
            f"{run.name} was not scored under the pinned plan",
        )
        guards.hard(
            run.params["arm"] == run.id and run.id in plan["arms"],
            "unregistered-arm",
            f"{run.name} does not belong to the registered arm {run.id}",
        )
        guards.hard(
            _hashed(run, run.params["responses"]) == plan["arms"][run.id],
            "plan-mismatch",
            f"{run.name} scored responses other than the registered ones",
        )
    for comparison in comparisons:
        design = {
            "baseline": comparison.baseline.id,
            "candidate": comparison.candidate.id,
            "skills": comparison.skills,
        }
        guards.hard(
            comparison.manifest["parameters"]["arm"] == comparison.id
            and plan["comparisons"].get(comparison.id) == design,
            "unregistered-comparison",
            f"{comparison.name} is not the registered comparison {comparison.id}",
        )
    missing = sorted(plan["arms"].keys() - {run.id for run in arms})
    missing += sorted(plan["comparisons"].keys() - {c.id for c in comparisons})
    guards.soft(
        not missing, "unreported-registered-result", f"{panel.id}: the plan also registers {missing}"
    )
    return plan_sha256


def _other_attempts(kind: str, run, panel: PanelSpec, guards: Guards) -> tuple[str, ...]:
    """Every recorded test start for one registered ID counts, including failed ones."""
    others = []
    for folder in sorted((core.ROOT / RUNS).glob(f"eval-{kind}-*")):
        try:
            meta = core.read(folder / "start.json")
            params = meta["parameters"]
            same = (meta["kind"], params.get("split"), params.get("arm")) == (kind, "test", run.id)
            logical = meta["logical_run_id"]
        except (OSError, ValueError, KeyError, TypeError):
            guards.soft(False, "unreadable-run-header", f"{folder.name} has no readable start record")
            continue
        if same and logical != run.manifest["logical_run_id"]:
            others.append(folder.name)
    hidden = sorted(set(others) - panel.disclosed_attempts.keys())
    guards.soft(
        not hidden,
        "undisclosed-test-attempt",
        f"{run.id}: further test runs exist and are not disclosed in the spec: {hidden}",
    )
    return tuple(others)


def load_panel(panel: PanelSpec, guards: Guards) -> Panel:
    arms = tuple(_score(entry, panel.split, guards) for entry in panel.arms)
    _same_conditions(panel, arms, guards)
    by_run = {run.name: run for run in arms}
    comparisons = tuple(_compare(entry, panel.split, by_run, guards) for entry in panel.comparisons)
    plan_sha256 = _plan(panel, arms, comparisons, guards)
    attempts = {}
    if panel.split == "test":
        for kind, runs in (("score", arms), ("compare", comparisons)):
            for run in runs:
                attempts[run.id] = _other_attempts(kind, run, panel, guards)
    unused = sorted(
        panel.disclosed_attempts.keys() - {name for names in attempts.values() for name in names}
    )
    guards.hard(not unused, "invalid-spec", f"{panel.id}: disclosed attempts that do not exist: {unused}")
    return Panel(panel, arms, comparisons, plan_sha256, attempts)


# ---------------------------------------------------------------------------------------------
# P2 results
# ---------------------------------------------------------------------------------------------


def _table(text: str, name: str, guards: Guards) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    guards.hard(rows and set(P2_COLUMNS) <= rows[0].keys(), "invalid-p2-table", f"{name}: missing columns")
    keys = [(row["method"], row["stratum"]) for row in rows]
    guards.hard(len(set(keys)) == len(keys), "invalid-p2-table", f"{name}: repeated method and stratum")
    return rows


def load_retrieval(guards: Guards) -> Retrieval:
    """Read the two files that `retrieval freeze` published once, and check that they still agree."""
    paths = {name: core.ROOT / name for name in (FROZEN, DEV_RESULTS)}
    guards.hard(all(p.is_file() for p in paths.values()), "missing-freeze", "P2 has not been frozen yet")
    frozen = core.read(paths[FROZEN])  # JSON-compatible YAML
    files = {name: records.digest(path) for name, path in paths.items()}
    sealed = {key: value for key, value in frozen.items() if key != "integrity_sha256"}
    guards.hard(
        frozen.get("schema") == "cardiocite-p2-freeze-v1"
        and frozen.get("phase") == "dev"
        and frozen.get("integrity_sha256") == records.stamp(sealed),
        "freeze-integrity",
        f"{FROZEN} is not an intact development freeze",
    )
    guards.hard(
        files[DEV_RESULTS] == frozen["dev_results_sha256"],
        "freeze-integrity",
        f"{DEV_RESULTS} differs from the table sealed in {FROZEN}",
    )
    rows = {
        (r["method"], r["stratum"]): r
        for r in _table(paths[DEV_RESULTS].read_text("utf-8"), DEV_RESULTS, guards)
    }
    references = {row["reference"] for row in rows.values()}
    guards.hard(
        len(references) == 1 and (frozen["selected"], "all") in rows,
        "invalid-p2-table",
        f"{DEV_RESULTS} lacks the frozen search or a single reference channel",
    )
    # The private evaluation run is optional in a public checkout. If present it must match.
    manifest = core.ROOT / RUNS / frozen["run_id"] / "manifest.json"
    if manifest.is_file():
        guards.hard(
            records.digest(manifest) == frozen["evaluation_manifest_sha256"],
            "freeze-integrity",
            "the local P2 evaluation run differs from the frozen one",
        )
    return Retrieval(frozen, rows, files, manifest.is_file())


def _strings(value):
    """Every key and string inside a nested manifest value."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def _p2_run(name: str) -> tuple[Path, dict]:
    """A completed P2 run folder whose flat outputs still match its manifest."""
    try:
        folder = records.checked_dir(core.ROOT, Path(RUNS) / name, RUNS)
        manifest = records.read(folder / "manifest.json")
        if (manifest["schema"], manifest["run_id"], manifest["abort"]) != ("cardiocite-p2-v1", name, None):
            raise ValueError("not a completed P2 run")
        for output, sha256 in manifest["outputs_sha256"].items():
            if Path(output).name != output:
                raise ValueError("unexpected artifact path")
            records.verify(folder / output, sha256)
        if FIGURE_TEXT_TABLE not in manifest["outputs_sha256"]:
            raise ValueError(f"no {FIGURE_TEXT_TABLE}")
    except ValueError as exc:
        raise GuardError("run-integrity", f"{name}: {exc}") from exc
    except (KeyError, TypeError, OSError) as exc:
        raise GuardError("run-integrity", f"{name}: unreadable manifest ({type(exc).__name__})") from exc
    return folder, manifest


def load_figure_text(name: str, retrieval: Retrieval, guards: Guards) -> FigureText:
    """A descriptive development add-on to the frozen search. See paper/README.md for its contract."""
    folder, manifest = _p2_run(name)
    bound = set(_strings(manifest["inputs_sha256"]))
    guards.hard(
        retrieval.files[FROZEN] in bound,
        "figure-text-unbound",
        f"{name} does not record the digest of the frozen search it extends",
    )
    guards.hard(
        not any(
            text.endswith("test.jsonl")
            for text in _strings([manifest["inputs_sha256"], manifest["parameters"]])
        ),
        "figure-text-not-dev",
        f"{name} refers to the held-out questions",
    )
    rows = _table((folder / FIGURE_TEXT_TABLE).read_text("utf-8"), name, guards)
    selected = retrieval.frozen["selected"]
    guards.hard(
        all(row["reference"] == selected for row in rows),
        "figure-text-reference",
        f"{name} must compare every row with the frozen search {selected}",
    )
    primary = {method for method, _ in retrieval.rows} - {selected}
    guards.hard(
        not primary & {row["method"] for row in rows},
        "figure-text-merged",
        f"{name} repeats primary channels. The add-on is reported separately",
    )
    return FigureText(name, manifest, tuple(rows))
