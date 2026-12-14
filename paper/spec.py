"""The paper spec names the runs behind each table. It holds identifiers only, never results."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from eval import core

from . import diagnostics
from .guards import GuardError

SCHEMA = "cardiocite-paper-spec-v1"
SPLITS = ("dev", "test")
# Run folders, arm IDs and table IDs are plain names. A path separator is never accepted.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


@dataclass(frozen=True)
class Entry:
    """One arm or one paired comparison: its ID, its printed label and its run folder."""

    id: str
    label: str
    run: str


@dataclass(frozen=True)
class PanelSpec:
    """Arms and comparisons that share a split, a judge and, on test, one pinned plan."""

    id: str
    split: str
    title: str
    plan: str | None
    arms: tuple[Entry, ...]
    comparisons: tuple[Entry, ...]
    disclosed_attempts: dict[str, str]


@dataclass(frozen=True)
class Spec:
    sha256: str
    retrieval: bool
    figure_text_run: str | None
    panels: tuple[PanelSpec, ...]
    diagnostics: dict | None = None
    concept_dev: dict | None = None


def _require(ok, message):
    if not ok:
        raise GuardError("invalid-spec", message)


def _fields(obj, required, optional, where):
    """Reject unknown keys. A misspelled key must not silently drop a table."""
    _require(isinstance(obj, dict), f"{where} must be an object")
    unknown = sorted(obj.keys() - set(required) - set(optional))
    missing = sorted(set(required) - obj.keys())
    _require(not unknown and not missing, f"{where}: unknown keys {unknown}, missing keys {missing}")
    return obj


def _name(value, where):
    _require(isinstance(value, str) and NAME.fullmatch(value), f"{where} must be a plain name")
    return value


def _entries(items, where):
    _require(isinstance(items, list), f"{where} must be a list")
    entries = []
    for i, item in enumerate(items):
        item = _fields(item, ("id", "label", "run"), (), f"{where}[{i}]")
        _require(isinstance(item["label"], str) and item["label"].strip(), f"{where}[{i}] needs a label")
        entries.append(
            Entry(_name(item["id"], f"{where}[{i}].id"), item["label"].strip(), _name(item["run"], "run"))
        )
    ids, runs = [e.id for e in entries], [e.run for e in entries]
    _require(len(set(ids)) == len(ids) and len(set(runs)) == len(runs), f"{where}: repeated ID or run")
    return tuple(entries)


def _panel(obj, i):
    where = f"panels[{i}]"
    obj = _fields(
        obj, ("id", "split", "title", "arms"), ("plan", "comparisons", "disclosed_attempts"), where
    )
    _require(obj["split"] in SPLITS, f"{where}.split must be one of {SPLITS}")
    _require(isinstance(obj["title"], str) and obj["title"].strip(), f"{where} needs a title")
    plan = obj.get("plan")
    if plan is not None:
        _require(
            isinstance(plan, str) and not Path(plan).is_absolute() and ".." not in Path(plan).parts,
            f"{where}.plan must be a path inside the repository",
        )
    # A development run has no pinned plan. A test table without one could hide arms.
    _require((plan is not None) == (obj["split"] == "test"), f"{where}: a plan is required on test only")
    disclosed = obj.get("disclosed_attempts", {})
    _require(
        isinstance(disclosed, dict)
        and all(NAME.fullmatch(k) and isinstance(v, str) and v.strip() for k, v in disclosed.items()),
        f"{where}.disclosed_attempts maps a run folder to the reason it is not reported",
    )
    arms = _entries(obj["arms"], f"{where}.arms")
    _require(arms, f"{where} needs at least one arm")
    return PanelSpec(
        id=_name(obj["id"], f"{where}.id"),
        split=obj["split"],
        title=obj["title"].strip(),
        plan=plan,
        arms=arms,
        comparisons=_entries(obj.get("comparisons", []), f"{where}.comparisons"),
        disclosed_attempts=dict(disclosed),
    )


def load(path) -> Spec:
    path = Path(path)
    try:
        raw = core.read(path)
    except (OSError, ValueError) as exc:
        raise GuardError("invalid-spec", f"cannot read the spec ({type(exc).__name__})") from exc
    raw = _fields(raw, ("schema",), ("retrieval", "panels", "diagnostics"), "spec")
    _require(raw["schema"] == SCHEMA, f"spec.schema must be {SCHEMA}")
    retrieval = raw.get("retrieval")
    if retrieval is not None:
        retrieval = _fields(retrieval, (), ("figure_text_run", "concept_dev"), "retrieval")
    concept = (retrieval or {}).get("concept_dev")
    if concept is not None:
        concept = _fields(concept, ("run", "sha256"), (), "concept_dev")
        _name(concept["run"], "concept_dev.run")
        _require(
            concept["run"].startswith("search-concept-diagnostic-")
            and core.DIGEST.fullmatch(str(concept["sha256"])),
            "invalid concept run or digest",
        )
    figure_text = (retrieval or {}).get("figure_text_run")
    if figure_text is not None:
        _name(figure_text, "retrieval.figure_text_run")
    _require(isinstance(raw.get("panels", []), list), "panels must be a list")
    panels = tuple(_panel(obj, i) for i, obj in enumerate(raw.get("panels", [])))
    ids = [p.id for p in panels]
    _require(len(set(ids)) == len(ids), "repeated panel ID")
    runs = [e.run for p in panels for e in (*p.arms, *p.comparisons)]
    _require(len(set(runs)) == len(runs), "a run may feed only one arm or comparison")
    _require(retrieval is not None or panels, "the spec selects no table")
    if "diagnostics" in raw:
        _require(set(ids) == {"dev_screen", "test"}, "diagnostics require screen and test panels")
        try:
            diagnostics.validate(raw["diagnostics"])
        except ValueError as exc:
            raise GuardError("invalid-spec", str(exc)) from exc
    return Spec(core.sha(path), retrieval is not None, figure_text, panels, raw.get("diagnostics"), concept)
