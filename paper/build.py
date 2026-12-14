"""Build, re-check and trace the paper tables. Local files only."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from eval import core
from infra import release_guard

from . import diagnostics, inputs, provenance, retrieval_trace, tables
from . import spec as paper_spec
from .guards import GuardError, Guards
from .render import RENDERERS
from .runs import DEV_RESULTS, FROZEN, LOCK, RUNS, load_figure_text, load_panel, load_retrieval

PACKAGE = Path(__file__).resolve().parent
PROVENANCE = "provenance.json"


def git_state() -> dict:
    try:
        return {"commit": core.git("rev-parse", "HEAD"), "dirty": bool(core.git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def code_hashes() -> dict:
    files = sorted(p for p in PACKAGE.glob("*.py"))
    return {f"paper/{p.name}": core.sha(p) for p in files}


def _cross_checks(panels, search, guards: Guards) -> None:
    """Search and answer experiments must refer to the same lock and the same frozen search."""
    locks = {panel.lock_sha256 for panel in panels}
    if search:
        locks.add(search.frozen["inputs_sha256"]["files"][LOCK])
    guards.hard(len(locks) <= 1, "mixed-lock", "the tables were measured under different benchmark locks")
    if not search:
        return
    for panel in panels:
        for run in panel.arms:
            used = (run.generation or {}).get("frozen_search_sha256")
            guards.soft(
                used in (None, search.files[FROZEN]),
                "search-mismatch",
                f"{run.id} was answered with a search other than the frozen one",
            )


def _tables(panels, search, addon, concepts=None) -> list[tables.Table]:
    result = [tables.retrieval(search)] if search else []
    if addon:
        result.append(tables.figure_text(addon, search))
    if concepts:
        result.extend(tables.concept_tables(concepts))
    for panel in panels:
        result.extend(tables.panel_tables(panel))
    return result


def _write(folder: Path, relative: str, text: str, outputs: dict, guards: Guards) -> None:
    """Every output passes the same content screen as `make check-release`."""
    raw = text.encode("utf-8")
    issue = release_guard.content_issue(raw, frozenset())
    guards.hard(issue is None, "unsafe-output", f"{relative} would be blocked for release: {issue}")
    path = folder / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    outputs[relative] = core.digest(raw)


def build(spec_path, out, *, draft: bool = False) -> dict:
    """Verify every named run, then write tables, the evidence chain and provenance.json."""
    guards = Guards(draft)
    out = Path(out).absolute()
    guards.hard(not out.exists(), "output-exists", f"{out.name} already exists. Outputs are never replaced")
    spec = paper_spec.load(spec_path)
    builder = git_state()  # read before the first output can change the working tree
    guards.soft(
        builder["commit"] is not None and builder["dirty"] is False,
        "dirty-builder",
        "the tables are not built from a clean, committed checkout",
    )
    search = load_retrieval(guards) if spec.retrieval else None
    addon = load_figure_text(spec.figure_text_run, search, guards) if spec.figure_text_run else None
    concepts = (
        inputs.load_concepts(spec.concept_dev, search, search.frozen["counts"]["queries"])
        if spec.concept_dev
        else None
    )
    panels = [load_panel(panel, guards) for panel in spec.panels]
    _cross_checks(panels, search, guards)

    out.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(dir=out.parent, prefix=".paper-"))
    try:
        outputs, table_records = {}, {}
        for table in _tables(panels, search, addon, concepts):
            files = {}
            for suffix, render in RENDERERS.items():
                relative = f"tables/{table.id}.{suffix}"
                _write(staged, relative, render(table, draft), outputs, guards)
                files[suffix] = relative
            table_records[table.id] = provenance.table_record(table, files)
        _write(staged, provenance.CHAIN, provenance.evidence_chain(panels), outputs, guards)
        if spec.diagnostics is not None:
            supplement = diagnostics.gather(spec.diagnostics, provenance.panel_records(panels))
            _write(staged, diagnostics.OUTPUT, core.canonical(supplement), outputs, guards)
        record = {
            "schema": provenance.SCHEMA,
            "status": "draft" if draft else "verified",
            "relaxed_guards": guards.relaxed,
            "builder": {**builder, "code_sha256": code_hashes(), "spec_sha256": spec.sha256},
            "inputs_sha256": provenance.input_records(panels, search),
            "panels": provenance.panel_records(panels),
            "runs": provenance.run_records(panels, search, addon, concepts),
            "tables": table_records,
            "evidence_chain": {"file": provenance.CHAIN, "columns": list(provenance.CHAIN_COLUMNS)},
            "outputs_sha256": outputs,
        }
        text = core.canonical(record)
        issue = release_guard.content_issue(text.encode(), frozenset())
        guards.hard(issue is None, "unsafe-output", f"{PROVENANCE} would be blocked for release: {issue}")
        core.write(staged / PROVENANCE, record)
        os.rename(staged, out)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return record


def _stable(record: dict) -> dict:
    """The checkout may have moved on since the build. Code, inputs and outputs may not."""
    builder = {key: value for key, value in record["builder"].items() if key not in ("commit", "dirty")}
    return {**record, "builder": builder}


def check(out, spec_path=None) -> dict:
    """Verify published files against provenance.json. With a spec, also rebuild and compare bytes.

    A public copy may hold fewer files than the build wrote, for example no LaTeX and no evidence
    chain. Every file that is present must match, and every table must be present in some format.
    """
    out = Path(out)
    record = core.read(out / PROVENANCE)
    report = {"status": record["status"], "verified": [], "absent": [], "rebuilt": False}
    for relative, expected in sorted(record["outputs_sha256"].items()):
        path = out / relative
        if not path.is_file():
            report["absent"].append(relative)
        elif core.sha(path) != expected:
            raise GuardError("altered-output", f"{relative} differs from {PROVENANCE}")
        else:
            report["verified"].append(relative)
    if diagnostics.OUTPUT in report["absent"]:
        raise GuardError("missing-output", "The controls and measurement limitations are missing")
    for table_id, table in record["tables"].items():
        if not set(table["files"].values()) & set(report["verified"]):
            raise GuardError("missing-output", f"table {table_id} is listed in {PROVENANCE} but absent")
    if spec_path is None:
        return report
    with tempfile.TemporaryDirectory() as scratch:
        fresh = build(spec_path, Path(scratch) / "rebuild", draft=record["status"] == "draft")
    fresh = _stable(core.loads(core.canonical(fresh)))
    expected = _stable(record)
    changed = sorted(
        key
        for key in expected.keys() | fresh.keys()
        if key not in fresh or key not in expected or fresh[key] != expected[key]
    )
    if changed:
        raise GuardError("rebuild-differs", f"a rebuild from the runs differs in: {changed}")
    report["rebuilt"] = True
    return report


def trace(out, table_id: str, row: str, column: str, question: str | None = None) -> list[str]:
    """Follow one printed cell back to its runs, its questions and, per question, its page regions."""
    out = Path(out)
    record = core.read(out / PROVENANCE)
    table = record["tables"].get(table_id)
    if table is None:
        raise GuardError("unknown-cell", f"no table {table_id}. Tables: {sorted(record['tables'])}")
    if column.isdigit() and 1 <= int(column) <= len(table["columns"]):
        column = table["columns"][int(column) - 1]
    cell = next((c for c in table["cells"] if c["row"] == row and c["column"] == column), None)
    if cell is None:
        raise GuardError("unknown-cell", f"no sourced cell at row {row!r}, column {column!r} of {table_id}")
    lines = [
        f"{table_id} / {row} / {column}: {cell['text']}",
        f"exact value: {core.canonical(cell['value'])}",
    ]
    for source in cell["sources"]:
        file = source["file"]
        where = f"{RUNS}/{source['run_id']}/" if source["run_id"] and file != DEV_RESULTS else ""
        lines.append(f"source: {where}{file} at {source['pointer']}")
    if table_id in ("p2_dev_retrieval", "p2_dev_figure_text", "p2_dev_concepts"):
        return lines + retrieval_trace.trace(cell, record["runs"], question)
    selector = cell["questions"]
    if not selector:
        return lines
    run_id, file = selector["run_id"], selector["file"]
    path = core.ROOT / RUNS / run_id / file
    if not (
        paper_spec.NAME.fullmatch(run_id)
        and run_id.startswith("eval-")
        and file in {"scores.jsonl", "deltas.jsonl", "preferences.jsonl"}
        and path.resolve() == path
        and path.is_file()
        and core.sha(path) == record["runs"][run_id]["files_sha256"][file]
    ):
        raise GuardError("run-integrity", f"{run_id}/{file} is absent or differs from {PROVENANCE}")
    rows = provenance.select(core.rows(path), selector["subset"])
    lines.append(f"questions: {len(rows)} in subset {selector['subset']!r} of {run_id}/{file}")
    if question is None:
        lines += [
            f"  {r['question_id']}\t{r['family_id']}\t{selector['field']}={r.get(selector['field'])}"
            for r in rows
        ]
        return lines
    if question not in {r["question_id"] for r in rows}:
        raise GuardError("unknown-cell", f"{question} is not in the denominator of this cell")
    if not (out / provenance.CHAIN).is_file():
        raise GuardError("missing-output", f"{provenance.CHAIN} is not part of this copy")
    chain = out / provenance.CHAIN
    if chain.is_symlink() or core.sha(chain) != record["outputs_sha256"][provenance.CHAIN]:
        raise GuardError("altered-output", "Changed evidence chain")
    run = record["runs"][run_id]
    sides = (
        {run["baseline"]: "baseline", run["candidate"]: "candidate"}
        if run["kind"] == "compare"
        else {run_id: "system"}
    )
    with chain.open(encoding="utf-8", newline="") as stream:
        links = [
            r
            for r in csv.DictReader(stream, delimiter="\t")
            if r["run_id"] in sides and r["question_id"] == question
        ]
    lines.append(f"evidence chain of {question}: {len(links)} line(s)")
    for link in links:
        region = (
            f"{link['page_id']} box {link['box']} image {link['image_sha256']} doc {link['doc_id']}"
            if link["page_id"]
            else "no region"
        )
        lines.append(
            f"  {sides[link['run_id']]} {link['claim_id']} {link['atom_id']} {link['verdict']}: {region}"
        )
    return lines
