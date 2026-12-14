"""provenance.json and the evidence chain behind every printed cell.

The chain from slide 20 is: paper cell -> run_id -> question_id -> claim_id -> page_id + box ->
image_sha256 -> doc_id (plus source_sha256 for collected PDFs). provenance.json holds the first
two links and a selector for the questions. evidence_chain.tsv holds the remaining links as
identifiers and digests only. It contains no question, answer, page or judge text.
"""

from __future__ import annotations

import csv
import io
from dataclasses import asdict

from eval import core

from .render import cell_text
from .runs import LOCK, RUNS, FigureText, Panel, Retrieval
from .tables import Table

SCHEMA = "cardiocite-paper-provenance-v1"
CHAIN = "evidence_chain.tsv"
CHAIN_COLUMNS = (
    "run_id", "question_id", "claim_id", "atom_id", "verdict", "cited_pages", "page_id", "box",
    "image_sha256", "doc_id", "source_sha256", "page_num", "printed_page",
)  # fmt: skip


def table_record(table: Table, files: dict[str, dict]) -> dict:
    cells = []
    for key, row in table.rows:
        for column, cell in zip(table.columns, row, strict=True):
            if not cell.sources:
                continue  # a printed label carries no measurement
            cells.append(
                {
                    "row": key,
                    "column": column,
                    "text": cell_text(cell),
                    "value": cell.value,
                    "flags": sorted(cell.flags),
                    "sources": [asdict(source) for source in cell.sources],
                    "questions": cell.questions,
                }
            )
    return {
        "title": table.title,
        "caption": table.caption,
        "notes": table.footnotes(),
        "columns": table.columns,
        "rows": [key for key, _ in table.rows],
        "files": files,
        "cells": cells,
    }


def _run_record(run, kind: str, panel: Panel, files: tuple[str, ...]) -> dict:
    manifest, params = run.manifest, run.manifest["parameters"]
    record = {
        "kind": kind,
        "panel": panel.spec.id,
        "id": run.id,
        "split": params["split"],
        "logical_run_id": manifest["logical_run_id"],
        "version": manifest["version"],
        "commit": manifest["commit"],
        "dirty": manifest["dirty"],
        "seed": manifest["seed"],
        "protocol_sha256": manifest["protocol_sha256"],
        "started": manifest["started"],
        "finished": manifest["finished"],
        "seconds": manifest["seconds"],
        "hardware": manifest["hardware"],
        "manifest_sha256": core.sha(core.ROOT / RUNS / run.name / "manifest.json"),
        "files_sha256": {name: manifest["outputs_sha256"][name] for name in files},
        "judge": {
            "registered": params["judge_provider"],
            "fallback": params["judge_fallback"],
            "switch": params["judge_switch"],
            "observed": manifest.get("models"),
        },
        "complete_judgments": run.summary["complete_judgments"],
        "human_calibration": run.summary["human_calibration"],
    }
    if kind == "score":
        record["generator"] = {"model": run.summary["generator"], **run.summary["generator_metadata"]}
        record["generation"] = run.generation
    else:
        record["baseline"], record["candidate"] = run.baseline.name, run.candidate.name
    return record


def run_records(
    panels: list[Panel], search: Retrieval | None, addon: FigureText | None, concepts=None
) -> dict:
    records = {}
    for panel in panels:
        for run in panel.arms:
            records[run.name] = _run_record(
                run, "score", panel, ("summary.json", "scores.jsonl", "scores.tsv")
            )
        for run in panel.comparisons:
            files = ("summary.json", "deltas.jsonl") + (("preferences.jsonl",) if run.skills else ())
            records[run.name] = _run_record(run, "compare", panel, files)
    if search:
        frozen = search.frozen
        records[frozen["run_id"]] = {
            "kind": "p2-evaluate",
            "split": "dev",
            "freeze_run": frozen["freeze_run"],
            "manifest_sha256": frozen["evaluation_manifest_sha256"],
            "files_sha256": {
                "scores.tsv": frozen["dev_results_sha256"],
                "paired.tsv": frozen["paired_sha256"],
            },
            "published_as": search.files,
            "checked_against_local_run": search.evaluation_run_checked,
        }
    for kind, supplement in (("p2-figure-text", addon), ("p2-concepts", concepts)):
        if supplement is None:
            continue
        manifest = supplement.manifest
        records[supplement.name] = {
            "kind": kind,
            "split": "dev",
            "commit": manifest["commit"],
            "seed": manifest["seed"],
            "started": manifest["started"],
            "finished": manifest["finished"],
            "seconds": manifest["seconds"],
            "manifest_sha256": core.sha(core.ROOT / RUNS / supplement.name / "manifest.json"),
            "files_sha256": manifest["outputs_sha256"],
        }
    return records


def panel_records(panels: list[Panel]) -> dict:
    return {
        panel.spec.id: {
            "split": panel.spec.split,
            "title": panel.spec.title,
            "lock_sha256": panel.lock_sha256,
            "plan": {"path": panel.spec.plan, "sha256": panel.plan_sha256} if panel.spec.plan else None,
            "arms": {run.id: run.name for run in panel.arms},
            "comparisons": {run.id: run.name for run in panel.comparisons},
            "other_test_attempts": {
                key: list(names) for key, names in panel.other_attempts.items() if names
            },
            "disclosed_attempts": panel.spec.disclosed_attempts,
        }
        for panel in panels
    }


def input_records(panels: list[Panel], search: Retrieval | None) -> dict:
    files = dict(search.files) if search else {}
    if panels:
        files[LOCK] = panels[0].lock_sha256
    return dict(sorted(files.items()))


# ---------------------------------------------------------------------------------------------
# Evidence chain
# ---------------------------------------------------------------------------------------------


def evidence_chain(panels: list[Panel]) -> str:
    """One line per judged atom and located region. An atom without a region keeps one line."""
    out = io.StringIO()
    writer = csv.DictWriter(out, CHAIN_COLUMNS, delimiter="\t", lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for panel in panels:
        for run in panel.arms:
            for row in run.rows:
                for atom in (row.get("evidence_result") or {}).get("atoms", []):
                    link = {
                        "run_id": run.name,
                        "question_id": row["question_id"],
                        "claim_id": atom["claim_id"],
                        "atom_id": atom["atom_id"],
                        "verdict": atom["verdict"],
                        "cited_pages": " ".join(atom["pages"]),
                    }
                    for region in atom["regions"] or [{}]:
                        box = core.canonical(region["box"]) if region else None
                        writer.writerow({**link, **region, "box": box})
    return out.getvalue()


def select(rows: list[dict], subset: str) -> list[dict]:
    """The question subsets used by the tables: all, answerable, gaps or answerable:<audience>."""
    group, _, audience = subset.partition(":")
    keep = {
        "all": lambda r: True,
        "answerable": lambda r: r["answerable"],
        "gaps": lambda r: not r["answerable"],
    }
    return [row for row in rows if keep[group](row) and (not audience or row["audience"] == audience)]
