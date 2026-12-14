"""Verify the reporting inputs shared by tables, presentation and private report."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from eval import core
from eval.core import read, require, sha


@dataclass(frozen=True)
class Concepts:
    name: str
    manifest: dict
    rows: tuple[dict, ...]
    coverage: dict
    manifest_sha256: str

    def aggregate(self):
        return {"rows": list(self.rows), "coverage": self.coverage, "manifest_sha256": self.manifest_sha256}


def checked(root: Path, relative: str, expected: str) -> Path:
    path = root / relative
    require(
        not Path(relative).is_absolute()
        and path.resolve() == path
        and path.is_relative_to(root)
        and sha(path) == expected,
        f"Changed source {relative}",
    )
    return path


def load_concepts(entry, search, expected_queries):
    """Check the separate development diagnostic without adding a candidate to P2."""
    name = entry["run"]
    require(name.startswith("search-concept-diagnostic-") and Path(name).name == name, "Wrong concept run")
    base = f"runs/{name}/"
    meta = read(checked(core.ROOT, base + "manifest.json", entry["sha256"]))
    params, hashes = meta["parameters"], meta["inputs_sha256"]
    selected = search.frozen["selected"]
    require(
        meta["phase"] == "concept-diagnostic"
        and meta["abort"] is None
        and meta["run_id"] == name
        and meta["seed"] == 20261213
        and params["phase"] == "dev"
        and params["eligible_for_selection"] is False
        and params["selected"] == selected
        and params["rrf_k"] == 60
        and params["bootstrap"] == 10000
        and hashes["source"] == search.frozen["inputs_sha256"]
        and hashes["frozen"] == search.files["retrieval/FROZEN.yaml"]
        and hashes["protocol"] == sha(core.ROOT / "protocols/umls-dev.sha256"),
        "Concept diagnostic belongs to a different study",
    )

    def source(filename):
        return checked(core.ROOT, base + filename, meta["outputs_sha256"][filename])

    coverage = read(source("coverage.json"))
    with source("scores.tsv").open(encoding="utf-8", newline="") as stream:
        scores = list(csv.DictReader(stream, delimiter="\t"))
    groups = ("all", "text", "figure")
    arms = ("frozen", "umls", "frozen+umls")
    rows = {(r["method"], r["stratum"]): r for r in scores}
    require(
        len(scores) == len(rows) == 9 and set(rows) == {(m, k) for k in groups for m in arms},
        "Incomplete concept table",
    )
    for group in groups:
        anchor = search.rows[selected, group]
        require(
            all(
                anchor[k] == rows["frozen", group][k]
                for k in ("n", "families", "recall_1", "recall_3", "recall_10", "complete_10", "mrr")
            ),
            "Baseline differs from primary search",
        )
        for arm in arms:
            row = rows[arm, group]
            require(
                row["reference"] == selected
                and row["n"] == anchor["n"]
                and row["families"] == anchor["families"]
                and abs(float(row["delta_10"]) - float(row["recall_10"]) + float(anchor["recall_10"]))
                < 1e-10,
                "Inconsistent supplementary contrast",
            )
    require(
        coverage["all"]["questions"] == expected_queries
        and coverage["answerable"]["questions"] == int(rows["frozen", "all"]["n"])
        and coverage["gap"]["questions"] + coverage["answerable"]["questions"]
        == coverage["all"]["questions"]
        and all(
            0 <= c["with_posting"] <= c["with_cui"] <= c["with_mention"] <= c["questions"]
            for c in coverage.values()
        ),
        "Inconsistent concept coverage",
    )
    return Concepts(name, meta, tuple(scores), coverage, entry["sha256"])
