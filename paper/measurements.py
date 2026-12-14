"""Supply provenance-checked aggregates for the results deck and manuscript.

The corpus and assignment summaries were sealed at construction. Loading them
never requires private question text, reviewer comments or the holdout rows.
Performance measurements are optional and must be requested explicitly.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

from eval import core
from eval.core import read, require, sha
from retrieval.records import DB, LOCK, lock_hashes

from . import build
from .guards import Guards
from .inputs import checked, load_concepts
from .runs import load_figure_text, load_retrieval

EDITION = Path(__file__).with_name("edition.json")


def catalogue(root, edition, lock):
    """Count file identities separately from document sequences and page positions."""

    def rows(name, digest):
        with checked(root, name, digest).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream, delimiter="\t"))

    inventory = rows("docs/sources.tsv", edition["sources"])
    kinds = Counter(r["asset_id"].partition(":")[0] for r in inventory)
    documents, families, pages = [
        rows(name, lock[name])
        for name in ("corpus/documents.tsv", "corpus/families.tsv", "corpus/pages.tsv")
    ]
    works = {d["doc_id"]: d for d in documents}
    sequences = defaultdict(list)
    for page in pages:
        sequences[page["doc_id"]].append((int(page["page_num"]), page["rendered_sha256"]))
    require(
        len(works) == len(documents)
        and set(works) == set(sequences)
        and {d["family_id"] for d in documents} == {f["family_id"] for f in families}
        and all(len(seq) == int(works[doc]["page_count"]) for doc, seq in sequences.items()),
        "Inconsistent corpus denominators",
    )
    return {
        "pdfs": kinds["pdf"],
        "source_pages": kinds["webp"],
        "documents": len(documents),
        "families": len(families),
        "placements": len(pages),
        "unique_images": len({p["image_sha256"] for p in pages}),
        "render_sequences": len({tuple(sorted(seq)) for seq in sequences.values()}),
    }


def preparation(root=core.ROOT, edition_path=EDITION):
    edition = read(edition_path)
    require(edition["schema"] == "cardiocite-edition-1", "Unexpected edition")
    lock = lock_hashes(checked(root, LOCK, edition["benchmark"]))
    counts = catalogue(root, edition, lock)
    manifests = {}
    for key, entry in edition["runs"].items():
        name = entry["run"]
        require(Path(name).name == name, "Nested run name")
        meta = read(checked(root, f"runs/{name}/manifest.json", entry["sha256"]))
        require(meta["run_id"] == name and meta["abort"] is None, "Incomplete preparation run")
        manifests[key] = meta

    def summary(key, file="summary.json"):
        meta = manifests[key]
        return read(checked(root, f"runs/{meta['run_id']}/{file}", meta["outputs_sha256"][file]))

    split = summary("split")
    require(
        manifests["split"]["outputs_sha256"]["LOCK.sha256"] == edition["benchmark"],
        "Assignment belongs to another question set",
    )
    for group in ("dev", "test", "overall"):
        item = split[group]
        require(
            item["formulations"] == 2 * item["pairs"] == 2 * sum(item["pairs_by_origin"].values())
            and item["pairs"] - item["primary_pairs"] == item["pairs_by_origin"]["gap"],
            "Inconsistent question pairs",
        )
    for k in ("families", "pairs", "formulations", "primary_pairs"):
        require(split["dev"][k] + split["test"][k] == split["overall"][k], "Unexpected split total")

    captions, lettering = summary("captions"), summary("lettering")
    require(lettering["retrieval_only"] is True, "Figure reading must stay separate")
    index = summary("index", "index.json")
    db_hash = manifests["captions"]["outputs_sha256"]["corpus.sqlite"]
    require(
        index["source"]["files"][DB] == db_hash and index["source"]["files"][LOCK] == edition["benchmark"],
        "Index is not from this edition",
    )
    indexed = index["counts"]
    require(
        counts["placements"] == indexed["pages"] == captions["counts"]["pages"]
        and counts["unique_images"] == indexed["distinct_images"]
        and counts["documents"] == indexed["documents"]
        and split["dev"]["formulations"] == indexed["queries"]
        and indexed["units"]["caption"]
        == lettering["counts"]["placements"]
        == captions["counts"]["placements"]
        == sum(captions["origins"].values()),
        "Preparation and search population differ",
    )
    sample = summary("quality", "selection.json")
    codes = {
        Path(p).stem for p in manifests["quality"]["outputs_sha256"] if "/" in p and p.endswith(".json")
    }
    reviews = [
        row for name, digest in edition["reviews"].items() for row in core.rows(checked(root, name, digest))
    ]
    require(
        len(reviews) == sample["drawn"] == len(codes) and {r["code"] for r in reviews} == codes,
        "Missing or duplicate review",
    )
    quality = {
        "pages": sample["drawn"],
        "documents": sample["documents"],
        "checks": sum(len(r["checks"]) for r in reviews),
        "verdicts": dict(Counter(r["verdict"] for r in reviews)),
    }
    pilot = summary("pilot", "stats.json")
    return {
        "catalogue": counts,
        "split": split,
        "quality": quality,
        "captions": captions,
        "lettering": lettering,
        "pilot": pilot,
        "index": indexed,
        "edition_sha256": sha(edition_path),
        "lock_sha256": edition["benchmark"],
        "index_sha256": manifests["index"]["outputs_sha256"]["index.json"],
    }


def load_panel(values, key, info):
    """Load only score and comparison summaries named by verified provenance."""
    panel = info["panels"][key]
    split = panel["split"]
    target = {}
    for role in ("arms", "comparisons"):
        target[role] = {}
        for name, run in panel[role].items():
            item = info["runs"][run]
            result = read(
                checked(core.ROOT, f"runs/{run}/summary.json", item["files_sha256"]["summary.json"])
            )
            if role == "arms":
                require(result["n"] == values["split"][split]["formulations"], "Unexpected denominator")
            target[role][name] = result
    values[key] = target


def extra_search(values, search, supplement=None):
    """Attach the prespecified secondary contrasts when their source runs are present."""
    if not search.evaluation_run_checked:
        return
    frozen = search.frozen

    def load_file(name, filename, digest):
        require(Path(name).name == name, "Invalid source run")
        path = checked(core.ROOT, f"runs/{name}/{filename}", digest)
        if path.suffix == ".json":
            return read(path)
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream, delimiter="\t"))

    values["retrieval"]["paired"] = load_file(frozen["run_id"], "paired.tsv", frozen["paired_sha256"])
    require(len(values["retrieval"]["paired"]) == 15, "Incomplete diagnostic contrasts")
    if supplement:
        outputs = supplement.manifest["outputs_sha256"]
        values["figure_coverage"] = load_file(supplement.name, "coverage.json", outputs["coverage.json"])
        values["figure_paired"] = load_file(supplement.name, "paired.tsv", outputs["paired.tsv"])


def concept_results(entry, search, edition):
    return load_concepts(entry, search, edition["split"]["dev"]["formulations"]).aggregate()


def _orig_run(run_name: str) -> str:
    """Resolve P5-v2 offline rescore runs back to the original sealed P5-v1 run name."""
    meta = read(core.ROOT / "runs" / run_name / "manifest.json")
    return meta.get("parameters", {}).get("rescore_from", run_name)


def development(values, tables, spec):
    """The full dev matrix is secondary and has one deliberate cross-commit reuse."""
    from .register import panel

    require("selection" in values, "The original three-way model screen is required")
    status = build.check(tables, spec)
    meta = read(tables / build.PROVENANCE)
    relaxed = [g["code"] for g in meta["relaxed_guards"]]
    is_v2_clean = status["status"] == "verified" and not relaxed
    is_v1_reuse = status["status"] == "draft" and relaxed == ["mixed-commits"]
    require(
        status["rebuilt"] and not status["absent"] and (is_v2_clean or is_v1_reuse),
        "Unexpected development working-copy exceptions",
    )
    spec_panels = read(spec)["panels"]
    reg_panel = panel("dev")
    require(len(spec_panels) == 1 and set(meta["panels"]) == {"dev"}, "Unregistered development supplement")
    spec_dev = spec_panels[0]
    if not is_v2_clean:
        require(spec_dev == reg_panel, "Unregistered development supplement")
    else:
        require(
            [a["id"] for a in spec_dev["arms"]] == [a["id"] for a in reg_panel["arms"]]
            and [c["id"] for c in spec_dev["comparisons"]] == [c["id"] for c in reg_panel["comparisons"]]
            and all(
                _orig_run(a["run"]) == b["run"]
                for a, b in zip(spec_dev["arms"], reg_panel["arms"], strict=True)
            ),
            "Unregistered development supplement",
        )
    recorded = meta["panels"]["dev"]
    selection = values["selection"]
    open_s3_orig = _orig_run(recorded["arms"]["open_s3"])
    require(
        recorded["lock_sha256"] == values["lock_sha256"]
        and recorded["split"] == "dev"
        and "runs/" + open_s3_orig == selection["candidates"][selection["selected"]]["score_run"],
        "Development did not reuse the selected run",
    )
    if not is_v2_clean:
        commits = {key: meta["runs"][name]["commit"] for key, name in recorded["arms"].items()}
        common = {c for name, c in commits.items() if name != "open_s3"}
        require(
            len(common) == 1 and commits["open_s3"] not in common,
            "Only the selected development run may originate in the screening commit",
        )
    load_panel(values, "dev", meta)
    values["dev_provenance_sha256"] = sha(tables / build.PROVENANCE)


def performance(values, tables, spec):
    """Integrate only complete paper builds whose input and output checks passed."""
    checks = build.check(tables, spec)
    require(
        checks["status"] == "verified" and checks["rebuilt"] and not checks["absent"],
        "Use the full, rebuilt paper edition",
    )
    info = read(tables / build.PROVENANCE)
    require(not info["relaxed_guards"], "Incomplete measurement set")
    if "diagnostics.json" in info["outputs_sha256"]:
        supplement = tables / "diagnostics.json"
        require(sha(supplement) == info["outputs_sha256"][supplement.name], "Changed controls")
        values["diagnostics"] = read(supplement)
    if "retrieval/FROZEN.yaml" in info["inputs_sha256"]:
        search = load_retrieval(Guards())
        frozen = search.frozen
        require(
            frozen["inputs_sha256"]["files"][LOCK] == values["lock_sha256"]
            and frozen["counts"] == values["index"]
            and frozen["index_sha256"] == values["index_sha256"],
            "Unexpected retrieval index",
        )
        values["retrieval"] = {
            "selected": frozen["selected"],
            "channels": frozen["channels"],
            "rows": list(search.rows.values()),
        }
        addon = read(spec).get("retrieval", {}).get("figure_text_run")
        supplement = None
        if addon:
            supplement = load_figure_text(addon, search, Guards())
            values["supplement"] = list(supplement.rows)
        extra_search(values, search, supplement)
        if entry := read(EDITION).get("concept_dev"):
            require(sha(EDITION) == values["edition_sha256"], "Study edition changed")
            source = read(spec).get("retrieval", {}).get("concept_dev")
            require(source is None or source == entry, "Table and deck concept runs differ")
            values["concept_dev"] = concept_results(entry, search, values)
    for key, panel in info["panels"].items():
        require(
            key in {"dev_screen", "test"} and panel["lock_sha256"] == values["lock_sha256"],
            "Unexpected paper panel",
        )
        split = "dev" if key == "dev_screen" else "test"
        require(panel["split"] == split, "Unexpected panel split")
        load_panel(values, key, info)
    if "dev_screen" in values:
        from agent.harness import config
        from agent.screen_dev import SELECTED

        selection = config.load_yaml(SELECTED)
        for key, run in info["panels"]["dev_screen"]["arms"].items():
            candidate = selection["candidates"][key]
            orig = _orig_run(run)
            summary_digest = (
                info["runs"][run]["files_sha256"]["summary.json"]
                if orig == run
                else sha(core.ROOT / "runs" / orig / "summary.json")
            )
            require(
                candidate["score_run"] == f"runs/{orig}"
                and candidate["summary_sha256"] == summary_digest,
                "Changed candidate ranking",
            )
        values["selection"] = {
            k: selection[k] for k in ("selected", "ranking", "ranking_invariant", "candidates")
        }
    values["provenance_sha256"] = sha(tables / build.PROVENANCE)


def load(tables: Path | None = None, spec: Path | None = None) -> dict:
    require((tables is None) == (spec is None), "Pass the tables and their specification together")
    results = preparation()
    if tables:
        performance(results, tables, spec)
    return results
