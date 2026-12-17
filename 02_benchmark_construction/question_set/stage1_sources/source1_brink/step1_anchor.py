"""S6 · Stage 1 · Source 1 BRINK · Step 1 of 3 · Anchor each BRINK row to a guideline statement (299 → 188).

Input:  data/val_cleaned_final_with_complexity.tsv (299 BRINK rows) and data/guidelinekg/GuideLineKG_step5.zip
Output: <out>/resolved_candidates.jsonl (188 candidates), discarded.jsonl, summary.json
Run:    python -m step1.s6_question_set.stage1_sources.source1_brink.step1_anchor --out build/brink

Resolve raw BRINK question rows against a local GuideLineKG Step 5 archive.

Each raw row names graph nodes by ID. This stage maps every ID to its text unit,
page and document and discards rows that cannot be mapped. No model calls.
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import hashlib
import json
import os
import pathlib
import re
import tempfile
import zipfile
from contextlib import closing
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[4]
NAME = "val_cleaned_final_with_complexity.tsv"
TSV_PATH = pathlib.Path(__file__).resolve().parent / "data" / NAME
ZIP_PATH = ROOT / "data/guidelinekg/GuideLineKG_step5.zip"

# These digests bind this offline adapter to the exact input of the study run.
# Changing the graph or the questions calls for a new edition.
EXPECTED = {
    "input_tsv_sha256": "5c2247ceeafef00134d749bf9d8f7a57186316cb4769b0245292bd4a8a14d192",
    "input_kg_zip_sha256": "3b627a2d2a01cfa304705300be0b6426582aead364acb18c3053110499e6042e",
    "resolved_candidates.jsonl": "d0a724d088925db6bd31bca5a3bac4446d4d73a1c08b95550e5ebd3e8a7a13ae",
    "discarded.jsonl": "a5e84eabfd0d5b06331608de65d44c904559182d616b87ad3cfcf8cab0546092",
    "summary.json": "6570a623332e7c8699fd4895d243d33f479d805e5db9ee8c005a73a3ad3855d5",
}

# The TSV contains both SHA-addressed page units and document-key units. Only
# match known node forms. An arbitrary slash in the prose is not a graph edge.
UNIT_NODE_RE = re.compile(r"((?:su_[0-9a-f]{64}_p\d+|[a-z0-9][a-z0-9-]+_n\d+))/((?:tu|na|e|gr|sg)_\d+)")

# These answers identify graph properties. Keep those rows in a separate
# ledger so that every rejection can be traced to its original TSV entry.
SCHEMA_DISCARD_ANSWERS = {
    "PRESENT",
    "ABSENT",
    "NOT_A_RECOMMENDATION",
    "NOT_STATED",
    "CONDITION_OR_FINDING",
    "PROCEDURE_OR_INTERVENTION",
    "MEDICATION",
    "ASSESS",
    "type_of_chemical_entity",
}


def parse_list_field(raw: str) -> list[str]:
    """Read list-shaped TSV cells without executing expressions. A scalar stays a single label."""
    try:
        val = ast.literal_eval(raw)
        if isinstance(val, list):
            return [str(x) for x in val]
        return [str(val)]
    except (ValueError, SyntaxError):
        return [raw]


def sha256_file(path: pathlib.Path) -> str:
    """Stream input bytes, including ZIP metadata and member order."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class GuideLineKGIndex:
    """Map BRINK IDs to the original level-4 JSON without unpacking the graph.

    A compact lookup resolves IDs based on a publication key and unit number.
    Page units retain their full source digest. Load their JSON only on demand.
    """

    def __init__(self, zip_path: pathlib.Path) -> None:
        self.zf = zipfile.ZipFile(zip_path)
        self.l4_map: dict[str, str] = {}
        self.lu_by_doc_n: dict[str, str] = {}
        self._cache: dict[str, dict[str, Any]] = {}

        # Two homonymous nodes in different ZIP subdirectories would otherwise
        # make the result depend silently on the archive's member order.
        try:
            self._index()
        except BaseException:
            self.close()
            raise

    def _index(self) -> None:
        for name in self.zf.namelist():
            if "/level4-json/" in name and name.endswith(".json"):
                stem = name.rsplit("/", 1)[-1][:-5]
                if stem in self.l4_map:
                    raise ValueError(f"Duplicate level-4 unit {stem}")
                self.l4_map[stem] = name
                if stem.startswith("lu_"):
                    obj = json.loads(self.zf.read(name).decode("utf-8"))
                    dk = obj.get("source", {}).get("document_key") or ""
                    npart = stem.rsplit("_", 1)[-1]
                    if dk:
                        key = f"{dk}_{npart}"
                        if key in self.lu_by_doc_n:
                            raise ValueError(f"Duplicate document key {key}")
                        self.lu_by_doc_n[key] = stem
                    self._cache[stem] = obj

    def close(self) -> None:
        self.zf.close()

    def map_unit(self, unit_id: str) -> str | None:
        # Prefer direct keys. An abbreviated publication key is usable only
        # when the numbered unit can be identified without a tie.
        if unit_id in self.l4_map:
            return unit_id
        if unit_id in self.lu_by_doc_n:
            return self.lu_by_doc_n[unit_id]
        if "_n" in unit_id:
            pref, npart = unit_id.rsplit("_", 1)
            choices = {
                v for k, v in self.lu_by_doc_n.items() if k.endswith("_" + npart) and k.startswith(pref)
            }
            if len(choices) > 1:
                raise ValueError(f"Ambiguous graph key {unit_id}")
            return next(iter(choices), None)
        return None

    def get_unit(self, unit_id: str) -> tuple[str | None, dict[str, Any] | None]:
        mapped = self.map_unit(unit_id)
        if not mapped:
            return None, None
        if mapped not in self._cache:
            self._cache[mapped] = json.loads(self.zf.read(self.l4_map[mapped]).decode("utf-8"))
        return mapped, self._cache[mapped]

    def resolve_node(self, unit_id: str, node_id: str) -> dict[str, Any] | None:
        """Return the enclosing text and source along with the requested node.

        Entity numbers are local to the text unit. Rebuild the entity map
        inside the loop so a reused ID never borrows a label from another unit.
        The downstream auditor verifies grade links and checks the page itself.
        """
        mapped, obj = self.get_unit(unit_id)
        if not obj:
            return None
        src = obj.get("source", {})
        for tu in obj.get("text_units", []):
            emap = {
                e["entity_id"]: {
                    "label": e.get("surface_form")
                    or e.get("canonical_name")
                    or e.get("text")
                    or e["entity_id"],
                    "entity_type": e.get("entity_type"),
                }
                for e in tu.get("entities", [])
                if "entity_id" in e
            }
            if tu.get("text_unit_id") == node_id:
                return {
                    "kind": "text_unit",
                    "mapped_unit_id": mapped,
                    "text_unit_id": tu.get("text_unit_id"),
                    "verbatim_text": (tu.get("verbatim_text") or "").strip(),
                    "source_grade_records": tu.get("source_grade_records", []),
                    "normative_assertions": tu.get("normative_assertions", []),
                    "entities": emap,
                    "source": src,
                }
            for na in tu.get("normative_assertions", []):
                if na.get("assertion_id") == node_id:
                    return {
                        "kind": "normative_assertion",
                        "mapped_unit_id": mapped,
                        "text_unit_id": tu.get("text_unit_id"),
                        "assertion_id": node_id,
                        "verbatim_text": (tu.get("verbatim_text") or "").strip(),
                        "direction": na.get("direction"),
                        "deontic_force": na.get("deontic_force"),
                        "recommendation_status": na.get("recommendation_status"),
                        "populations": [
                            emap.get(i, {"label": i})["label"] for i in na.get("population_entity_ids", [])
                        ],
                        "conditions": [
                            emap.get(i, {"label": i})["label"] for i in na.get("condition_entity_ids", [])
                        ],
                        "targets": [
                            emap.get(i, {"label": i})["label"] for i in na.get("target_entity_ids", [])
                        ],
                        "exceptions": [
                            emap.get(i, {"label": i})["label"] for i in na.get("exception_entity_ids", [])
                        ],
                        "source_grade_records": tu.get("source_grade_records", []),
                        "source": src,
                    }
            for e in tu.get("entities", []):
                if e.get("entity_id") == node_id:
                    return {
                        "kind": "entity",
                        "mapped_unit_id": mapped,
                        "text_unit_id": tu.get("text_unit_id"),
                        "entity_id": node_id,
                        "label": e.get("surface_form")
                        or e.get("canonical_name")
                        or e.get("text")
                        or node_id,
                        "entity_type": e.get("entity_type"),
                        "verbatim_text": (tu.get("verbatim_text") or "").strip(),
                        "source": src,
                    }
            for sg in tu.get("source_grade_records", []):
                if sg.get("grade_record_id") == node_id or sg.get("id") == node_id:
                    return {
                        "kind": "source_grade_record",
                        "mapped_unit_id": mapped,
                        "text_unit_id": tu.get("text_unit_id"),
                        "verbatim_text": (tu.get("verbatim_text") or "").strip(),
                        "grade_record": sg,
                        "source": src,
                    }
        return None


def resolve(rows, kg, inputs):
    """Classify every source row once, retaining the order used to assign first occurrences."""
    candidates: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    seen_text_keys: dict[tuple[str, str, str], str] = {}

    stats: dict[str, Any] = {
        **inputs,
        "total_rows": len(rows),
        "discard_reasons": collections.Counter(),
        "candidate_categories": collections.Counter(),
        "unique_candidate_categories": collections.Counter(),
        "hop_scopes": collections.Counter(),
        "docs": collections.Counter(),
        "pages": set(),
    }

    for row in rows:
        q_raw = row["question"]
        answers = parse_list_field(row["answer"])
        ans0 = answers[0] if answers else ""
        q_matches = UNIT_NODE_RE.findall(q_raw)
        a_matches = UNIT_NODE_RE.findall(row["answer"])

        if not q_matches:
            reason = "ontology_trivia" if ans0 == "type_of_chemical_entity" else "underdetermined_no_unit"
            stats["discard_reasons"][reason] += 1
            discarded.append({"brink_id": row["id"], "reason": reason, "row": row})
            continue

        if ans0 in SCHEMA_DISCARD_ANSWERS:
            reason = f"schema_meta_{ans0}"
            stats["discard_reasons"][reason] += 1
            discarded.append({"brink_id": row["id"], "reason": reason, "row": row})
            continue

        # Resolve the first question node here. The later graph audit inspects
        # all grounded triples before admitting a statement for verbalization.
        u_q, n_q = q_matches[0]
        res_q = kg.resolve_node(u_q, n_q)
        if not res_q:
            stats["discard_reasons"]["unresolved_q_node"] += 1
            discarded.append({"brink_id": row["id"], "reason": "unresolved_q_node", "row": row})
            continue

        # Resolve answer entity if answer is an entity ID
        resolved_answers: list[dict[str, Any]] = []
        if a_matches:
            for u_a, n_a in a_matches:
                res_a = kg.resolve_node(u_a, n_a)
                if res_a and res_a["kind"] == "entity":
                    resolved_answers.append({"label": res_a["label"], "entity_type": res_a["entity_type"]})
                else:
                    resolved_answers.append({"label": f"{u_a}/{n_a}", "entity_type": None})
        else:
            for a in answers:
                resolved_answers.append({"label": a, "entity_type": None})

        # Graph edges and supporting statements are different quantities.
        # Record the spread over pages and works here. The number of required
        # statements is checked downstream.
        g_units = {u for u, _ in UNIT_NODE_RE.findall(row["grounding"])}
        g_docs: set[str] = set()
        g_pages: set[str] = set()
        for gu in g_units:
            _, gobj = kg.get_unit(gu)
            if gobj:
                gsrc = gobj.get("source", {})
                if gsrc.get("document_sha256"):
                    g_docs.add(gsrc["document_sha256"])
                for pid in gsrc.get("page_ids", []):
                    g_pages.add(pid)

        if len(g_docs) > 1:
            scope = f"{row['hops']}hop_cross_doc"
        elif len(g_pages) > 1:
            scope = f"{row['hops']}hop_cross_page_same_doc"
        else:
            scope = f"{row['hops']}hop_same_page"
        stats["hop_scopes"][scope] += 1

        if "ClassOfRecommendation" in ans0 or "LevelOfEvidence" in ans0:
            category = "A_grade_class_or_loe"
        elif a_matches or "__" in ans0:
            category = "B_clinical_entity"
        elif ans0 in {"FOR", "AGAINST", "NEUTRAL"}:
            category = f"C_direction_{ans0}"
        else:
            category = "other"

        src = res_q["source"]
        doc_sha = src.get("document_sha256") or ""
        doc_key = src.get("document_key") or ""
        page_ids = src.get("page_ids") or []
        vtxt = res_q.get("verbatim_text") or ""

        # The prefix comparison is a heuristic. Mark possible repeats and pass
        # them to the stricter statement audit instead of discarding them.
        dedup_key = (doc_sha, category, vtxt[:160])
        is_duplicate = dedup_key in seen_text_keys
        if not is_duplicate:
            seen_text_keys[dedup_key] = row["id"]
            stats["unique_candidate_categories"][category] += 1

        stats["candidate_categories"][category] += 1
        stats["docs"][doc_key or doc_sha] += 1
        for pid in page_ids:
            stats["pages"].add(pid)

        candidates.append(
            {
                "brink_id": row["id"],
                "rule_index": row["rule_index"],
                "hops": int(row["hops"]),
                "complexity": row["complexity"],
                "hop_scope": scope,
                "category": category,
                "is_duplicate_text": is_duplicate,
                "duplicate_of_brink_id": seen_text_keys[dedup_key] if is_duplicate else None,
                "doc_id": doc_sha,
                "document_key": doc_key,
                "page_ids": page_ids,
                "page_numbers": src.get("page_numbers") or [],
                "raw_question": q_raw,
                "raw_answer": answers,
                "resolved_answers": resolved_answers,
                "rule": row["rule"],
                "resolved_node": {
                    k: v
                    for k, v in res_q.items()
                    if k not in {"source", "entities", "normative_assertions"}
                },
            }
        )

    summary = {
        **{
            k: v
            for k, v in stats.items()
            if k
            not in {
                "discard_reasons",
                "candidate_categories",
                "unique_candidate_categories",
                "hop_scopes",
                "docs",
                "pages",
            }
        },
        "candidates_total": len(candidates),
        "candidates_unique_text": sum(stats["unique_candidate_categories"].values()),
        "discarded_total": len(discarded),
        "unique_documents": len(stats["docs"]),
        "unique_pages": len(stats["pages"]),
        "candidate_categories": dict(stats["candidate_categories"]),
        "unique_candidate_categories": dict(stats["unique_candidate_categories"]),
        "hop_scopes": dict(stats["hop_scopes"]),
        "discard_reasons": dict(stats["discard_reasons"]),
        "top_documents": stats["docs"].most_common(15),
    }
    if len(candidates) + len(discarded) != len(rows):
        raise ValueError("BRINK accounting mismatch")
    return candidates, discarded, summary


def build(tsv: pathlib.Path, graph: pathlib.Path, out: pathlib.Path, *, study: bool = False):
    """Write all products together in a fresh directory, or leave no published output.

    The reference hashes cover both inputs and all three deterministic products.
    Set study=True for exact replay. For a new corpus pass its own input files and
    retain a separate destination. No network access or GPU is required.
    """
    tsv = tsv.resolve(strict=True)
    graph = graph.resolve(strict=True)
    if os.path.lexists(out):
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    # Logical paths are the labels used in the original summary. Keep machine-
    # specific absolute paths and personal folder names out of the result.
    inputs = {
        "input_tsv": "build/brink_raw/" + tsv.name,
        "input_tsv_sha256": sha256_file(tsv),
        "input_kg_zip": "build/guidelinekg/" + graph.name,
        "input_kg_zip_sha256": sha256_file(graph),
    }
    if study:
        for name in ("input_tsv_sha256", "input_kg_zip_sha256"):
            if inputs[name] != EXPECTED[name]:
                raise ValueError(f"Study input mismatch: {name}")
        inputs["input_tsv"] = "build/brink_raw/" + NAME
        inputs["input_kg_zip"] = "build/guidelinekg/GuideLineKG_step5.zip"

    with tsv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"id", "question", "answer", "rule", "rule_index", "grounding", "complexity", "hops"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Missing BRINK input columns")
        rows = list(reader)
    if not rows or any(not r["id"] for r in rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct nonempty BRINK row IDs")
    with closing(GuideLineKGIndex(graph)) as kg:
        candidates, discarded, summary = resolve(rows, kg, inputs)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = pathlib.Path(tmp) / "resolved"
        stage.mkdir(mode=0o700)
        # Serialization is part of the transfer contract. Sorting object keys
        # here would change the exact input digest of the candidate pipeline.
        for name, data in (("resolved_candidates.jsonl", candidates), ("discarded.jsonl", discarded)):
            with (stage / name).open("x", encoding="utf-8", newline="\n") as f:
                for record in data:
                    print(json.dumps(record, ensure_ascii=False), file=f)
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        if study:
            for path in stage.iterdir():
                if sha256_file(path) != EXPECTED[path.name]:
                    raise ValueError(f"Study result mismatch: {path.name}")
        stage.rename(out)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=pathlib.Path, default=TSV_PATH, help="Raw BRINK question table")
    parser.add_argument("--graph", type=pathlib.Path, default=ZIP_PATH, help="GuideLineKG Step 5 archive")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Fresh private output directory")
    parser.add_argument("--study", action="store_true", help="Require exact study input and output hashes")
    args = parser.parse_args()
    result = build(args.tsv, args.graph, args.out, study=args.study)
    print(json.dumps({key: result[key] for key in ("total_rows", "candidates_total", "discarded_total")}))


if __name__ == "__main__":
    os.umask(0o077)
    main()
