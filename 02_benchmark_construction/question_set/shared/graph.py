"""Shared access to the knowledge graph (GuideLineKG Level-4 JSON and step-3 N-Triples) and the page OCR.

Used by all four question sources and by the closed-book grader. Read-only, no model calls.
"""
from __future__ import annotations

import ast
import collections
import json
import pathlib
import re
import urllib.parse
import zipfile
from typing import Any

from step1.s6_question_set.shared import common as C

UNIT_NODE_RE = re.compile(r"((?:su_[0-9a-f]{64}_p\d+|[a-z0-9][a-z0-9-]+_n\d+))/((?:tu|na|e|gr|sg)_\d+)")
NS = "http://digistrucmed.org/"
IRI_KIND = {"tu": "text-unit", "na": "normative-assertion", "e": "entity-mention", "gr": "grade-record"}
ROLE_FIELDS = {"hasTargetEntity": "target_entity_ids", "hasConditionEntity": "condition_entity_ids",
               "hasPopulationEntity": "population_entity_ids", "hasExceptionEntity": "exception_entity_ids",
               "hasParameterEntity": "parameter_entity_ids", "hasOutcomeEntity": "outcome_entity_ids",
               "hasActorEntity": "actor_entity_ids", "hasRationaleEntity": "rationale_entity_ids"}
COR_TOKENS = {"I", "IIa", "IIb", "III", "II"}
LOE_TOKENS = {"A", "B", "C", "B-R", "B-NR", "C-LD", "C-EO"}
DIM = {"hasClassOfRecommendation": "CLASS_OF_RECOMMENDATION", "hasLevelOfEvidence": "LEVEL_OF_EVIDENCE"}


def parse_list(raw: str) -> list[str]:
    try:
        v = ast.literal_eval(raw)
        return [str(x) for x in v] if isinstance(v, list) else [str(v)]
    except Exception:
        return [raw]


def canon_grade(s: str) -> str:
    """Source-native grade string -> comparable token (I, IIa, IIb, III, A, B-NR, ...)."""
    t = (s or "").replace("_", " ").strip()
    t = re.sub(r"(?i)\b(class(?: of recommendation)?|level(?: of evidence)?|cor|loe|grade|recommendation)\b", " ", t)
    t = re.sub(r"[_:()\[\].,]", " ", t).strip()
    t = t.split()[0] if t.split() else ""
    m = re.fullmatch(r"(?i)(iii|ii|i|1|2|3)\s*-?\s*([ab])?", t)
    if m:
        base = {"1": "I", "2": "II", "3": "III"}.get(m.group(1), m.group(1).upper())
        return base + (m.group(2) or "").lower()
    return t.upper()


class KG:
    def __init__(self, zip_path: pathlib.Path = C.KG_ZIP):
        self.zip_path = pathlib.Path(zip_path)
        self.units: dict[str, dict[str, Any]] = {}
        self.lu_by_n: dict[str, list[str]] = collections.defaultdict(list)
        with zipfile.ZipFile(self.zip_path) as zf:
            for name in zf.namelist():
                if "/level4-dataset-full/" in name and name.endswith(".json"):
                    obj = json.loads(zf.read(name).decode("utf-8"))
                    uid = obj.get("semantic_unit_id") or name.rsplit("/", 1)[-1][:-5]
                    self.units[uid] = obj
                    if uid.startswith("lu_"):
                        self.lu_by_n[uid.rsplit("_", 1)[-1]].append(uid)

    # ---- mapping
    def map_unit(self, name: str) -> list[str]:
        """All Level-4 units a BRINK unit name can denote (len != 1 is an audit finding)."""
        if name in self.units:
            return [name]
        if "_n" not in name:
            return []
        pref, n = name.rsplit("_", 1)
        hits = []
        for uid in self.lu_by_n.get(n, []):
            dk = self.units[uid]["source"].get("document_key") or ""
            if dk.startswith(pref):
                hits.append(uid)
        return sorted(hits)

    def node(self, uid: str, nid: str) -> dict[str, Any] | None:
        obj = self.units.get(uid)
        if not obj:
            return None
        for tu in obj.get("text_units", []):
            base = {"unit_id": uid, "tu": tu, "source": obj.get("source", {}), "unit": obj}
            if tu.get("text_unit_id") == nid:
                return {"kind": "text_unit", **base}
            for na in tu.get("normative_assertions", []):
                if na.get("assertion_id") == nid:
                    return {"kind": "normative_assertion", "na": na, **base}
            for e in tu.get("entities", []):
                if e.get("entity_id") == nid:
                    return {"kind": "entity", "entity": e, **base}
            for g in tu.get("source_grade_records", []):
                if g.get("grade_record_id") == nid:
                    return {"kind": "source_grade_record", "grade": g, **base}
        return None

    @staticmethod
    def labels(tu: dict[str, Any], ids: list[str]) -> list[str]:
        """Surface forms of entity ids within the text unit; ids not in this text unit are dropped
        (callers flag them), duplicates are removed in order."""
        emap = {e["entity_id"]: e.get("surface_form") or e["entity_id"] for e in tu.get("entities", [])}
        out: list[str] = []
        for i in ids:
            if i in emap and emap[i] not in out:
                out.append(emap[i])
        return out

    @staticmethod
    def linked_grades(n: dict[str, Any]) -> list[dict[str, Any]]:
        """Grade records linked to the node itself (not merely to its text unit)."""
        tu = n["tu"]
        recs = tu.get("source_grade_records", [])
        if n["kind"] == "normative_assertion":
            ids = set(n["na"].get("source_grade_record_ids") or [])
            return [g for g in recs if g.get("grade_record_id") in ids]
        if n["kind"] == "source_grade_record":
            return [n["grade"]]
        return list(recs)

    def iri(self, uid: str, nid: str) -> str:
        return f"{NS}{IRI_KIND[nid.split('_')[0]]}/{uid}/{nid}"

    def triples_for(self, subjects: set[str]) -> dict[str, set[tuple[str, str]]]:
        """Stream the step-3 N-Triples graph once; keep triples of the given subject IRIs."""
        want = {f"<{s}>".encode() for s in subjects}
        out: dict[str, set[tuple[str, str]]] = collections.defaultdict(set)
        with zipfile.ZipFile(self.zip_path) as zf:
            name = next(n for n in zf.namelist() if n.endswith("knowledge_graph_json.nt"))
            with zf.open(name) as f:
                for raw in f:
                    sp = raw.find(b" ")
                    if raw[:sp] not in want:
                        continue
                    line = raw.decode("utf-8", "replace").rstrip().rstrip(".").rstrip()
                    s, p, o = line.split(" ", 2)
                    out[s[1:-1]].add((p[1:-1].rsplit("/", 1)[-1].rsplit("#", 1)[-1], o))
        return out


def find_node(token: str):
    """BRINK writes entity nodes as '<label>__<unit>/<node>'; return the (unit, node) match."""
    ms = list(UNIT_NODE_RE.finditer(token))
    return ms[-1] if ms and ms[-1].end() == len(token) else None


def obj_matches(expected: str, got: str, kg: KG, mapper) -> bool:
    m = find_node(expected)
    if m:
        uid = mapper(m.group(1))
        return bool(uid) and got == f"<{kg.iri(uid, m.group(2))}>"
    if got.startswith("<"):
        return urllib.parse.unquote(got[1:-1].rsplit("/", 1)[-1]).replace(" ", "_") == expected.replace(" ", "_")
    lit = re.match(r'"(.*)"(?:\^\^<[^>]+>|@\w+)?$', got)
    return bool(lit) and lit.group(1) == expected


def rule_kind(rule: str) -> str:
    """'definitional_path' if the head value is read off a joined record in the body,
    otherwise 'statistical_association' (an AMIE regularity, not an entailment)."""
    body, _, head = rule.partition("=>")
    hs, hp, ho = head.split()
    atoms = [a.split() for a in re.findall(r"\?\w+ \w+ \S+", body)]
    if hp in ("hasClassOfRecommendation", "hasLevelOfEvidence", "hasGradeValue"):
        for s, p, o in atoms:
            if p in ("hasClassOfRecommendation", "hasLevelOfEvidence", "hasGradeValue") and o == ho and s != hs:
                return "definitional_path"
    return "statistical_association"


class OCR:
    def __init__(self):
        man = json.loads(C.OCR_MANIFEST.read_text(encoding="utf-8"))
        self.pages = {p["page_id"]: p for p in man["pages"]}
        self._cache: dict[str, str] = {}

    def text(self, page_id: str) -> str | None:
        if page_id not in self.pages:
            return None
        if page_id not in self._cache:
            p = C.OCR_ROOT / self.pages[page_id]["artifact_path"]
            self._cache[page_id] = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
        return self._cache[page_id]

    def row_grades(self, page_id: str, verbatim: str) -> list[str] | None:
        """Short cells of the HTML table row that contains the statement (None if no row found)."""
        txt = self.text(page_id) or ""
        key = " ".join(C.norm_text(verbatim).split()[:10])
        if not key:
            return None
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", txt, flags=re.S | re.I):
            if key in C.norm_text(row):
                cells = [re.sub(r"<[^>]+>", " ", c).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S | re.I)]
                return [c for c in cells if 0 < len(c) <= 12]
        return None
