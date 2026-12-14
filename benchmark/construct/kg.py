"""GuideLineKG access and the BRINK resolution audit.

The audit re-resolves every resolved BRINK candidate from the raw TSV row and the
Level-4 JSON, independently of the resolver that wrote the input, and checks

  R1  unit/node mapping (including ambiguous short unit names),
  R2  agreement with the resolved input record (text, pages),
  R3  the BRINK answer against the node's own linked records,
  R4  every grounding triple against the step-3 N-Triples graph,
  R5  how many distinct text units / pages the grounding really touches,
  R6  page existence, image existence and lexical support in the page OCR,
  R7  deterministic semantic-viability heuristics.

Everything here is a measurement on the KG and OCR artefacts. None of it is a
check against the original page image, and the KG is not treated as truth.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import json
import pathlib
import re
import urllib.parse
import zipfile
from typing import Any

import common as C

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


def load_rows(prior: list[dict[str, Any]], tsv_path: pathlib.Path | None) -> dict[str, dict[str, Any]]:
    """Per candidate: question, answer, rule, grounding, hops. The raw BRINK TSV is used when it
    has the id; otherwise the candidate record itself supplies the fields."""
    tsv: dict[str, dict[str, Any]] = {}
    if tsv_path and pathlib.Path(tsv_path).exists():
        with open(tsv_path, newline="", encoding="utf-8") as f:
            tsv = {r["id"]: r for r in csv.DictReader(f, delimiter="\t")}
    rows = {}
    for c in prior:
        bid = str(c["brink_id"])
        if bid in tsv:
            rows[bid] = dict(tsv[bid], _row_source="brink_tsv")
            continue
        as_list = lambda v: v if isinstance(v, str) else repr(list(v or []))
        rows[bid] = {"id": bid, "question": c["raw_question"], "answer": as_list(c.get("raw_answer")),
                     "rule": as_list(c.get("rule")), "grounding": as_list(c.get("grounding")),
                     "hops": str(c.get("hops", 1)), "rule_index": c.get("rule_index"), "_row_source": "candidate_record"}
    return rows


def audit(run_dir: pathlib.Path, input_path: pathlib.Path = C.BRINK_RESOLVED,
          tsv_path: pathlib.Path | None = C.BRINK_TSV) -> dict[str, Any]:
    out_dir = pathlib.Path(run_dir) / "01_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    kg, ocr = KG(), OCR()
    prior = C.read_jsonl(input_path)
    ids = [str(c["brink_id"]) for c in prior]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate brink_id in input")
    raw = load_rows(prior, tsv_path)

    def mapper(name: str) -> str | None:
        m = kg.map_unit(name)
        return m[0] if len(m) == 1 else None

    # text index for duplicate / conflicting statements
    by_text: dict[str, list[tuple[str, str, str]]] = collections.defaultdict(list)
    for uid, obj in kg.units.items():
        for tu in obj.get("text_units", []):
            k = C.norm_text(tu.get("verbatim_text") or "")
            if len(k) > 30:
                by_text[k].append((uid, tu["text_unit_id"], obj["source"].get("document_sha256") or ""))

    subjects: set[str] = set()
    for c in prior:
        for u, n in UNIT_NODE_RE.findall(raw[str(c["brink_id"])]["grounding"]):
            uid = mapper(u)
            if uid and n.split("_")[0] in IRI_KIND:
                subjects.add(kg.iri(uid, n))
    triples = kg.triples_for(subjects)

    records = []
    for c in prior:
        row = raw[str(c["brink_id"])]
        flags: list[str] = []
        fails: list[str] = []
        q_nodes = UNIT_NODE_RE.findall(row["question"])
        u_q, n_q = q_nodes[0]
        maps = kg.map_unit(u_q)
        rec: dict[str, Any] = {"brink_id": str(c["brink_id"]), "family_id": c.get("family_id"), "row_source": row["_row_source"],
                               "rule_index": row.get("rule_index"), "hops_declared": int(row["hops"]),
                               "category_input": c["category"], "question_node": f"{u_q}/{n_q}",
                               "raw_question_sha256": C.sha256_text(row["question"]), "unit_candidates": maps}
        if len(maps) != 1:
            fails.append("unit_mapping_ambiguous" if maps else "unit_unresolved")
            rec.update(verdict="fail", fails=fails, flags=flags)
            records.append(rec)
            continue
        uid = maps[0]
        n = kg.node(uid, n_q)
        if not n:
            fails.append("node_unresolved")
            rec.update(verdict="fail", fails=fails, flags=flags)
            records.append(rec)
            continue
        tu, src = n["tu"], n["source"]
        verb = (tu.get("verbatim_text") or "").strip()
        rec.update(unit_id=uid, node_kind=n["kind"], text_unit_id=tu["text_unit_id"], verbatim_text=verb,
                   verbatim_sha256=C.sha256_text(verb), doc_id=src.get("document_sha256"),
                   document_key=src.get("document_key"), page_ids=src.get("page_ids") or [],
                   header_path=(tu.get("locator") or {}).get("header_path") or [],
                   title_or_context=src.get("title_or_context"),
                   kg_quality=n["unit"].get("quality", {}),
                   table_assessment={k: n["unit"].get("table_assessment", {}).get(k)
                                     for k in ("eligibility", "languages", "mixed_content", "suspected_duplicate")})
        # R2
        pn = c["resolved_node"]
        if (pn.get("verbatim_text") or "").strip() != verb or pn.get("mapped_unit_id") != uid:
            fails.append("input_resolution_disagrees")
        if sorted(c.get("page_ids") or []) != sorted(rec["page_ids"]):
            flags.append("input_page_ids_differ")

        # R3 answer check and task derivation
        rule = parse_list(row["rule"])[0]
        head = rule.partition("=>")[2].split()
        hp = head[1]
        answers = parse_list(row["answer"])
        na = n.get("na")
        grades = kg.linked_grades(n)
        task: dict[str, Any] = {"head_predicate": hp}
        if na is not None:
            task["structured"] = {k.replace("_entity_ids", ""): kg.labels(tu, na.get(k) or []) for k in ROLE_FIELDS.values()}
            task["structured"].update(direction=na.get("direction"), deontic_force=na.get("deontic_force"),
                                      operation=na.get("operation"), recommendation_status=na.get("recommendation_status"),
                                      relation_confidence=na.get("relation_confidence"))
            if na.get("recommendation_status") != "PRESENT":
                flags.append("not_a_recommendation")
        if hp in ("hasClassOfRecommendation", "hasLevelOfEvidence", "hasGradeValue"):
            dim = DIM.get(hp) or ("CLASS_OF_RECOMMENDATION" if "ClassOfRecommendation" in answers[0] else "LEVEL_OF_EVIDENCE")
            vals = sorted({g.get("raw_grade") for g in grades if g.get("grade_dimension") == dim})
            ans = answers[0].split("_", 1)[-1]
            task.update(type="cor" if dim == "CLASS_OF_RECOMMENDATION" else "loe", dimension=dim, kg_values=vals,
                        brink_answer=ans,
                        grading_systems=sorted({g.get("grading_system_name") or "" for g in grades if g.get("grade_dimension") == dim}))
            if not vals:
                fails.append("no_linked_grade_record")
            elif len(vals) > 1:
                fails.append("grade_ambiguous_on_node")
            elif canon_grade(vals[0]) != canon_grade(ans):
                fails.append("answer_contradicts_linked_grade")
            elif vals[0] != ans:
                flags.append("grade_surface_differs")
            if n["kind"] == "text_unit" and len(tu.get("normative_assertions", [])) > 1:
                flags.append("text_unit_has_multiple_assertions")
            if n["kind"] == "source_grade_record":
                flags.append("subject_is_grade_record_reanchored_to_statement")
                tu_vals = {g.get("raw_grade") for g in tu.get("source_grade_records", []) if g.get("grade_dimension") == dim}
                if len(tu_vals) > 1:
                    fails.append("grade_ambiguous_on_statement")
            task["reference"] = vals[0] if len(vals) == 1 else None
        elif hp in ROLE_FIELDS and na is not None:
            role = ROLE_FIELDS[hp]
            labs = kg.labels(tu, na.get(role) or [])
            a_nodes = UNIT_NODE_RE.findall(row["answer"])
            a_ids = [nid for _, nid in a_nodes]
            task.update(type="entity_" + role.replace("_entity_ids", ""), kg_values=labs, brink_answer_ids=a_ids)
            if not a_ids or any(i not in (na.get(role) or []) for i in a_ids):
                fails.append("answer_entity_not_in_role")
            if len(labs) > 1:
                flags.append("multiple_entities_in_role")
            if any(i not in {e["entity_id"] for e in tu.get("entities", [])} for i in (na.get(role) or [])):
                flags.append("role_entity_outside_text_unit")
            if any(mapper(u) != uid for u, _ in a_nodes):
                flags.append("answer_entity_in_other_unit")
            task["reference"] = labs
        elif hp == "direction" and na is not None:
            task.update(type="direction", kg_values=[na.get("direction")], brink_answer=answers[0], reference=na.get("direction"))
            if na.get("direction") != answers[0]:
                fails.append("answer_contradicts_direction")
        else:
            task.update(type="unsupported")
            fails.append("unsupported_question_form")
        rec["task"] = task
        rec["linked_grades"] = [{k: g.get(k) for k in ("grade_record_id", "grade_dimension", "raw_grade", "grading_system_name")} for g in grades]

        # R4 grounding triples against the step-3 graph
        chk = []
        for g in parse_list(row["grounding"]):
            body, _, hd = g.partition("=>")
            for atom, part in [(a.strip(), "body") for a in body.split("|")] + [(hd.strip(), "head")]:
                bits = atom.split()
                if len(bits) != 3:
                    chk.append({"atom": atom, "part": part, "present": None, "why": "unparsed"})
                    continue
                s, p, o = bits
                m = find_node(s)
                su = mapper(m.group(1)) if m else None
                if not su or m.group(2).split("_")[0] not in IRI_KIND:
                    chk.append({"atom": atom, "part": part, "present": None, "why": "subject_unmapped"})
                    continue
                got = triples.get(kg.iri(su, m.group(2)), set())
                chk.append({"atom": atom, "part": part,
                            "present": any(pp == p and obj_matches(o, oo, kg, mapper) for pp, oo in got)})
        rec["grounding_check"] = chk
        if not chk or not UNIT_NODE_RE.search(row["grounding"]):
            flags.append("no_grounding_supplied")
        if any(x["present"] is False for x in chk):
            fails.append("grounding_triple_absent_from_graph")
        if any(x["present"] is None for x in chk):
            flags.append("grounding_triple_unverifiable")

        # R5 hop analysis
        tus, pages = set(), set()
        for u, nid in UNIT_NODE_RE.findall(row["grounding"]):
            gu = mapper(u)
            gn = kg.node(gu, nid) if gu else None
            if gn:
                tus.add((gu, gn["tu"]["text_unit_id"]))
                pages.update(gn["source"].get("page_ids") or [])
        rec["hops"] = {"declared": int(row["hops"]), "rule": rule, "rule_kind": rule_kind(rule),
                       "distinct_text_units": len(tus), "distinct_pages_of_units": len(pages),
                       "needs_multiple_statements": len(tus) > 1}
        if int(row["hops"]) > 1 and len(tus) <= 1:
            flags.append("declared_multihop_is_single_statement")

        # R6 page / image / OCR support
        best = (0.0, None)
        pchecks = []
        for pid in rec["page_ids"]:
            txt = ocr.text(pid)
            r = C.shingle_recall(verb, C.norm_text(txt)) if txt else 0.0
            pchecks.append({"page_id": pid, "in_ocr_manifest": txt is not None,
                            "image_exists": (C.IMAGES / f"{pid}.webp").exists(), "ocr_shingle_recall": round(r, 3)})
            if r > best[0]:
                best = (r, pid)
        rec["pages"] = pchecks
        rec["evidence_page_id_heuristic"] = best[1]
        rec["ocr_support"] = round(best[0], 3)
        if not rec["page_ids"] or any(not p["image_exists"] or not p["in_ocr_manifest"] for p in pchecks):
            fails.append("page_or_image_missing")
        if best[0] < 0.5:
            flags.append("statement_weakly_supported_in_ocr")
            alt = (0.0, None)
            for pid in ocr.pages:
                if pid.startswith(rec["doc_id"] or "\0") and pid not in rec["page_ids"]:
                    r = C.shingle_recall(verb, C.norm_text(ocr.text(pid) or ""))
                    if r > alt[0]:
                        alt = (r, pid)
            rec["ocr_best_other_page_in_doc"] = {"page_id": alt[1], "ocr_shingle_recall": round(alt[0], 3)}
            if alt[0] >= 0.5:
                flags.append("statement_found_on_other_page_than_kg_page")
        if len(rec["page_ids"]) > 1:
            flags.append("unit_spans_multiple_pages")
        if task.get("type") in ("cor", "loe") and task.get("reference") and best[1]:
            cells = ocr.row_grades(best[1], verb)
            want = canon_grade(task["reference"])
            toks = [canon_grade(t) for c in (cells or []) for t in re.split(r"[^A-Za-z0-9-]+", c) if t]
            pool = COR_TOKENS if task["type"] == "cor" else LOE_TOKENS
            same_dim = [t for t in toks if t in pool]
            rec["ocr_row_cells"] = cells
            # True: reference grade is in the row; False: the row shows only other grades of this
            # dimension; None: no row found or no grade cell of this dimension (inconclusive).
            rec["ocr_row_grade"] = True if want in toks else (False if same_dim else None)
            if rec["ocr_row_grade"] is False:
                flags.append("ocr_row_shows_other_grade")

        # R7 viability heuristics
        if len(verb.split()) < 6:
            flags.append("fragment_statement")
        if verb[:1].islower():
            flags.append("starts_mid_sentence")
        st = task.get("structured") or {}
        if na is not None and not st.get("population") and not st.get("condition") and not rec["header_path"]:
            flags.append("no_population_or_condition_context")
        same = by_text.get(C.norm_text(verb), [])
        rec["same_text_units"] = [f"{a}/{b}" for a, b, _ in same if (a, b) != (uid, tu["text_unit_id"])]
        other_docs = sorted({d for _, _, d in same} - {rec["doc_id"]})
        if other_docs:
            flags.append("same_statement_in_other_document")
            rec["same_text_other_docs"] = other_docs
        if task.get("type") in ("cor", "loe"):
            vals = set()
            for a, b, _ in same:
                otu = next(t for t in kg.units[a]["text_units"] if t["text_unit_id"] == b)
                vals |= {canon_grade(g.get("raw_grade") or "") for g in otu.get("source_grade_records", []) if g.get("grade_dimension") == task["dimension"]}
            if len(vals) > 1:
                flags.append("same_statement_carries_conflicting_grades")
                rec["conflicting_grades"] = sorted(vals)
        if task.get("type") == "direction":
            flags.append("direction_only_question_constant_answer")
        rec["is_duplicate_text_input"] = c.get("is_duplicate_text")
        rec.update(flags=flags, fails=fails, verdict="fail" if fails else ("pass_with_flags" if flags else "pass"))
        records.append(rec)

    # duplicates among candidates after audit: same doc + same statement + same task
    seen: dict[tuple, str] = {}
    for r in records:
        if r["verdict"] == "fail":
            continue
        k = (r["doc_id"], C.norm_text(r["verbatim_text"]), r["task"]["type"], json.dumps(r["task"].get("reference"), sort_keys=True))
        if k in seen:
            r["duplicate_of"] = seen[k]
            r["flags"].append("duplicate_task")
        else:
            seen[k] = r["brink_id"]

    C.write_jsonl(out_dir / "audit.jsonl", records)
    cnt = collections.Counter
    summ = {"n": len(records), "verdicts": cnt(r["verdict"] for r in records),
            "fails": cnt(f for r in records for f in r["fails"]), "flags": cnt(f for r in records for f in r["flags"]),
            "task_types": cnt(r.get("task", {}).get("type") for r in records),
            "rule_kinds": cnt(r["hops"]["rule_kind"] for r in records if "hops" in r),
            "declared_hops_vs_statements": cnt(f"declared{r['hops']['declared']}_statements{r['hops']['distinct_text_units']}" for r in records if "hops" in r),
            "grounding_atoms": cnt(str(x["present"]) for r in records for x in r.get("grounding_check", [])),
            "ocr_row_grade": cnt(str(r.get("ocr_row_grade")) for r in records if r.get("task", {}).get("type") in ("cor", "loe")),
            "ocr_support_ge_0.9": sum(r.get("ocr_support", 0) >= 0.9 for r in records),
            "documents": len({r.get("doc_id") for r in records}),
            "unique_non_duplicate_pass": sum(r["verdict"] != "fail" and "duplicate_of" not in r for r in records),
            "inputs": {"input": str(input_path), "input_sha256": C.sha256_file(input_path),
                       "tsv": str(tsv_path) if tsv_path else None,
                       "tsv_sha256": C.sha256_file(tsv_path) if tsv_path and pathlib.Path(tsv_path).exists() else None,
                       "kg_zip_sha256": C.sha256_file(C.KG_ZIP), "ocr_manifest_sha256": C.sha256_file(C.OCR_MANIFEST)}}
    C.write_json(out_dir / "summary.json", summ)
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--input", default=str(C.BRINK_RESOLVED))
    ap.add_argument("--tsv", default=str(C.BRINK_TSV))
    a = ap.parse_args()
    with C.StageTimer(pathlib.Path(a.run_dir), "01_audit"):
        print(json.dumps(audit(pathlib.Path(a.run_dir), pathlib.Path(a.input), pathlib.Path(a.tsv) if a.tsv else None), indent=1))
