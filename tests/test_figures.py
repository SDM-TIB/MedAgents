"""Offline tests for benchmark/construct/figure_seeds.py (synthetic data, no network, no corpus text).

  python3 tests/test_figures.py
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmark" / "construct"))

import common as C  # noqa: E402
import figure_seeds as G  # noqa: E402
import pipeline as P  # noqa: E402

DOC = "d" * 64
NS = "http://digistrucmed.org/"


class FakeKG:
    def __init__(self, units, triples):
        self.units, self._t = units, triples

    def iri(self, uid, nid):
        kind = {"tu": "text-unit", "na": "normative-assertion", "e": "entity-mention", "gr": "grade-record"}[nid.split("_")[0]]
        return f"{NS}{kind}/{uid}/{nid}"

    def triples_for(self, subjects):
        return {s: self._t.get(s, set()) for s in subjects}


class FakeOCR:
    def __init__(self, pages):
        self.pages = pages

    def text(self, pid):
        return self.pages.get(pid)


def unit(page, tus):
    return {"source": {"document_sha256": DOC, "document_key": "key_x", "page_ids": [f"{DOC}_p{page:04d}"]}, "text_units": tus}


def tu(i, text, head, *, target=True, cond=False, pop=False, cor=None, status="PRESENT"):
    ents = [{"entity_id": f"e_{i}1", "surface_form": "drug alpha"}, {"entity_id": f"e_{i}2", "surface_form": "state beta"},
            {"entity_id": f"e_{i}3", "surface_form": "adults"}]
    na = {"assertion_id": f"na_{i}", "recommendation_status": status, "target_entity_ids": [f"e_{i}1"] if target else [],
          "condition_entity_ids": [f"e_{i}2"] if cond else [], "population_entity_ids": [f"e_{i}3"] if pop else [],
          "source_grade_record_ids": [f"gr_{i}"] if cor else []}
    grades = [{"grade_record_id": f"gr_{i}", "grade_dimension": "CLASS_OF_RECOMMENDATION", "raw_grade": cor, "grading_system_name": "s"}] if cor else []
    return {"text_unit_id": f"tu_{i}", "verbatim_text": text, "locator": {"header_path": head}, "entities": ents,
            "normative_assertions": [na], "source_grade_records": grades}


def triples_of(kg, units, drop=()):
    out = {}
    for uid, u in units.items():
        for t in u["text_units"]:
            ti = kg.iri(uid, t["text_unit_id"])
            out[ti] = {("verbatimText", '"' + t["verbatim_text"] + '"')}
            for na in t["normative_assertions"]:
                ni = kg.iri(uid, na["assertion_id"])
                out[ti].add(("hasNormativeAssertion", f"<{ni}>"))
                s = {("recommendationStatus", f'"{na["recommendation_status"]}"')}
                for pred, field in (("hasTargetEntity", "target_entity_ids"), ("hasConditionEntity", "condition_entity_ids"),
                                    ("hasPopulationEntity", "population_entity_ids")):
                    s |= {(pred, f"<{kg.iri(uid, e)}>") for e in na[field] if (na["assertion_id"], pred) not in drop}
                for g in t["source_grade_records"]:
                    s.add(("hasClassOfRecommendation", f"<{NS}ClassOfRecommendation_{g['raw_grade'].replace('Class ', '')}>"))
                out[ni] = s
    return out


def build(drop=()):
    a = "give drug alpha to adults in state beta today"
    units = {
        "su_p1": unit(1, [tu(1, a, ["Figure 1 Pathway", "Step"], cond=True, pop=True),
                          tu(2, "consider drug alpha when rhythm stays stable overnight", ["Figure 1 Pathway"], cor="Class IIa"),
                          tu(3, "short text here", ["Figure 1 Pathway"]),
                          tu(4, "repeat the test after six weeks of therapy", ["Figure 1 Pathway", "Footnote a"]),
                          tu(5, "repeat imaging after twelve weeks of stable therapy", ["Figure 1 Continued."]),
                          tu(6, "this descriptive sentence is not a recommendation at all", ["Figure 1 Pathway"], status="ABSENT")]),
        "su_p2": unit(2, [tu(7, "start drug alpha in adults with state beta early", ["Table 3", "Figure 2"]),
                          tu(8, "the same words appear in running text and figure", ["Fig. 2. Scheme"]),
                          tu(9, "the same words appear in running text and figure", ["Section 4"]),
                          tu(10, "this statement is absent from the page transcription entirely", ["Abb. 2"]),
                          tu(11, "monitor adults on drug alpha every three months", ["Central Illustration"], target=False)]),
    }
    kg = FakeKG(units, {})
    kg._t = triples_of(kg, units, drop)
    texts = {p: " ".join(t["verbatim_text"] for t in u["text_units"] if "absent" not in t["verbatim_text"])
             for p, u in ((u["source"]["page_ids"][0], u) for u in units.values())}
    return kg, FakeOCR(texts)


def run_screen(drop=(), blocked=frozenset()):
    kg, ocr = build(drop)
    recs = G.screen(kg, ocr, lambda pid: True, set(blocked), G.CONFIG, G.CONFIG["seed"])
    return {r["text_unit_id"]: r for r in recs}


def test_head_rules():
    assert G.head_reasons(["Figure 3 Algorithm", "Yes"]) == []
    assert G.head_reasons(["FIGURE 3"]) == [] and G.head_reasons(["Abb. 1 ▲ x"]) == [] and G.head_reasons(["Visual abstract"]) == []
    assert "no_figure_head" in G.head_reasons(["Section", "see Figure 3"]) + G.head_reasons(["Figures and tables"])
    assert "table_prefix_in_first_head" in G.head_reasons(["Table 2", "Figure 1"])
    assert "table_prefix_in_first_head" in G.head_reasons(["Second table", "Figure 1"])
    assert "footnote_head" in G.head_reasons(["Figure 1", "ᵇ"]) and "footnote_head" in G.head_reasons(["Figure 1 footnote b"])
    assert "footnote_head" in G.head_reasons(["Figure 1", "*"]) and "footnote_head" not in G.head_reasons(["Figure 1", "B"])
    assert "continuation_head" in G.head_reasons(["Figure 3 Continued."])
    assert "reference_only_head" in G.head_reasons(["Figure 1", "See full text"])


def test_screen_reasons():
    r = run_screen()
    assert r["tu_1"]["verdict"] == "eligible" and r["tu_1"]["tier"] == 0
    assert set(r["tu_1"]["derivable"]) == {"entity_target", "entity_condition"}
    assert r["tu_2"]["verdict"] == "eligible" and r["tu_2"]["tier"] == 1 and r["tu_2"]["derivable"]["cor"]["reference"] == "Class IIa"
    assert r["tu_3"]["reasons"] == ["fewer_than_six_tokens"]
    assert r["tu_4"]["reasons"] == ["footnote_head"] and r["tu_5"]["reasons"] == ["continuation_head"]
    assert "recommendation_status_not_present" in r["tu_6"]["reasons"]
    assert r["tu_7"]["reasons"] == ["table_prefix_in_first_head"]
    assert r["tu_8"]["reasons"] == ["same_text_as_non_figure_statement_in_document"]
    assert "tu_9" not in r
    assert r["tu_10"]["reasons"] == ["ocr_support_below_threshold"]
    assert r["tu_11"]["reasons"] == ["no_task_direction_in_graph"]


def test_no_guessed_edges():
    r = run_screen(drop={("na_1", "hasTargetEntity")})
    assert set(r["tu_1"]["derivable"]) == {"entity_condition"} and r["tu_1"]["tier"] == 1
    assert r["tu_1"]["not_derivable"]["entity_target"] == "role_triples_absent_or_different"
    na = {"source_grade_record_ids": ["g"]}
    t = {"source_grade_records": [{"grade_record_id": "g", "grade_dimension": "CLASS_OF_RECOMMENDATION", "raw_grade": "Class IIa / Class I"}]}
    assert G.grade_value("cor", na, t, set())[2] == "grade_not_a_single_plain_value"
    t["source_grade_records"][0]["raw_grade"] = "IIb"
    assert G.grade_value("cor", na, t, set())[2] == "grade_triple_absent_or_different"
    assert G.grade_value("cor", na, t, {("hasClassOfRecommendation", f"<{NS}ClassOfRecommendation_IIb>")})[0] == "IIb"


def test_blocked_and_selection():
    import tasks as T
    sid = T.statement_id(DOC, "give drug alpha to adults in state beta today")
    assert run_screen(blocked={sid})["tu_1"]["reasons"] == ["statement_used_in_main_tasks"]
    kg, ocr = build()
    recs = G.screen(kg, ocr, lambda pid: True, set(), G.CONFIG, G.CONFIG["seed"])
    items = G.select(recs, G.CONFIG, G.CONFIG["seed"])
    assert [i["qid"] for i in items] == ["FIG-0001", "FIG-0002"] and len({i["page_id"] for i in items}) == 1
    assert items[0]["evidence"][0]["text_unit_id"] == "tu_1" and items[0]["page_rank"] == 1 and items[0]["origin"] == "kg_figure"
    assert items == G.select(G.screen(kg, ocr, lambda pid: True, set(), G.CONFIG, G.CONFIG["seed"]), G.CONFIG, G.CONFIG["seed"])


def _fixture():
    kg, ocr = build()
    items = G.select(G.screen(kg, ocr, lambda pid: True, set(), G.CONFIG, G.CONFIG["seed"]), G.CONFIG, G.CONFIG["seed"])
    vres = {i["qid"]: {"qid": i["qid"], "viable": True, "question_expert": "Which measure applies?", "question_patient": "What helps?",
                       "reference_answer": "x", "reference_answer_patient": "x", "accepted_variants": [],
                       "verbalization": {k: None for k in ("request_id", "round", "model_requested", "model_returned", "provider", "request_sha256")}}
            for i in items}
    filt = {q: G.source_filter(next(i for i in items if i["qid"] == q), v) for q, v in vres.items()}
    cbq = lambda ne, ge=3, gp=3: {"expert": {}, "patient": {}, "n_correct_expert": ne, "n_correct_patient": 0, "n_graded_expert": ge,
                                  "n_graded_patient": gp, "complete_expert": ge == 3, "trivial_3of3": ge == 3 and ne == 3}
    return items, vres, filt, cbq


def test_assemble_one_task_per_page_and_schema():
    items, vres, filt, cbq = _fixture()
    c, rej = G.assemble("run", items, vres, filt, {"FIG-0001": cbq(1), "FIG-0002": cbq(0)}, 3)
    assert [x["qid"] for x in c] == ["FIG-0001"] and rej[0]["reasons"] == ["page_already_represented"]
    c, rej = G.assemble("run", items, vres, filt, {"FIG-0001": cbq(3), "FIG-0002": cbq(2)}, 3)
    assert [x["qid"] for x in c] == ["FIG-0002"] and rej[0]["reasons"] == ["solved_by_3_of_3_closed_book_models"]
    c, rej = G.assemble("run", items, vres, filt, {"FIG-0001": cbq(1, gp=2), "FIG-0002": cbq(1, ge=2)}, 3)
    assert not c and {r["reasons"][0] for r in rej} == {"closed_book_incomplete"}
    c, _ = G.assemble("run", items, vres, filt, {"FIG-0001": cbq(1)}, 3)
    main = C.read_jsonl(C.BUILD_Q / "candidates.jsonl")
    if main:
        assert set(c[0]) == set(main[0]), set(c[0]) ^ set(main[0])
        assert set(c[0]["evidence"][0]) == set(main[0]["evidence"][0])
        assert set(c[0]["image_verification"]) == set(main[0]["image_verification"])


def test_graphic_hint_and_config():
    items, vres, filt, _ = _fixture()
    v = dict(vres["FIG-0001"], question_patient="What does the flowchart advise?")
    f = G.source_filter(items[0], v)
    assert not f["pass"] and f["patient"]["hard"] == ["refers_to_graphic"] and filt["FIG-0001"]["pass"]
    for k in ("seed", "verbalizer", "closed_book", "judge", "data_collection", "max_requests"):
        assert G.CONFIG[k] == P.CONFIG[k]
    assert G.CONFIG["data_collection"] == "deny"


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"{n} tests passed")
