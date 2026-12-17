"""Offline tests (no network). Run: python3 -m pytest step1/s6_question_set/tests"""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # repository root
from step1.s6_question_set.shared import common as C
from step1.s6_question_set.stage4_closed_book import closed_book_filter as F
from step1.s6_question_set.shared import graph as K
from step1.s6_question_set.stage3_source_filter import source_filter as S
from step1.s6_question_set.stage2_wording import wording as V

ITEM = {"qid": "T-1", "task_type": "cor", "kg_reference": "IIa", "origin": "brink",
        "evidence": [{"verbatim_text": "Catheter ablation should be considered in patients with recurrent symptomatic ventricular tachycardia despite drug therapy.",
                      "document_key": "zeppenfeld-2022-x", "header_path": [], "structured": None, "linked_grades": []}]}


def fake_transport(reply, status=200, finish="stop", usage_cost=True):
    calls = []

    def t(body, timeout):
        calls.append(body)
        content = reply(body) if callable(reply) else reply
        resp = {"model": body["model"], "provider": "Fake", "choices": [{"finish_reason": finish, "message": {"content": content}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7}}
        if usage_cost:
            resp["usage"].update(cost=0.01, cost_details={"upstream_inference_cost": 0.01}, is_byok=False)
            resp["billing"] = {"price": 1}
        return status, resp
    t.calls = calls
    return t


class Tests(unittest.TestCase):
    def test_billing_fields_never_stored(self):
        with tempfile.TemporaryDirectory() as d:
            raw = pathlib.Path(d) / "raw.jsonl"
            cl = C.LLMClient(raw, seed=1, transport=fake_transport('{"answer": "x"}'))
            cl.run([("a", cl.body("m", [{"role": "user", "content": "q"}], max_tokens=10, reasoning_effort=None), {})])
            txt = raw.read_text()
            for word in ("cost", "price", "billing", "byok"):
                self.assertNotIn(word, txt.lower())
            self.assertIn("prompt_tokens", txt)
            self.assertNotIn("Bearer", txt)
            self.assertNotIn("Authorization", txt)

    def test_client_is_finite_and_resumable(self):
        with tempfile.TemporaryDirectory() as d:
            raw = pathlib.Path(d) / "raw.jsonl"
            tr = fake_transport(None, finish="length")
            cl = C.LLMClient(raw, seed=1, transport=tr, max_attempts=4)
            r = cl.run([("a", cl.body("m", [{"role": "user", "content": "q"}], max_tokens=10, reasoning_effort=None), {})])["a"]
            self.assertFalse(r["ok"])
            self.assertEqual(len(tr.calls), 2)  # one escalation, then stop
            self.assertEqual(tr.calls[1]["max_tokens"], 30)
            cl2 = C.LLMClient(raw, seed=1, transport=fake_transport("{}"), max_requests=0)
            self.assertFalse(cl2.run([("b", cl2.body("m", [], max_tokens=1, reasoning_effort=None), {})])["b"]["ok"])
            tr3 = fake_transport('{"answer": "ok"}')
            cl3 = C.LLMClient(raw, seed=1, transport=tr3)
            cl3.run([("c", cl3.body("m", [], max_tokens=1, reasoning_effort=None), {})])
            cl4 = C.LLMClient(raw, seed=1, transport=tr3)
            cl4.run([("c", cl4.body("m", [], max_tokens=1, reasoning_effort=None), {})])
            self.assertEqual(len(tr3.calls), 1)  # second client reused the stored result

    def test_closed_book_isolation(self):
        v = [{"qid": "T-1", "question_expert": "Which class applies to catheter ablation in recurrent VT?", "question_patient": "How strongly is ablation advised?",
              "reference_answer": "Class IIa", "evidence": ITEM["evidence"], "kg_reference": "IIa"}]
        rows = F.closed_book_inputs(v)
        self.assertTrue(all(set(r) == F.ALLOWED_INPUT_KEYS for r in rows))
        with tempfile.TemporaryDirectory() as d:
            tr = fake_transport('{"answer": "Class IIa"}')
            cl = C.LLMClient(pathlib.Path(d) / "raw.jsonl", seed=1, transport=tr)
            ans = F.run_closed_book(rows, cl, [{"id": "m1"}, {"id": "m2"}, {"id": "m3"}], max_tokens=10)
            self.assertEqual(len(ans), 6)
            ev = C.norm_text(ITEM["evidence"][0]["verbatim_text"])
            for body in tr.calls:
                blob = C.norm_text(json.dumps(body))
                self.assertNotIn(ev, blob)
                self.assertNotIn("zeppenfeld", blob)
                self.assertNotIn("reference", blob)
                self.assertEqual(len(body["messages"]), 2)
            with self.assertRaises(AssertionError):
                F.run_closed_book([dict(rows[0], evidence="x")], cl, [{"id": "m1"}], max_tokens=10)
            with self.assertRaises(AssertionError):
                body = cl.body("m", [{"role": "system", "content": F.CB_SYSTEM}, {"role": "user", "content": "q\nEVIDENCE: ..."}], max_tokens=1, reasoning_effort=None)
                F.assert_isolated(body, "q")
            by = {"T-1": dict(v[0], task_type="cor")}
            F.run_judge(ans, by, cl, {"id": "judge"}, max_tokens=10)
            s = F.summarize(ans, [{"id": "m1"}, {"id": "m2"}, {"id": "m3"}])
            self.assertTrue(s["T-1"]["trivial_3of3"])

    def test_grade_parsing(self):
        for a, k, want in [("Class IIa", "cor", "IIa"), ("2b", "cor", "IIb"), ("Class III (harm)", "cor", "III"), ("COR 1", "cor", "I"),
                           ("Level of evidence B-NR", "loe", "B-NR"), ("LOE: C", "loe", "C"), ("no idea", "cor", None)]:
            self.assertEqual(F.extract_grade(a, k), want, a)
        self.assertEqual(K.canon_grade("Class_IIb"), "IIb")
        self.assertEqual(K.canon_grade("Class IIa"), "IIa")
        self.assertTrue(F.grade_deterministic("loe", "B", "Level B"))
        self.assertFalse(F.grade_deterministic("cor", "I", "Class IIa"))
        self.assertIsNone(F.grade_deterministic("entity_target", ["x"], "x"))

    def test_source_filter(self):
        v = {"reference_answer": "Class IIa", "accepted_variants": []}
        bad = {"In the 2022 recommendations, which class applies to ablation?": "names_year",
               "Which class does the ESC assign to ablation?": "names_society_or_guideline_body",
               "According to the guideline, which class applies?": "source_phrase",
               "Which class applies to ablation in Table 12?": "refers_to_document_part",
               "Catheter ablation should be considered in recurrent VT; which class is this?": "strength_wording_reveals_class",
               "Is the Class IIa status of ablation correct?": "class_stated_in_question",
               "Which class applies per Zeppenfeld to ablation?": "names_document_author_or_key",
               "Which class applies to su_1d4ae21bdadb?": "contains_graph_id"}
        for q, want in bad.items():
            hard, _ = S.check_question(q, ITEM, v)
            self.assertIn(want, hard, q)
        hard, _ = S.check_question("Which class of recommendation applies to catheter ablation for recurrent ventricular tachycardia despite drugs, supplemented by ICD care?", ITEM, v)
        self.assertEqual(hard, [])
        ent = dict(ITEM, task_type="entity_target", kg_reference=["Catheter ablation"])
        hard, _ = S.check_question("Is catheter ablation the Class IIa option?", ent, {"reference_answer": "Catheter ablation", "accepted_variants": []})
        self.assertIn("answer_in_question", hard)

    def test_finalize_sets_grade_reference_deterministically(self):
        out = {"viable": True, "question_expert": "Which class?", "question_patient": "How strongly?", "reference_answer": "Class I"}
        f = V.finalize(ITEM, out)
        self.assertEqual(f["reference_answer"], "Class IIa")  # the model's own value is ignored
        ent = dict(ITEM, task_type="entity_target", kg_reference=["Catheter ablation"])
        self.assertFalse(V.finalize(ent, dict(out, reference_answer="ICD implantation"))["viable"])
        self.assertTrue(V.finalize(ent, dict(out, reference_answer="catheter ablation"))["viable"])
        self.assertFalse(V.finalize(ITEM, None)["viable"])
        self.assertFalse(V.finalize(ITEM, {"viable": False, "viability_issue": "fragment"})["viable"])

    def test_strip_and_json(self):
        self.assertEqual(C.extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(C.extract_json('text {"a": {"b": "}"}} tail'), {"a": {"b": "}"}})
        self.assertIsNone(C.extract_json("nothing"))
        self.assertEqual(C.strip_billing({"a": [{"total_cost": 1, "x": 2}], "Pricing": 3}), {"a": [{"x": 2}]})


if __name__ == "__main__":
    unittest.main(verbosity=1)
