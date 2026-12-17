"""Small engineering checks. No retrieval benchmark or reference annotations."""

import tempfile
import unittest
from pathlib import Path

try:
    import numpy  # noqa: F401
    import tokenizers  # noqa: F401
except ImportError as missing:  # the pinned packages of requirements.txt are not installed
    raise unittest.SkipTest(str(missing)) from None

from step2.s5_umls_concept_search.index.assemble import cell_spans, table_locations
from step2.s5_umls_concept_search.index.linking import Alias, decide, decode
from step2.s5_umls_concept_search.index.query import validate_requests
from step2.s5_umls_concept_search.index.recognize import FIELDS, predict
from step2.s5_umls_concept_search.index.synthetic import write_tokenizers
from step2.s5_umls_concept_search.index.texts import LIMIT, OVERLAP, plain, splitter, windows


class Offsets(unittest.TestCase):
    def test_numeric(self):
        raw = "## Links\n**α-Hemmer** bei x < 5 und y > 10, bei ≥ 5 mg &amp; mehr"
        text, trace = plain(raw, True, True)
        self.assertIn("x < 5 und y > 10", text)
        for expected, literal in [("α-Hemmer", "α-Hemmer"), ("&", "&amp;"), ("≥ 5 mg", "≥ 5 mg")]:
            a = text.index(expected)
            b = a + len(expected)
            self.assertEqual(raw[trace[a][0] : trace[b - 1][1]], literal)

    def test_caption(self):
        name = "C++ < 10 &amp; 7 · **Echokardiographie**"
        self.assertEqual(plain(name, False), name)
        self.assertEqual(plain(name, False, True)[1][-1], (len(name) - 1, len(name)))

    def test_table(self):
        raw = "<table><tr><th>Marke</th><td>A &lt; B <sup>2</sup></td></tr></table>"
        text, m = plain(raw, True, True)
        self.assertIn("Marke | A < B 2", text)
        i = text.index("<")
        self.assertEqual(raw[slice(*m[i])], "&lt;")
        cells = list(cell_spans(2, raw))
        self.assertEqual([raw[c[4] : c[5]] for c in cells], ["Marke", "A &lt; B <sup>2</sup>"])

    def test_nested(self):
        raw = "<table><tr><td><table><tr><th>inside</th></tr></table></td><td>after</td></tr></table>"
        cells = list(cell_spans(2, raw))
        self.assertEqual(len(cells), 3)
        self.assertEqual(cells[0][1:3], (2, 1))
        self.assertEqual(cells[0][-2:], (2, 1))
        self.assertEqual(cells[2][1:3], (1, 2))
        self.assertEqual(raw[cells[0][4] : cells[0][5]], "inside")

    def test_table_context(self):
        raw = "BEFORE<table><caption>TITLE</caption><tr><th>POS</th><td>OTHER</td></tr></table>AFTER"
        cells = list(cell_spans(0, raw))
        tags = ["BEFORE", "TITLE", "POS", "AFTER"]
        mentions = [
            (n, 0, 0, 0, 0, raw.index(word), raw.index(word) + len(word)) for n, word in enumerate(tags)
        ]
        self.assertEqual(
            [x[1] for x in table_locations(raw, cells, mentions)], ["before", "caption", "cell", "after"]
        )

    def test_bad_table(self):
        with self.assertRaises(ValueError):
            list(cell_spans(0, "<table><tr><td>X</th></tr></table>"))

    def test_overlapping(self):
        with tempfile.TemporaryDirectory() as folder:
            write_tokenizers(Path(folder))
            tok = splitter(Path(folder) / "liquid/tokenizer.json")
        for s in ("ß–Δ  ≥ 𝑒𝑥𝑎𝑐𝑡 🩺 中文 ÄÜÖ\n" * 650, "Herzinsuffizienz " * 1800, "ß", "abc"):
            prev = 0
            points = list(windows(tok, s))
            self.assertEqual(len(points) > 1, len(s) > 10)
            for a, b, n in points:
                self.assertLessEqual(a, prev)
                self.assertGreater(b, prev)
                self.assertLessEqual(n, LIMIT)
                self.assertEqual(n, len(tok.encode(s[a:b], add_special_tokens=False).ids))
                if a:
                    self.assertEqual(len(tok.encode(s[a:prev], add_special_tokens=False).ids), OVERLAP)
                prev = b
            self.assertEqual(prev, len(s))

    def test_md_links(self):
        self.assertEqual(plain("[ECG](https://local.invalid/x) in 5 s"), "[ECG] in 5 s")

    def test_detection_failure(self):
        class Fake:
            def extract(self, *_, **kwargs):
                return [{"_truncated": True}]

        with self.assertRaisesRegex(ValueError, "truncation"):
            predict(Fake(), ["example"])

    def test_invalid_span(self):
        class Fake:
            def extract(self, *_, **kwargs):
                record = {k: [] for k, _, _ in FIELDS}
                record["test"] = [{"start": 0, "end": 3, "text": "ABC", "score": 0.5}]
                return [record]

        with self.assertRaisesRegex(ValueError, "offset"):
            predict(Fake(), ["ECG"])


class CandidateMapping(unittest.TestCase):
    def setUp(self):
        self.a = Alias(1, "surface", ("C1", "C2"), ("C1",))
        self.b = Alias(2, "other", ("C3",), ("C3",))
        self.c = Alias(3, "multi", ("C1", "C3"), ("C1", "C3"))
        self.d = Alias(4, "inactive", ("C4",), ())
        self.hits = [(self.a, 0.9999), (self.b, 0.92)]

    def test_exact(self):
        d = decide("surface", False, self.hits, self.a, lambda _: False)
        self.assertEqual((d.cui, d.reason), ("C1", "exact"))

    def test_ambiguity(self):
        for exact, reason in [(self.c, "ambiguous_exact"), (self.d, "inactive_exact")]:
            d = decide(exact.name, False, self.hits, exact, lambda _: False)
            self.assertIsNone(d.cui)
            self.assertEqual(d.reason, reason)

    def test_close(self):
        d = decide("surface", False, [(self.a, 1.0), (self.b, 0.9998)], self.a, lambda _: False)
        self.assertEqual(d.reason, "exact_tie")
        self.assertIsNone(d.cui)

    def test_bad_exact(self):
        d = decide("other", False, self.hits, self.b, lambda _: False)
        self.assertEqual(d.reason, "exact_not_confirmed")

    def test_guardrails(self):
        for name, flag, r in [
            ("use", True, "truncated"),
            ("A | BCD", False, "cell_boundary"),
            ("99", False, "short"),
            ("HF", False, "short"),
        ]:
            self.assertEqual(decide(name, flag, self.hits, None, lambda _: False).reason, r)

    def test_fuzzy(self):
        for first, s, r in [
            (self.a, 0.91, "semantic"),
            (self.a, 0.849, "low_score"),
            (self.a, 0.87, "small_margin"),
            (self.d, 0.93, "inactive_top"),
            (self.c, 0.96, "ambiguous_top"),
        ]:
            d = decide("test", False, [(first, s), (self.b, 0.849)], None, lambda _: False)
            self.assertEqual(d.reason, r)
        self.assertEqual(decide("test", False, self.hits, None, lambda _: True).reason, "truncated_top")

    def test_same_concept(self):
        v = Alias(5, "alias", ("C1",), ("C1",))
        self.assertEqual(
            decide(
                "test", False, [(self.a, 0.94), (v, 0.92), (self.b, 0.83)], None, lambda _: False
            ).reason,
            "semantic",
        )
        self.assertEqual(
            decide("test", False, [(self.a, 0.94), (v, 0.92)], None, lambda _: False).reason,
            "small_margin",
        )

    def test_inactive(self):
        self.assertEqual(decode((1, "name", "C1,C2", "")).active, ())

    def test_request_guard(self):
        validate_requests([{"id": "one", "text": "Hi"}])
        with self.assertRaises(ValueError):
            validate_requests([{"id": "one", "text": "Hi", "answer": "bad"}])
        with self.assertRaises(ValueError):
            validate_requests([{"id": "one", "text": "Hi"}] * 2)


if __name__ == "__main__":
    unittest.main()
