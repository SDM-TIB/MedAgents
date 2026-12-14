import copy
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from benchmark.construct import split
from benchmark.verification import read
from benchmark.verification.gaps import Registry, probe
from corpus.pipeline import materialize


def fake(i, family, kind="text"):
    positive = bool(kind)
    return {
        "seed_id": str(i),
        "family_id": family,
        "task_type": "entity_target",
        "evidence_statements_required": int(positive),
        "hops_declared": int(positive),
        "statement_ids": [str(i)] if positive else [],
        "derived": None,
        "origin": "brink" if positive else "gap",
        "question_expert": f"Find the symbol in cell {i}.",
        "question_patient": f"What mark is in cell {i}?",
        "reference_answer": "Circle",
        "reference_answer_patient": "Circle",
        "answerable": positive,
        "verbalizer": "fixed",
        "verification_id": "technical",
        "evidence": [
            {
                "kind": kind,
                "page_id": family + "_p0001",
                "image_sha256": hashlib.sha256(family.encode()).hexdigest(),
            }
        ]
        if positive
        else [],
    }


class Bench(unittest.TestCase):
    def setUp(self):
        self.items = [fake(i, f"f{i // 2}", "figure" if i % 3 == 1 else "text") for i in range(10)]
        self.items.extend([fake(10, "f2", None), fake(11, "f0", None)])

    def test_family(self):
        result = split.allocate(self.items)
        self.assertEqual(result, split.allocate(self.items[::-1]))
        self.assertEqual(len(result), 5)
        self.assertEqual(set(result.values()), {"dev", "test"})
        qs = [q for i in self.items for q in split.expand(i, result[i["family_id"]])]
        sides = split.validate(qs)
        self.assertEqual(sum(map(len, sides.values())), 24)
        self.assertEqual(split.totals(qs)["primary_pairs"], 10)
        self.assertTrue(
            all(not q["criteria"] and q["reference"] is None for q in qs if not q["answerable"])
        )
        self.assertTrue(all(len(q["question_id"]) == 20 for q in qs))
        qs[0]["split"] = "test" if qs[0]["split"] == "dev" else "dev"
        with self.assertRaises(ValueError):
            split.validate(qs)

    def test_duplicate(self):
        items = copy.deepcopy(self.items)
        items[1]["question_patient"] = items[0]["question_patient"].upper().replace(" ", "  ")
        self.assertEqual(len(split.duplicate_filter(items)), len(items) - 1)
        self.assertEqual(split.duplicate_filter(items), split.duplicate_filter(items[::-1]))
        with self.assertRaises(ValueError):
            split.duplicate_filter(items + [items[0]])

    def test_leakage(self):
        q = list(split.expand(self.items[0], "dev")) + list(split.expand(self.items[3], "test"))
        q[-1]["evidence"][0]["image_sha256"] = q[0]["evidence"][0]["image_sha256"]
        with self.assertRaisesRegex(ValueError, "images"):
            split.validate(q)

    def test_targets(self):
        item = fake(0, "f")
        self.assertEqual(len(split.criteria(item, "expert")), 1)
        item.update(task_type="mh_compare", reference_answer="Left: Class I; right: Class II.")
        self.assertEqual(len(split.criteria(item, "expert")), 2)
        item["reference_answer"] = "Only one class"
        with self.assertRaises(ValueError):
            split.criteria(item, "expert")

    def test_geometry(self):
        self.assertEqual(read.box([100, 456, 700, 552], 1100, 1556), [93, 686, 787, 883])
        self.assertEqual(read.box([0, 0, 1000, 1000], 91, 91), [0, 0, 91, 91])
        for r in ([True, 2, 3, 4], [4, 2, 3, 5], [-1, 0, 1000, 5], [0, 0, 1.1, 2]):
            with self.assertRaises(ValueError):
                read.box(r, 1100, 1500)
        self.assertFalse(read.verdict({"reason": "different", "ok": False}, ["ok"]))
        with self.assertRaises(ValueError):
            read.verdict({"reason": "X", "ok": "true"}, ["ok"])
        self.assertIsNone(read.locations({"decision": "reject", "reason": "unclear"}, []))

    def test_gap(self):
        registry = Registry(
            {
                "a": ["Test-1 graph", "more examples"],
                "b": ["Ärztlicher Überblick 21"],
                "c": ["Condi-\ntion found"],
                "d": ["Test1 and condition"],
            }
        )
        self.assertEqual(registry.matches("arztlicher"), {"b"})
        self.assertEqual(registry.matches("21"), {"b"})
        self.assertFalse(registry.matches("graph more"))
        self.assertEqual(registry.matches("test 1"), {"a", "d"})
        scan = probe(registry, {"target": ["test 1"], "context": ["condition"]})
        self.assertEqual(scan["joint_pages"], 1)
        self.assertEqual(scan["setting_pages"], ["c", "d"])
        self.assertIn("a", scan["controls"])

    def test_original_pixels(self):
        with TemporaryDirectory() as tmp, patch.object(materialize, "ROOT", Path(tmp)):
            rel = "build/figures/hash-001.png"
            path = Path(tmp) / rel
            path.parent.mkdir(parents=True)
            image = Image.new("RGB", (20, 20), "red")
            image.crop((1, 5, 7, 10)).save(path)
            b = {"file": rel, "sha256": read.sha(path), "box": [1, 5, 7, 10]}
            materialize.check_figure(image, b, "hash", 1)
            image.putpixel((3, 7), (0, 0, 0))
            with self.assertRaisesRegex(ValueError, "pixels"):
                materialize.check_figure(image, b, "hash", 1)


if __name__ == "__main__":
    unittest.main()
