"""CPU checks for the same block merge as the large GPU job."""

import unittest
from unittest.mock import patch

try:
    import numpy as np
    import tokenizers  # noqa: F401
    import torch
except ImportError as missing:  # the pinned packages of requirements.txt are not installed
    raise unittest.SkipTest(str(missing)) from None

from step2.s5_umls_concept_search.index import embeddings as e


class Vectors(unittest.TestCase):
    def test_stream(self):
        target = torch.Generator().manual_seed(1)
        db = torch.nn.functional.normalize(torch.randn(281, 64, generator=target), dim=1).half()
        q = torch.nn.functional.normalize(torch.randn(28, 64, generator=target), dim=1).half()
        with patch.object(e, "BLOCK", 39), patch.object(e, "QB", 7):
            for src in (db, db.numpy()):
                ids, scores = e.search(q, src, k=32)
                values, idx = (q.float() @ db.float().T).topk(32)
                self.assertTrue(np.allclose(scores, values.numpy(), atol=1e-6))
                self.assertTrue(np.array_equal(ids, idx.numpy()))

    def test_equal(self):
        db = torch.eye(16).half()
        db[4] = db[1]
        with patch.object(e, "BLOCK", 3):
            i, s = e.search(db[1:2], db, k=2)
            self.assertEqual(i.tolist(), [[1, 4]])
            self.assertEqual(s.tolist(), [[1.0, 1.0]])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            e.search(torch.zeros(2, 8), torch.zeros(3, 8), k=5)
        with self.assertRaises(ValueError):
            e.search(torch.zeros(2, 8), torch.full((3, 8), float("nan")), k=2)


if __name__ == "__main__":
    unittest.main()
