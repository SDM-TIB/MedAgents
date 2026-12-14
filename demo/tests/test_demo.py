"""Standard-library-only offline acceptance tests for the open excerpt."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from demo import DEFAULT_QUERY, IMAGE, RECORD, RIGHTS, ROOT, digest, load, search
from demo.__main__ import demonstrate, render
from demo.rebuild import reproduce


class OpenExcerpt(unittest.TestCase):
    def setUp(self):
        (ROOT / "runs").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "runs", prefix="demo-check-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for path in [IMAGE, RECORD, RIGHTS]:
            target = self.root / path
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / path, target)
        shutil.copytree(
            ROOT / "demo", self.root / "demo", ignore=shutil.ignore_patterns("tests", "__pycache__")
        )

    def command(self, *args):
        return subprocess.run(
            [sys.executable, "-E", "-B", "-S", "-m", "demo", *args],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )

    def test_isolated_copy_is_sufficient(self):
        first = self.command("--json")
        self.assertEqual(first.returncode, 0, first.stderr)
        second = self.command("--json")
        self.assertEqual(first.stdout, second.stdout)
        output = json.loads(first.stdout)
        self.assertEqual(output["opened"], "A2")
        self.assertEqual(output["scope"], "standalone_demo_only")
        self.assertEqual(len(output["results"][0]["boxes_px"]), 2)
        runs = list((self.root / "runs").iterdir())
        self.assertEqual(len(runs), 2)
        for path in runs:
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertIsNone(manifest["commit"])
            self.assertIsNone(manifest["abort"])
            for rel, expected in manifest["outputs_sha256"].items():
                self.assertEqual(digest((path / rel).read_bytes()), expected)
        self.assertEqual((runs[0] / "evidence.html").read_bytes(), (runs[1] / "evidence.html").read_bytes())

    def test_term_order_ties_and_fragment(self):
        r, _ = load()
        self.assertEqual([x["id"] for x in search(r, "document")], ["A1", "A2"])
        self.assertEqual([x["id"] for x in search(r, "heart document")], ["A2", "A1"])
        self.assertEqual(search(r, "POST-processing post")[0]["matched"], ["post", "processing"])
        self.assertEqual(search(r, "2013")[0]["kind"], "Sentence fragment")
        self.assertEqual(search(r, DEFAULT_QUERY)[0]["id"], "A2")
        self.assertEqual(search(r, ""), [])
        self.assertEqual(search(r, "unrelated"), [])

    def test_invalid_rank_and_no_fabricated_answer(self):
        self.assertEqual(self.command("document", "--open", "3").returncode, 2)
        self.assertEqual(self.command("document", "--open", "0").returncode, 2)
        result = json.loads(self.command("unrelated", "--json").stdout)
        self.assertIsNone(result["opened"])
        self.assertEqual(result["results"], [])
        self.assertNotIn("answer", result)

    def test_hash_and_rights_tampering(self):
        for rel in (IMAGE, RECORD, RIGHTS):
            path = self.root / rel
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                load(self.root)
            path.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "publisher PDF"):
            reproduce(b"changed", load(self.root)[0])

    def test_offline_view(self):
        with (
            patch("socket.socket.connect", side_effect=AssertionError("network")),
            patch("demo.journal.ROOT", self.root),
        ):
            result, file = demonstrate("document", 2)
        self.assertEqual(result["opened"], "A2")
        html = file.read_text()
        self.assertIn("connect-src 'none'", html)
        raw = html.split('id="data">')[1].split("</script>")[0]
        data = json.loads(raw)
        self.assertEqual(base64.b64decode(data["image"]), (self.root / IMAGE).read_bytes())
        self.assertEqual(data["record"]["authors"], result["authors"])
        self.assertEqual(data["record"]["license"], "CC-BY-4.0")
        malicious = "</script><script>window.injected=true</script>"
        self.assertNotIn(malicious, render(*load(self.root), malicious, None))
        if shutil.which("node"):
            subprocess.run(
                ["node", str(Path(__file__).with_name("check_view.cjs"))],
                input=html,
                text=True,
                check=True,
                timeout=5,
            )


if __name__ == "__main__":
    unittest.main()
