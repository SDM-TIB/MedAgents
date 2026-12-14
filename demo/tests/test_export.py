"""Offline acceptance tests for the static site export.

Standard library only. Where Node is installed, the page's own script is also driven without a
browser. All scratch files go to a temporary folder below build/ and are removed afterwards.
"""

from __future__ import annotations

import base64
import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from demo import DEFAULT_QUERY, ROOT, digest, load, search, tokens
from demo.audit import (
    CHECKSUMS,
    COPIES,
    IMAGE_URI,
    PAGE,
    POLICY,
    REACHES_OUT,
    SITE_FILES,
    audit,
    checksums,
    outside_links,
    scan,
)
from demo.export import EXAMPLES, SOURCES, VERSION, compose

DRIVER = Path(__file__).with_name("check_site.cjs")
OUTSIDE = "https://example.org/"
SHEET_WIDTH = 944  # the display width check_site.cjs gives the crop


def tree(folder):
    """Relative name and bytes of every file below a folder."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


class StaticSite(unittest.TestCase):
    """Export once from a minimal copy of the checkout, then inspect that export."""

    @classmethod
    def setUpClass(cls):
        (ROOT / "build").mkdir(exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=ROOT / "build", prefix="demo-check-")
        cls.addClassCleanup(scratch.cleanup)
        cls.scratch = Path(scratch.name)
        cls.checkout = cls.scratch / "checkout"
        for name in COPIES:
            (cls.checkout / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, cls.checkout / name)
        shutil.copytree(
            ROOT / "demo", cls.checkout / "demo", ignore=shutil.ignore_patterns("tests", "__pycache__")
        )
        cls.exported = cls.module("demo.export", "--out", "build/first")
        cls.run_folder = cls.checkout / "build/first"
        cls.site = cls.run_folder / "site"
        cls.record, cls.image = load()

    @classmethod
    def module(cls, name, *args):
        """Run a module of the copy with site packages disabled."""
        return subprocess.run(
            [sys.executable, "-E", "-B", "-S", "-m", name, *args],
            cwd=cls.checkout,
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )

    def setUp(self):
        self.assertEqual(self.exported.returncode, 0, self.exported.stderr)
        self.page = (self.site / PAGE).read_text(encoding="utf-8")

    def changed(self, change=None, extra=None):
        """A copy of the site with an altered page or an extra entry, and a matching checksum list."""
        folder = Path(tempfile.mkdtemp(dir=self.scratch, prefix="changed-")) / "site"
        shutil.copytree(self.site, folder)
        if change:
            page = change(self.page)
            self.assertNotEqual(page, self.page, "The change did not apply")
            (folder / PAGE).write_text(page, encoding="utf-8")
        if extra:
            extra(folder)
        (folder / CHECKSUMS).write_bytes(
            checksums({n: d for n, d in tree(folder).items() if n in SITE_FILES})
        )
        return folder

    # The export itself

    def test_minimal_copy_exports_the_complete_site(self):
        files = tree(self.site)
        self.assertEqual(files.keys(), SITE_FILES)
        for name in COPIES:
            self.assertEqual(files[name], (ROOT / name).read_bytes(), name)
        self.assertEqual(files[CHECKSUMS], checksums(files))
        self.assertEqual(audit(self.site), sorted(SITE_FILES))
        self.assertIn("build/first/site/index.html", self.exported.stdout)

        manifest = json.loads((self.run_folder / "manifest.json").read_text())
        self.assertEqual(manifest["version"], VERSION)
        for field in ("abort", "commit", "seed", "model_revision"):
            self.assertIsNone(manifest[field], field)
        self.assertEqual(manifest["outputs_sha256"], {f"site/{n}": digest(d) for n, d in files.items()})
        for name in (
            *COPIES,
            "demo/export.py",
            "demo/audit.py",
            "demo/page/page.html",
            "demo/page/page.js",
        ):
            self.assertEqual(manifest["inputs_sha256"][name], digest((self.checkout / name).read_bytes()))

    def test_export_is_repeatable_and_never_replaced(self):
        again = self.module("demo.export", "--out", "build/second")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(tree(self.checkout / "build/second/site"), tree(self.site))

        before = tree(self.run_folder)
        taken = self.module("demo.export", "--out", "build/first")
        self.assertEqual(taken.returncode, 2)
        self.assertIn("already exists", taken.stderr)
        self.assertEqual(tree(self.run_folder), before)

        for place in ("elsewhere", "../outside", "build"):
            refused = self.module("demo.export", "--out", place)
            self.assertEqual(refused.returncode, 2, place)
        self.assertFalse((self.checkout / "elsewhere").exists() or (self.scratch / "outside").exists())

        unnamed = self.module("demo.export")
        self.assertEqual(unnamed.returncode, 0, unnamed.stderr)
        self.assertEqual(len(list((self.checkout / "build").glob("demo-site-*/site/index.html"))), 1)

    def test_audit_runs_from_the_command_line(self):
        self.assertEqual(self.module("demo.audit", "build/first/site").returncode, 0)
        stopped = self.module("demo.audit", "build/first")
        self.assertEqual(stopped.returncode, 2)
        self.assertIn("Audit stopped", stopped.stderr)

    # The page

    def test_page_stands_alone(self):
        found = scan(self.page)
        self.assertIn(
            ("meta", {"http-equiv": "Content-Security-Policy", "content": POLICY}), found.elements
        )
        (crop,) = found.values("src")
        self.assertEqual(base64.b64decode(crop.removeprefix(IMAGE_URI)), (ROOT / COPIES[2]).read_bytes())
        payload = json.loads(found.blocks[1][2])
        self.assertEqual(payload, {"record": self.record, "examples": EXAMPLES, "query": DEFAULT_QUERY})
        links = set(found.values("href"))
        self.assertEqual(links - SITE_FILES, outside_links(self.record))
        self.assertEqual(links & SITE_FILES, SITE_FILES - {PAGE})
        self.assertNotIn("\r", self.page)

    def test_credit_and_limits_are_readable_without_script(self):
        text = scan(self.page).text()
        record = self.record
        expected = [
            record["title"],
            " · ".join(record["authors"]),
            record["journal"],
            record["copyright"],
            record["changes"],
            record["doi"],
            record["pdf_sha256"],
            record["image_sha256"],
            "Creative Commons Attribution 4.0 International",
            "No endorsement is implied.",
            "No model, no generated answer, no clinical guidance.",
            "it performs no inference",
            *(passage["text"] for passage in record["passages"]),
        ]
        for words in expected:
            self.assertIn(words, text)
        self.assertNotIn("${", self.page.split("<script>")[0], "A placeholder was left unfilled")

    def test_record_text_is_shown_as_text(self):
        hostile = copy.deepcopy(self.record)
        hostile["title"] = "</script><script>window.injected=true</script>"
        hostile["changes"] = '<img src="x" onerror="1"> & "quoted"'
        hostile["passages"][0]["text"] = "<b>bold</b> ${policy} $"
        found = scan(compose(hostile, self.image))
        self.assertEqual([tag for tag, _ in found.elements].count("script"), 2)
        self.assertEqual([tag for tag, _ in found.elements].count("img"), 1)
        self.assertNotIn("b", {tag for tag, _ in found.elements})
        for words in (hostile["title"], hostile["changes"], hostile["passages"][0]["text"]):
            self.assertIn(words, found.text())
        self.assertEqual(json.loads(found.blocks[1][2])["record"], hostile)

    def test_page_sources_hold_no_address_and_no_embedded_file(self):
        for path in sorted(SOURCES.iterdir()):
            text = path.read_text(encoding="utf-8")
            for fragment in ("://", "<svg", ";base64,", "url(", "@import"):
                self.assertNotIn(fragment, text, path.name)
        self.assertIsNone(REACHES_OUT.search((SOURCES / "page.js").read_text(encoding="utf-8")))

    # The content filter

    def test_audit_refuses_foreign_files(self):
        def note(folder):
            (folder / "notes.txt").write_text("An unrelated note")

        def desktop_file(folder):
            (folder / ".DS_Store").write_bytes(b"\0")

        def extra_folder(folder):
            (folder / "docs/more").mkdir()

        def link(folder):
            (folder / "docs/copy.tsv").symlink_to(folder / COPIES[0])

        def no_checksums(folder):
            (folder / CHECKSUMS).unlink()

        def other_crop(folder):
            (folder / COPIES[2]).write_bytes((folder / COPIES[2]).read_bytes() + b" ")

        cases = {
            "Not part of the example: notes.txt": note,
            r"Not part of the example: \.DS_Store": desktop_file,
            "Not part of the example: docs/more": extra_folder,
            "copy.tsv is a link": link,
            "An asset differs from the rights register": other_crop,
        }
        for message, extra in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                audit(self.changed(extra=extra))

        folder = self.changed()
        no_checksums(folder)
        with self.assertRaisesRegex(ValueError, "Missing: SHA256SUMS"):
            audit(folder)
        (folder / CHECKSUMS).write_text("0" * 64 + "  index.html\n")
        with self.assertRaisesRegex(ValueError, "checksum list"):
            audit(folder)

    def test_audit_refuses_foreign_page_content(self):
        query = f'"query": "{DEFAULT_QUERY}"'
        script = "<script>\n"
        cases = {
            "only image": lambda p: p.replace("</main>", f'<img src="{OUTSIDE}pixel.png"></main>'),
            "embeds another file": lambda p: p.replace("</main>", f"<p>{IMAGE_URI}AAAA</p></main>"),
            "embeds or loads": lambda p: p.replace(
                "</head>", '<link rel="stylesheet" href="more.css"></head>'
            ),
            "inline handler": lambda p: p.replace("<main>", '<main onclick="void 0">'),
            "A style loads": lambda p: p.replace("</style>", "body{background:url(more.png)}</style>"),
            "content security policy": lambda p: p.replace("connect-src 'none'", "connect-src *"),
            "link leads outside": lambda p: p.replace("</main>", f'<a href="{OUTSIDE}">more</a></main>'),
            "names an address": lambda p: p.replace("</main>", f"<p>See {OUTSIDE}more</p></main>"),
            "Unexpected embedded data": lambda p: p.replace(query, query + ', "answer": "Yes"'),
            "differs from the registered record": lambda p: p.replace(
                "Complete sentence", "Recommendation"
            ),
            "outside the excerpt": lambda p: p.replace(query, '"query": "heart failure"'),
            "network, storage or navigation": lambda p: p.replace(script, script + 'fetch("more.json");\n'),
            "Unexpected script blocks": lambda p: p.replace("</body>", "<script>void 0</script></body>"),
        }
        for message, change in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                audit(self.changed(change))

    # The page's script, driven without a browser

    def drive(self, steps, page=None):
        done = subprocess.run(
            ["node", str(DRIVER), json.dumps(steps)],
            input=page or self.page,
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        return done, (json.loads(done.stdout) if done.returncode == 0 else None)

    def assert_consistent(self, state, selected):
        """One observed state of the page agrees with demo.search and the registered boxes."""
        record, query = self.record, state["query"]
        expected = search(record, query)
        self.assertEqual([hit["id"] for hit in state["hits"]], [hit["id"] for hit in expected], query)
        for shown, hit in zip(state["hits"], expected, strict=True):
            self.assertEqual(shown["text"], hit["text"])
            self.assertEqual({word.lower() for word in shown["marked"]}, set(hit["matched"]), query)
            self.assertTrue(set().union(*map(tokens, shown["marked"])) <= tokens(query))
            self.assertIn(f"{hit['id']} · {hit['kind']} · {len(hit['matched'])} shared term", shown["meta"])
            self.assertEqual(
                shown["action"], "Highlighted in the crop" if shown["pressed"] else "Show in the crop"
            )
        self.assertEqual(
            [hit["id"] for hit in state["hits"] if hit["pressed"]], [selected] if selected else []
        )

        width, height = record["size_px"]
        boxes = next((p["boxes_px"] for p in record["passages"] if p["id"] == selected), [])
        self.assertEqual(len(state["boxes"]), len(boxes))
        for style, (left, top, right, bottom) in zip(state["boxes"], boxes, strict=True):
            geometry = {"left": left / width, "top": top / height, "width": (right - left) / width}
            geometry["height"] = (bottom - top) / height
            for side, share in geometry.items():
                self.assertTrue(style[side].endswith("%"))
                self.assertAlmostEqual(float(style[side][:-1]), 100 * share, places=9)

        trace = state["trace"]
        self.assertEqual(trace["terms"], " · ".join(sorted(tokens(query))) or "None")
        self.assertEqual(
            trace["shared"], " · ".join(f"{h['id']}: {', '.join(h['matched'])}" for h in expected) or "None"
        )
        if selected:
            self.assertEqual(state["selection"].split(" · ")[0], selected)
            self.assertTrue(trace["selected"].startswith(selected + " · "))
            self.assertEqual(trace["boxes"], " ".join(map(json.dumps, boxes)))
            self.assertEqual(state["status"], f"{len(expected)} of {len(record['passages'])} passages")
        else:
            self.assertEqual(state["selection"], "Nothing highlighted")
            self.assertEqual((trace["selected"], trace["boxes"]), ("None", "None"))

    @unittest.skipUnless(shutil.which("node"), "Node is not installed")
    def test_search_in_the_page_agrees_with_python(self):
        queries = [
            "document",
            "heart document",
            "POST-processing post",
            "2013",
            "",
            "unrelated",
            "Document, separate; DOCUMENT!",
            "relative_to \u0130stanbul \u212aelvin",  # lowercasing must agree outside ASCII too
            DEFAULT_QUERY,
        ]
        done, result = self.drive([{"type": "query", "value": query} for query in queries])
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(result["examples"], EXAMPLES)
        selected = None
        for state in result["states"]:
            ranked = [hit["id"] for hit in search(self.record, state["query"])]
            # A selected passage stays selected while it still matches. Otherwise the first hit opens.
            selected = selected if selected in ranked else (ranked[0] if ranked else None)
            self.assert_consistent(state, selected)
        self.assertEqual(result["states"][0]["query"], DEFAULT_QUERY)
        self.assertEqual(result["states"][5]["status"], "Type a word that appears in the excerpt")
        self.assertEqual(result["states"][6]["status"], "No matching words in this excerpt")

    @unittest.skipUnless(shutil.which("node"), "Node is not installed")
    def test_selecting_a_match_moves_the_highlight(self):
        steps = [
            {"type": "example", "index": 0},
            {"type": "click", "index": 0},
            {"type": "query", "value": "document 2013"},
            {"type": "click", "index": 1},
            {"type": "query", "value": "2013"},
            {"type": "key", "key": "a"},
            {"type": "key", "key": "Enter"},
        ]
        done, result = self.drive(steps)
        self.assertEqual(done.returncode, 0, done.stderr)
        opening, example, first, retyped, second, narrowed, typed, entered = result["states"]
        width = self.record["size_px"][0]

        self.assert_consistent(opening, "A2")
        self.assertEqual(opening["selection"], "A2 · 2 highlighted boxes")
        self.assertEqual(opening["scrollLeft"], SHEET_WIDTH * 825 / width)

        self.assertEqual(example["query"], EXAMPLES[0])
        self.assert_consistent(example, "A2")
        self.assert_consistent(first, "A1")
        self.assertEqual(first["selection"], "A1 · 1 highlighted box")
        self.assertEqual(first["scrollLeft"], SHEET_WIDTH * 12 / width)
        self.assert_consistent(retyped, "A1")
        self.assert_consistent(second, "A2")
        self.assert_consistent(narrowed, "A1")
        self.assertEqual((typed["blurred"], entered["blurred"]), (0, 1))

    @unittest.skipUnless(shutil.which("node"), "Node is not installed")
    def test_driver_notices_a_page_that_reaches_out(self):
        for call in (
            'fetch("more.json");',
            "new Image();",
            "navigator.onLine;",
            'localStorage.getItem("q");',
        ):
            done, _ = self.drive([], self.page.replace("<script>\n", "<script>\n" + call + "\n"))
            self.assertNotEqual(done.returncode, 0, call)
            self.assertIn("The page reached for", done.stderr)


if __name__ == "__main__":
    unittest.main()
