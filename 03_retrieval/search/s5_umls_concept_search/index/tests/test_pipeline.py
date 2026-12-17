"""The whole path on invented inputs: vocabulary, corpus units, recognition, vectors, index, checks, questions."""

import contextlib
import hashlib
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
    import tokenizers  # noqa: F401
    import torch  # noqa: F401

    from step2.s5_umls_concept_search.index import sources
except ImportError as missing:  # the pinned packages of requirements.txt are not installed
    raise unittest.SkipTest(str(missing)) from None

from step2.s5_umls_concept_search.index import (
    assemble,
    common,
    embeddings,
    lexicon,
    pack,
    positions,
    query,
    synthetic,
    verify,
    worker,
)
from step2.s5_umls_concept_search.index.recognize import FIELDS, THRESHOLD
from step2.s5_umls_concept_search.index.synthetic import ASPIRIN, ECG, FAILURE, FRENCH, HYPER, IMAGES, LONG

SIZES = {"pages": 3, "units": 7, "figures": 1, "cells": 4, "confirmed_regions": 1}


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(path):
    """Every stored row of the index, for a comparison of two builds."""
    with contextlib.closing(sqlite3.connect(path)) as db:
        tables = [r[0] for r in db.execute("select name from sqlite_master where type='table' order by 1")]
        return {
            t: sorted(db.execute(f'select * from "{t}"'), key=repr) for t in tables if t[:6] != "sqlite"
        }


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = contextlib.ExitStack()
        cls.addClassCleanup(cls.stack.close)
        base = Path(cls.stack.enter_context(tempfile.TemporaryDirectory()))
        cls.root = base / "root"
        cls.work = work = base / "run"
        cls.gpu = work / "lease-1/result"
        for folder in (work / "artifacts", work / "scratch", work / "inputs", cls.gpu):
            folder.mkdir(parents=True)
        a, tmp, inputs = work / "artifacts", work / "scratch", work / "inputs"
        for module in (common, assemble, positions, verify):
            for name, value in (("WORK", work), ("A", a), ("TMP", tmp), ("I", inputs)):
                if hasattr(module, name):
                    cls.stack.enter_context(patch.object(module, name, value))
        cls.stack.enter_context(patch.dict(common.EDITION, SIZES))
        cls.stack.enter_context(patch.object(worker, "OUT", cls.gpu))
        cls.stack.enter_context(patch.object(worker, "log", lambda *_, **__: None))

        # Vocabulary and packed names
        synthetic.write_mrconso(inputs / "MRCONSO.RRF")
        cls.atoms = lexicon.pairs(inputs / "MRCONSO.RRF", tmp / "pairs.unsorted")
        lexicon.order(tmp / "pairs.unsorted", tmp / "de_en.sorted", tmp)
        db, names, cls.pairs, cls.ambiguous = lexicon.table(tmp / "de_en.sorted", tmp / "aliases.working")
        lexicon.seal(db)
        (tmp / "aliases.working").rename(a / "aliases.sqlite")
        common.save(
            a / "aliases.json", {"rows": names, "pairs": cls.pairs, "sha256": digest(a / "aliases.sqlite")}
        )
        size = synthetic.write_tokenizers(inputs)
        _, cls.cut = pack.tokenize(
            a / "aliases.sqlite", inputs / "bioelx/tokenizer.json", tmp / "kb.npy", names
        )

        # Corpus units and model windows
        cls.pages, extra, placements, readings, exported = synthetic.corpus()
        out = [a / "pages.jsonl", a / "figures.jsonl", a / "units.jsonl", tmp / "windows.jsonl"]
        cls.source = sources.units(
            cls.pages, extra, placements, readings, exported, inputs / "liquid/tokenizer.json", out
        )
        common.save(a / "source-manifest.json", dict(**cls.source, hashes={f.name: digest(f) for f in out}))
        corpus_db, manifest = synthetic.write_edition(cls.root, cls.pages, readings)
        cls.stack.enter_context(patch.object(verify, "CORPUS", digest(corpus_db)))
        cls.stack.enter_context(patch.object(verify, "FIGURES", digest(manifest)))

        # The worker steps with stand-in models
        cls.liquid, cls.bio = synthetic.Recogniser(), synthetic.Encoder(size)
        windows = list(common.rows(tmp / "windows.jsonl"))
        strings, spans = worker.ner(cls.liquid, windows)
        token = embeddings.tokenizer(inputs / "bioelx")
        ids, cut = embeddings.pack(token, strings)
        with (cls.gpu / "terms.jsonl").open("x") as f:
            for row in zip(range(len(strings)), strings, cut, strict=True):
                print(json.dumps(row, ensure_ascii=False), file=f)
        mentions = embeddings.embed(cls.bio, ids)
        np.save(cls.gpu / "mentions.f16.npy", mentions.numpy(), allow_pickle=False)
        kb = embeddings.embed(cls.bio, np.load(tmp / "kb.npy"))
        worker.save_kb(kb)
        top, scores = embeddings.search(mentions, kb)
        np.save(cls.gpu / "top_ids.npy", top, allow_pickle=False)
        np.save(cls.gpu / "top_scores.npy", scores, allow_pickle=False)
        common.save(cls.gpu / "pilot.json", {"passed": True})
        models = [p for p in sorted(inputs.rglob("*")) if p.is_file() and p.parent != inputs]
        cls.meta = {
            "abort": None,
            "fields": FIELDS,
            "list_threshold": THRESHOLD,
            "spans": spans,
            "terms": len(strings),
            "input": {
                "aliases": names,
                "seed": common.SEED,
                "protocol": common.PROTOCOL_SHA256,
                "revisions": common.MODELS,
                "hashes": {
                    "windows.jsonl": digest(tmp / "windows.jsonl"),
                    **{str(p.relative_to(inputs)): digest(p) for p in models},
                },
            },
            "outputs": {
                p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(cls.gpu.iterdir())
            },
        }
        common.save(cls.gpu / "worker.json", cls.meta)
        common.save(work / "gpu.json", {"lease": "lease-1", "manifest": digest(cls.gpu / "worker.json")})
        cls.files = assemble.gpu_files()
        cls.log = {"inputs": {}, "outputs": {}}
        assemble.assemble(tmp / "assembly.sqlite", cls.log, cls.files)
        cls.index = a / "index.sqlite"

    def setUp(self):
        self.db = verify.connect(self.index)
        self.addCleanup(self.db.close)

    def link(self, where, *args):
        return self.db.execute(
            "select cui,reason,matched_text,raw_text from links where " + where, args
        ).fetchall()

    def test_vocabulary(self):
        self.assertEqual((self.atoms, self.pairs, self.ambiguous, self.cut), (51, 49, 1, 0))
        with contextlib.closing(sqlite3.connect(common.A / "aliases.sqlite")) as db:
            rows = {r[0]: r[1:] for r in db.execute("select name,cuis,active from alias")}
            ids = [r[0] for r in db.execute("select name from alias order by id")]
        self.assertEqual(ids, sorted(ids, key=str.encode))
        self.assertEqual(rows["hypertonie"], (HYPER, HYPER))
        self.assertEqual(rows["cold"], ("S0000003,S0000004", "S0000003,S0000004"))
        self.assertEqual(rows["aspirin"], (ASPIRIN, ""))
        self.assertEqual(rows["ecg"], (ECG, ECG))
        self.assertFalse(any(FRENCH in r[0] for r in rows.values()))
        packed = np.load(common.TMP / "kb.npy")
        self.assertEqual((packed.shape, str(packed.dtype)), ((48, 25), "int32"))

    def test_units(self):
        self.assertEqual(
            self.source["channels"], {"ocr": 3, "table": 1, "editor": 1, "caption": 1, "lettering": 1}
        )
        counts = self.source["counts"]
        self.assertEqual(
            (counts["blank_pages"], counts["long_units"], counts["excluded_crop_regions"]), (1, 1, 1)
        )
        units = {u["uid"]: u for u in common.rows(common.A / "units.jsonl")}
        body = self.pages["doc-a_p001"]["content_md"]
        for u in units.values():
            if u["page_id"] == "doc-a_p001" and "page_start" in u:
                self.assertEqual(body[u["page_start"] : u["page_start"] + len(u["raw"])], u["raw"])
        self.assertEqual(units[1]["text"], "\nDiagnose | Hypertension | \n\nCold | Aspirin | \n")
        self.assertEqual(units[2]["figure_refs"], ["doc-a_p001_f001"])
        self.assertEqual(
            (units[4]["box_px"], units[4]["box_per_mille"]), ([100, 200, 250, 400], [0, 0, 500, 500])
        )
        self.assertEqual(len(units[6]["windows"]), 2)

    def test_codes_and_offsets(self):
        body = self.pages["doc-a_p001"]["content_md"]
        seen = set()
        for cui, reason, start, end, raw_start, raw_end, model, raw, surface in self.db.execute(
            """select cui,reason,page_start,page_end,raw_start,raw_end,matched_text,raw_text,surface
               from links where page_id='doc-a_p001' and channel='ocr'"""
        ):
            self.assertEqual(body[start:end], raw)
            self.assertEqual((model.lower(), raw.lower()), (surface, surface))
            seen.add((surface, cui, reason, raw_start, raw_end))
        self.assertEqual(
            seen,
            {
                ("hypertonie", HYPER, "exact", 14, 24),
                ("herzinsuffizienz", FAILURE, "exact", 31, 47),
                ("ecg", ECG, "exact", 54, 57),
            },
        )
        # The model text has neither the heading mark nor the entity, so both positions differ.
        start, raw_start = self.db.execute(
            "select start,raw_start from links where surface='ecg'"
        ).fetchone()
        self.assertEqual((start, raw_start), (44, 54))
        self.assertEqual(
            self.link("channel='editor' order by start,end"),
            [
                (HYPER, "semantic", "Arterial Hypertension", "Arterial Hypertension"),
                (HYPER, "exact", "Hypertension", "Hypertension"),
            ],
        )
        self.assertEqual(
            self.link("channel='caption'"), [(FAILURE, "exact", "Heart failure", "Heart failure")]
        )
        self.assertEqual(self.link("channel='lettering'"), [(HYPER, "exact", "Hypertonie", "Hypertonie")])
        self.assertEqual(
            [r[:3] for r in self.link("page_id='doc-b_p001' and block_num=0 order by start")],
            [
                (HYPER, "exact", "Hypertension"),
                (FAILURE, "exact", "heart failure"),
                (None, "ambiguous_exact", "cold"),
            ],
        )
        self.assertEqual(
            self.db.execute(
                "select group_concat(cui) from ambiguous_exact where surface='cold'"
            ).fetchone()[0],
            "S0000003,S0000004",
        )
        self.assertFalse(
            self.db.execute("select 1 from term where cui is not null and score<0.85").fetchall()
        )

    def test_table(self):
        rows = self.db.execute(
            """select t.surface,t.reason,t.cui,l.part,l.row_ordinal,l.cell_ordinal,l.tag
               from table_location l join mention m using(mid) join term t using(tid) order by m.start,m.end"""
        ).fetchall()
        self.assertEqual(
            rows,
            [
                ("diagnose | hypertension", "cell_boundary", None, "boundary", None, None, None),
                ("hypertension", "exact", HYPER, "cell", 1, 2, "td"),
                ("cold", "ambiguous_exact", None, "cell", 2, 1, "td"),
                ("aspirin", "inactive_exact", None, "cell", 2, 2, "td"),
            ],
        )

    def test_long_block(self):
        rows = self.db.execute(
            """select m.start,m.end,m.raw_start,m.windows_json,u.windows_json from mention m join unit u using(uid)
               where u.block_num=1 and u.page_id='doc-b_p001'"""
        ).fetchall()
        self.assertEqual(len(rows), 1)
        start, end, raw_start, used, windows = rows[0]
        self.assertEqual((start, raw_start, LONG[start:end]), (2500, 2500, "hypertension"))
        self.assertEqual(len(json.loads(used)), 2)
        self.assertEqual(sorted(json.loads(used)), [w[0] for w in json.loads(windows)])

    def test_posting(self):
        rows = {(r[0], r[1]): r[2:] for r in self.db.execute("select * from posting")}
        # cui, image -> ocr, table, editor, caption, lettering, printed, recovered, generated, exact, semantic
        self.assertEqual(
            rows,
            {
                (HYPER, IMAGES[1]): (1, 1, 1, 0, 1, 0, 0, 0, 1, 1),
                (FAILURE, IMAGES[1]): (1, 0, 0, 1, 0, 1, 0, 0, 1, 0),
                (ECG, IMAGES[1]): (1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
                (HYPER, IMAGES[3]): (1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
                (FAILURE, IMAGES[3]): (1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
            },
        )
        self.assertEqual(self.db.execute("select count(*) from page where empty").fetchone()[0], 1)
        stats = common.load(common.A / "index.json")
        self.assertEqual(stats["sha256"], digest(self.index))
        self.assertEqual((stats["stats"]["cuis"], stats["stats"]["linked_images"]), (3, 2))
        self.assertEqual(stats["metadata"]["role"], "search_only")

    def test_verification(self):
        sources_found = verify.rejoin(self.db, self.root)
        self.assertEqual((sources_found["units"], sources_found["postings"]), (7, 5))
        self.assertEqual(
            sources_found["mentions"], self.db.execute("select count(*) from mention").fetchone()[0]
        )
        self.assertFalse(any(verify.consistency(self.db).values()))
        vectors = verify.numeric(self.gpu, self.meta)
        self.assertEqual(vectors["products_checked"], self.meta["terms"] * 32)
        self.assertLess(vectors["max_exhaustive_score_delta"], 3e-5)

    def test_verification_detects_changes(self):
        changes = {
            "offset": "update mention set start=start+1,end=end+1 where mid=0",
            "source": "update unit set raw_text=raw_text||' ' where uid=0",
            "posting": f"update posting set caption=1 where cui='{ECG}'",
            "box": "update unit set box_px_json='[0,0,1,1]' where channel='lettering'",
        }
        for name, sql in changes.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                copy = Path(folder) / "index.sqlite"
                shutil.copyfile(self.index, copy)
                copy.chmod(0o600)
                with contextlib.closing(sqlite3.connect(copy)) as db:
                    self.assertEqual(db.execute(sql).rowcount, 1)
                    db.commit()
                with (
                    contextlib.closing(verify.connect(copy)) as db,
                    self.assertRaises((ValueError, KeyError)),
                ):
                    verify.rejoin(db, self.root)
        with tempfile.TemporaryDirectory() as folder:
            for name in ("top_ids.npy", "mentions.f16.npy", "kb.f16.npy", "terms.jsonl"):
                shutil.copyfile(self.gpu / name, Path(folder) / name)
            scores = np.load(self.gpu / "top_scores.npy")
            scores[0, 0] -= 0.001
            np.save(Path(folder) / "top_scores.npy", scores)
            with self.assertRaisesRegex(ValueError, "raw product"):
                verify.numeric(Path(folder), self.meta)

    def test_separate_position_pass(self):
        """The run built positions first and added concepts later. Both orders must store the same rows."""
        with contextlib.ExitStack() as stack:
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory())) / self.work.name
            for name in ("artifacts", "scratch"):
                (tmp / name).mkdir(parents=True)
            for f in common.A.iterdir():
                if f.name not in ("index.sqlite", "index.json"):
                    shutil.copyfile(f, tmp / "artifacts" / f.name)
            shutil.copyfile(common.TMP / "windows.jsonl", tmp / "scratch/windows.jsonl")
            for module in (common, assemble, positions):
                for name, value in (("A", tmp / "artifacts"), ("TMP", tmp / "scratch"), ("WORK", tmp)):
                    if hasattr(module, name):
                        stack.enter_context(patch.object(module, name, value))
            stack.enter_context(patch.object(positions, "rejoin", lambda db: verify.rejoin(db, self.root)))
            stage = contextlib.contextmanager(lambda *_: (yield {"inputs": {}, "outputs": {}}))
            stack.enter_context(patch.object(positions, "stage", stage))
            positions.prepare(self.files)
            log = {"inputs": {}, "outputs": {}}
            assemble.assemble(tmp / "scratch/assembly.sqlite", log, self.files)
            self.assertIn("positions.sqlite", log["inputs"])
            self.assertEqual(dump(tmp / "artifacts/index.sqlite"), dump(self.index))

    def questions(self, folder, **options):
        items = [
            {"id": "de", "text": "Hypertonie"},
            {"id": "en", "text": "Die Hypertension und ECG"},
            {"id": "new", "text": "High blood pressure, filler term n07"},
            {"id": "none", "text": "Figure 1"},
            {"id": "empty", "text": ""},
        ]
        with (
            patch.object(query, "extractor", lambda *_: self.liquid),
            patch.object(embeddings, "load_model", lambda *_: self.bio),
        ):
            return items, query.link_texts(folder, items, **options)

    def test_questions(self):
        items, out = self.questions(self.work, candidates=True)
        self.assertEqual([x["id"] for x in out], [x["id"] for x in items])
        self.assertEqual([x["cuis"] for x in out], [[HYPER], [HYPER, ECG], [HYPER, "S0000107"], [], []])
        for x, item in zip(out, items, strict=True):
            self.assertEqual(x["index_sha256"], digest(self.index))
            for m in x["mentions"]:
                self.assertEqual(item["text"][m["start"] : m["end"]], m["text"])
                self.assertEqual(len(m["candidates"]), 32)
        self.assertEqual(
            [(m["start"], m["end"], m["source"]) for m in out[1]["mentions"]],
            [(4, 16, "cached"), (21, 24, "cached")],
        )
        self.assertEqual(
            [(m["reason"], m["source"]) for m in out[2]["mentions"]], [("exact", "computed")] * 2
        )
        stored = self.db.execute("select score,margin from term where surface='hypertonie'").fetchone()
        self.assertEqual((out[0]["mentions"][0]["score"], out[0]["mentions"][0]["margin"]), stored)

    def test_delivered_folder(self):
        """The handed-over layout: index at the top, every other file below Daten."""
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name in ("index.sqlite", "index.json"):
                shutil.copyfile(common.A / name, folder / name)
            shutil.copytree(self.gpu, folder / "Daten")
            shutil.copyfile(common.A / "aliases.sqlite", folder / "Daten/aliases.sqlite")
            shutil.copytree(self.work / "inputs", folder / "Daten/inputs")
            _, out = self.questions(folder)
            _, reference = self.questions(self.work)
            self.assertEqual(out, reference)
            (folder / "Daten/kb.f16.npy").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                self.questions(folder)

    def test_request_fields(self):
        for bad in (
            [{"id": "a", "text": "x", "answer": "y"}],
            [{"id": "a", "text": "x"}] * 2,
            [{"id": "", "text": "x"}],
        ):
            with self.assertRaises(ValueError):
                query.link_texts(self.work, bad)
        self.assertEqual(query.link_texts(self.work, []), [])


if __name__ == "__main__":
    unittest.main()
