"""Tests for unified P6 figure-text indexing, search modes, read_page and agent context."""

from __future__ import annotations

import json
import sqlite3
from unittest.mock import patch

import pytest
from PIL import Image

from agent.harness import config, loop
from agent.harness.corpus import Page
from agent.harness.retrieval import Hit
from eval.core import rows, sha
from infra.refine import context, experiment, figure_index, figure_search_agent as fsa, generate


def _make_page(pid: str, content: str, image_path, image_sha: str) -> Page:
    return Page(
        pid,
        "doc1",
        1,
        "1",
        image_sha,
        1000,
        1200,
        "fam1",
        "Guideline Sample",
        "guideline",
        "en",
        2026,
        content_md=content,
        image_path=image_path,
    )


def test_merge_sources_prefers_visual_and_falls_back_to_pdf():
    pages = {
        "p1": {
            "image_sha256": "img1",
            "figures": [
                {"box": [0, 0, 10, 10], "sha256": "c1", "crop_status": "complete"},
                {"box": [10, 10, 20, 20], "sha256": "c2", "crop_status": "partial"},
                {"box": [20, 20, 30, 30], "sha256": "c3", "crop_status": "complete"},
            ],
        }
    }
    placements = [
        {"id": "p1_f001", "page_id": "p1", "figure_on_page": 1, "image_sha256": "img1", "box_px": [0, 0, 10, 10], "crop_sha256": "c1"},
        {"id": "p1_f002", "page_id": "p1", "figure_on_page": 2, "image_sha256": "img1", "box_px": [10, 10, 20, 20], "crop_sha256": "c2"},
        {"id": "p1_f003", "page_id": "p1", "figure_on_page": 3, "image_sha256": "img1", "box_px": [20, 20, 30, 30], "crop_sha256": "c3"},
    ]
    readings = [
        {
            "crop_sha256": "c1",
            "image_sha256": "img1",
            "box_px": [0, 0, 10, 10],
            "retrieval_only": True,
            "status": "read",
            "regions": [[0, 0, 5, 5, "Implant a DDD PM (Class I)", False], [5, 5, 9, 9, "blur", True]],
        },
        {
            "crop_sha256": "c2",
            "image_sha256": "img1",
            "box_px": [10, 10, 20, 20],
            "retrieval_only": True,
            "status": "no_text",
            "regions": [],
        },
        {
            "crop_sha256": "c3",
            "image_sha256": "img1",
            "box_px": [20, 20, 30, 30],
            "retrieval_only": True,
            "status": "no_text",
            "regions": [],
        },
    ]
    strings = [{"id": "c1", "text": "Implant a DDD PM (Class I)"}]
    pdf_rows = [
        {"page_id": "p1", "image_sha256": "img1", "figure": 1, "box": [0, 0, 10, 10], "crop_status": "complete", "text": "noisy pdf"},
        {"page_id": "p1", "image_sha256": "img1", "figure": 2, "box": [10, 10, 20, 20], "crop_status": "partial", "text": "PDF fallback label"},
        {"page_id": "p1", "image_sha256": "img1", "figure": 3, "box": [20, 20, 30, 30], "crop_status": "complete", "text": ""},
    ]
    merged = figure_index.merge_sources(pages, placements, readings, strings, pdf_rows)
    assert [(m["figure"], m["source"], m["text"]) for m in merged] == [
        (1, "visual_figure_ocr", "Implant a DDD PM (Class I)"),
        (2, "pdf_text", "PDF fallback label"),
        (3, "empty", ""),
    ]
    assert "blur" not in merged[0]["text"]


def test_merge_sources_rejects_uncertain_leak():
    pages = {"p1": {"image_sha256": "img1", "figures": [{"box": [0, 0, 10, 10], "sha256": "c1", "crop_status": "complete"}]}}
    placements = [{"id": "p1_f001", "page_id": "p1", "figure_on_page": 1, "image_sha256": "img1", "box_px": [0, 0, 10, 10], "crop_sha256": "c1"}]
    readings = [{"crop_sha256": "c1", "image_sha256": "img1", "box_px": [0, 0, 10, 10], "retrieval_only": True, "status": "partial", "regions": [[0, 0, 5, 5, "ok", False], [5, 5, 9, 9, "uncertain", True]]}]
    strings = [{"id": "c1", "text": "ok\nuncertain"}]
    pdf_rows = [{"page_id": "p1", "image_sha256": "img1", "figure": 1, "box": [0, 0, 10, 10], "crop_status": "complete", "text": ""}]
    with pytest.raises(ValueError):
        figure_index.merge_sources(pages, placements, readings, strings, pdf_rows)


@pytest.fixture
def figure_search_env(tmp_path, monkeypatch):
    monkeypatch.setenv(generate.client.COMMAND, "false")
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    Image.new("RGB", (64, 64), color="blue").save(img_a)
    Image.new("RGB", (64, 64), color="green").save(img_b)
    sha_a, sha_b = sha(img_a), sha(img_b)

    db_path = tmp_path / "catalogue.sqlite"
    con = sqlite3.connect(db_path)
    con.executescript(
        f"""
        CREATE TABLE pages (page_id TEXT, doc_id TEXT, page_num INT, image_sha256 TEXT);
        CREATE TABLE documents (doc_id TEXT, title TEXT, year INT);
        CREATE TABLE page_ocr (page_id TEXT, content_md TEXT);
        INSERT INTO documents VALUES ('doc1', 'Pacing Guideline', 2026);
        INSERT INTO pages VALUES ('p_text', 'doc1', 1, '{sha_a}');
        INSERT INTO pages VALUES ('p_fig', 'doc1', 2, '{sha_b}');
        INSERT INTO page_ocr VALUES ('p_text', 'General discussion of syncope and cardiac pacing.');
        INSERT INTO page_ocr VALUES ('p_fig', 'Figure 5 Decision algorithm for reflex syncope.');
        """
    )
    con.close()

    by_page = {
        "p_fig": [
            {
                "page_id": "p_fig",
                "image_sha256": sha_b,
                "figure": 1,
                "box": [10, 10, 50, 50],
                "crop_status": "complete",
                "crop_sha256": "crop_b",
                "visual_status": "read",
                "source": "visual_figure_ocr",
                "text": "Asystolic tilt test\nImplant a DDD PM (Class I)",
            }
        ]
    }
    page_objs = {
        "p_text": _make_page("p_text", "General discussion of syncope and cardiac pacing.", img_a, sha_a),
        "p_fig": _make_page("p_fig", "Figure 5 Decision algorithm for reflex syncope.", img_b, sha_b),
    }

    q = {"question_id": "q1", "question": "Which pacemaker for asystolic tilt test?", "audience": "expert"}
    ranking = [("p_text", 10.0), ("p_fig", 9.0)]
    spec = generate.spec_for(tmp_path, "open_s3", "s3", config.load_model("qwen4"))
    spec.budget = context.budget()
    spec.budget["search"]["top_k"] = 2
    spec.corpus_path = db_path
    runner = fsa.FigureSearchRun(spec, q, ranking, fsa.instructions(False), fsa.ROLE)

    fsa.figure_catalogue.cache_clear()
    fsa.enriched_corpus_bytes.cache_clear()
    fsa.lexical_engine.cache_clear()

    with (
        patch.object(fsa, "figure_catalogue", return_value=by_page),
        patch.object(loop, "Corpus") as db,
        patch.object(loop, "Sandbox"),
    ):
        db.return_value.get_page.side_effect = lambda pid: page_objs.get(pid)
        db.return_value.neighbors.side_effect = lambda pg, n: (
            {"before": [], "after": ["p_fig"]} if pg.page_id == "p_text" else {"before": ["p_text"], "after": []}
        )
        try:
            yield runner, runner._setup(), by_page
        finally:
            runner._cleanup()
            fsa.figure_catalogue.cache_clear()
            fsa.enriched_corpus_bytes.cache_clear()
            fsa.lexical_engine.cache_clear()


def test_figure_text_in_corpus_prompt_search_and_read_page(figure_search_env):
    runner, (prompt, attached, tools), by_page = figure_search_env
    assert set(tools) == {"read_page", "search_corpus", "bash"}
    assert len(attached) == 2

    # 1. Prompt includes verified figure text both inline in Top 30 and in Embedded figure labels
    assert "Implant a DDD PM (Class I)" in prompt
    assert figure_index.FIGURE_BLOCK_HEADER in prompt
    assert "# Embedded figure labels" in prompt
    assert "visual_figure_ocr" in prompt

    # 2. corpus.jsonl includes figure text right inside content_md AND separately in figure_text
    corpus_rows = {r["page_id"]: r for r in rows(runner.workspace / "corpus.jsonl")}
    assert "Implant a DDD PM (Class I)" in corpus_rows["p_fig"]["content_md"]
    assert "Implant a DDD PM (Class I)" in corpus_rows["p_fig"]["figure_text"]
    assert corpus_rows["p_text"]["figure_text"] == ""

    # 3. figure-labels.jsonl contains the unified visual figure entry
    fig_rows = rows(runner.workspace / "figure-labels.jsonl")
    assert len(fig_rows) == 1 and fig_rows[0]["source"] == "visual_figure_ocr"

    # 4. search_corpus mode="text" ranks p_fig FIRST on a diagram-only phrase without calling visual backend!
    with patch.object(runner.retrieval, "search", side_effect=AssertionError("Should not call visual backend")):
        res = runner.service.call("search_corpus", {"query": "Implant a DDD PM Class I", "mode": "text"})
    assert not res.is_error
    assert res.meta["mode"] == "text"
    assert res.meta["page_ids"][0] == "p_fig"
    assert "Implant a DDD PM (Class I)" in res.text
    saved = rows(runner.workspace / res.meta["source_file"])
    assert saved[0]["page_id"] == "p_fig"
    assert "Implant a DDD PM (Class I)" in saved[0]["text"]
    assert "Implant a DDD PM (Class I)" in saved[0]["figure_text"]

    # 5. search_corpus mode="hybrid" combines visual + text/figure BM25 via RRF
    with patch.object(runner.retrieval, "search", return_value=[Hit("p_text", 10.0), Hit("p_fig", 9.0)]):
        hyb = runner.service.call("search_corpus", {"query": "Implant a DDD PM Class I", "mode": "hybrid"})
    assert not hyb.is_error and hyb.meta["mode"] == "hybrid"
    assert set(hyb.meta["page_ids"]) == {"p_text", "p_fig"}
    # p_fig is rank 1 in BM25 + rank 2 in visual; p_text has no BM25 hit on DDD PM -> p_fig wins RRF!
    assert hyb.meta["page_ids"][0] == "p_fig"

    # 6. Invalid mode is rejected cleanly
    bad = runner.service.call("search_corpus", {"query": "DDD PM", "mode": "invalid"})
    assert bad.is_error

    # 7. read_page appends verified figure text for both direct page and neighbour pages
    rp = runner.service.call("read_page", {"page_id": "p_fig"})
    assert not rp.is_error and "Implant a DDD PM (Class I)" in rp.text
    rp_nb = runner.service.call("read_page", {"page_id": "p_text", "neighbors": 1})
    assert not rp_nb.is_error and "Implant a DDD PM (Class I)" in rp_nb.text


def test_experiment_registers_figure_search_variant_cleanly():
    for variant in ("figure_search", "figure_search_focused"):
        for fixed in (True, False):
            role, criteria = experiment.guidance(variant, fixed)
            assert "JSON object" in role
            assert criteria.endswith('{"status":"insufficient","claims":[]}')
            assert ("read_page" in criteria) != fixed
        with patch.object(fsa, "enriched_corpus_bytes", return_value=b"enriched"):
            d = experiment.definition("open_s3", 4, variant, 66)
        assert d["variant"] == variant
        assert d["catalogue_sha256"]
        assert d["budget"]["search"]["calls"] is None
