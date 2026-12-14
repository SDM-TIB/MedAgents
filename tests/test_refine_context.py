import sqlite3
from unittest.mock import patch

import pytest
from PIL import Image

from agent.harness import config, loop
from agent.harness.corpus import Page
from eval.core import rows, sha
from infra.refine import context, generate


def page(pid):
    return Page(
        pid,
        "work",
        1,
        None,
        "digest",
        1000,
        1200,
        "family",
        "sample",
        "book",
        "en",
        2026,
        content_md="Introduction. " * 130 + "Platform five. " + ("Details. " * 180),
    )


def test_preview_near_terms():
    message = context.preview(page("p").content_md, "Which platform is five?")
    assert "Platform five" in message and len(message) > 800
    assert context.preview("hello", "q") == "hello"
    assert context.preview("a<table><td>first</td></table>b", "table") == "a first b"


@pytest.fixture
def ready(tmp_path, monkeypatch):
    monkeypatch.setenv(generate.client.COMMAND, "false")
    q = {"question_id": "abc", "question": "Which platform?", "audience": "expert"}
    ranking = [(f"page_{i}", 1 - i / 100) for i in range(100)]
    spec = generate.spec_for(tmp_path, "open_s3", "s3", config.load_model("qwen4"))
    spec.budget = context.budget()
    sample = context.WideRun(spec, q, ranking)
    with patch.object(loop, "Corpus") as db, patch.object(loop, "Sandbox"):
        image = tmp_path / "example.png"
        Image.new("RGB", (72, 81), color="blue").save(image)

        def synthetic(pid):
            sample = page(pid)
            sample.image_path = image
            sample.image_sha256 = sha(image)
            return sample

        db.return_value.get_page.side_effect = synthetic
        spec.corpus_path = tmp_path / "catalogue.sqlite"
        catalog = sqlite3.connect(spec.corpus_path)
        catalog.executescript("""
            CREATE TABLE pages (page_id TEXT, doc_id TEXT, page_num INT);
            CREATE TABLE documents (doc_id TEXT, title TEXT, year INT);
            CREATE TABLE page_ocr (page_id TEXT, content_md TEXT);
            INSERT INTO pages VALUES ('p101','work',1);
            INSERT INTO documents VALUES ('work','example',2026);
            INSERT INTO page_ocr VALUES ('p101','Additional unmatched text');
        """)
        catalog.close()
        try:
            yield sample, sample._setup()
        finally:
            sample._cleanup()


def test_more_context_and_unaltered_native_tools(ready):
    sample, (prompt, images, tools) = ready
    assert set(tools) == {"read_page", "search_corpus", "bash"}
    assert len(images) == 10
    for i, img in enumerate(images):
        assert img.page_id == f"page_{i}" and img.source_sha256 == sha(
            sample.spec.corpus_path.parent / "example.png"
        )
        assert f"Image {i + 1} = {img.page_id}" in prompt
    assert rows(sample.workspace / "corpus.jsonl") == [
        {
            "page_id": "p101",
            "title": "example",
            "year": 2026,
            "page_num": 1,
            "content_md": "Additional unmatched text",
        }
    ]
    assert prompt.count("<source rank=") == 30 and "page_99" in prompt
    assert prompt.count("Platform five") == 100
    assert context.CRITERIA in prompt and "Which platform?" in prompt
    summary = sample.service.summary()
    assert summary["searches_used"] == 1 and summary["search_limit"] is None
    assert len(sample.provided_pages) == 100


def test_paging_never_reencodes(ready):
    sample, _ = ready
    call = sample.service.call("search_corpus", {"query": "Which platform?", "start_rank": 98})
    assert call.meta["cache_hit"] and call.meta["searches_used"] == 1
    assert "page_99" in call.text and "page_96" not in call.text
    data = sample.workspace / call.meta["source_file"]
    assert sha(data) == call.meta["source_sha256"]
    assert len(rows(data)) == 100 and rows(data)[-1]["text"] == page("page_99").content_md
    for start in [-1, 0, 101, True, 1.3]:
        assert sample.service.call("search_corpus", {"query": "q", "start_rank": start}).is_error
    assert sample.service.summary()["searches_used"] == 1


def test_service_extension_is_local(ready):
    from agent.tools import service

    sample, _ = ready
    assert "start_rank" in sample.service.specs()[0]["parameters"]["properties"]
    assert (
        "start_rank"
        not in service.MODULES["search_corpus"].spec(sample.service.ctx)["parameters"]["properties"]
    )


def test_no_search_count_cap(ready):
    from agent.harness.retrieval import Hit

    sample, _ = ready
    with patch.object(sample.retrieval, "search", return_value=[Hit("page_0", 1.0)]) as live:
        for i in range(125):
            answer = sample.service.call("search_corpus", {"query": f"more {i}"})
            assert not answer.is_error and answer.meta["search_limit"] is None
            assert "searches remain" not in answer.text
        assert live.call_count == 125
    assert sample.service.summary()["searches_used"] == 126


def test_writing_comparison_changes_only_reader_guidance(ready):
    sample, (original, images, _) = ready
    pages = [page(f"page_{i}") for i in range(100)]
    focused = context.prompt(
        sample.q["question"], sample.audience, pages, images, context.instructions(True)
    )
    assert context.FOCUS in focused and context.FOCUS not in original
    assert context.AUDIENCE in original
    assert original.split("4. Write in the reader")[:-1] == focused.split("4. Write in the reader")[:-1]
    assert original.endswith(context.FORMAT) and focused.endswith(context.FORMAT)
    assert original.count("4. Write in the reader") == focused.count("4. Write in the reader") == 1


def test_fixed_control_has_the_same_documents_and_no_followup(ready):
    sample, (_, images, _) = ready
    pages = [page(f"page_{i}") for i in range(100)]

    def render(fixed):
        return context.prompt(
            sample.q["question"],
            sample.audience,
            pages,
            images,
            context.instructions(True, fixed),
            fixed=fixed,
        )

    fixed, active = render(True), render(False)
    assert fixed.split("# Top")[1].split("# Question")[0] == active.split("# Top")[1].split("# Question")[0]
    assert context.FOCUS in fixed and context.FOCUS in active
    for term in ("read_page", "corpus.jsonl", "search_corpus", "bash"):
        assert term not in fixed and term in active


def test_writing_comparisons_leave_previous_prompts_and_contract_unchanged():
    from infra.refine import experiment as exp

    assert exp.guidance("images") == (None, context.CRITERIA)
    for fixed in (True, False):
        assert exp.guidance("focused", fixed) == (None, context.instructions(True, fixed))
        role, script = exp.guidance("evidence", fixed)
        assert role and "Useful additional facts" in role and "every statement" in script
        assert ("read_page" in script) != fixed
    with pytest.raises(ValueError):
        exp.guidance("lookup", True)
    with pytest.raises(ValueError):
        exp.guidance("other")
    role, task = exp.guidance("source")
    assert role is None and "read_page" in task
    assert '{"status":"answered","claims":[{"text":"...","pages":["page_id"]}]}' in task
    assert '{"status":"insufficient","claims":[]}' in task


def test_lookup_supplies_one_native_role_with_identical_tools_and_prompt(tmp_path):
    import json
    from types import SimpleNamespace

    from agent.harness.tracer import Tracer
    from infra.refine import experiment, lookup

    sample = lookup.Lookup.__new__(lookup.Lookup)
    sample.spec = SimpleNamespace(model={"harness": "codex_cli"})
    sample.role = lookup.ROLE
    sample.tracer = Tracer(tmp_path / "trace.jsonl", "fictitious", "example")
    assert experiment.guidance("lookup") == (lookup.ROLE, experiment.source.INSTRUCTIONS)
    with patch.object(context.WideRun, "_compose", return_value=("task", [])):
        assert lookup.Lookup._compose(sample, {}) == (lookup.ROLE + "\n\ntask", [])
        sample.spec.model["harness"] = "qwen_agent"
        assert lookup.Lookup._compose(sample, {}) == ("task", [])
    request = {"prompt": "task", "images": ["one"], "tools": ["read_page"], "system_suffix": ""}
    launch = SimpleNamespace(stdin=json.dumps(request))
    with patch.object(context.WideRun, "_run_process"):
        lookup.Lookup._run_process(sample, SimpleNamespace(name="qwen_agent"), launch)
        assert json.loads(launch.stdin) == {**request, "system_suffix": lookup.ROLE}
        with pytest.raises(ValueError):
            lookup.Lookup._run_process(sample, SimpleNamespace(name="qwen_agent"), launch)
    sample.tracer.close()


def test_source_control_retains_exact_same_answer_instructions():
    from infra.refine import experiment, source

    _, active = experiment.guidance("source")
    _, fixed = experiment.guidance("source", True)
    assert active == source.INSTRUCTIONS and fixed == source.STATIC
    assert fixed.endswith(source.ANSWER) and active.endswith(source.ANSWER)
    assert "read_page" not in fixed and "read_page" in active


def test_precise_answer_in_one_session():
    from infra.refine import experiment, precision

    for fixed in True, False:
        assert experiment.guidance("figures", fixed) == experiment.guidance("evidence", fixed)
        role, public = experiment.guidance("precision", fixed)
        assert public.endswith('{"status":"insufficient","claims":[]}')
        assert "trailing explanation" in role and "Useful details" in public
        assert ("read_page" in public) != fixed
        assert "REGRESSION" not in public
    assert len(set(precision.REGRESSION)) == 8


def test_setting_identity_across_arms():
    from infra.refine import experiment

    with patch.object(context, "catalogue", return_value=b"fixture"):
        static = experiment.definition("open_s2", 4, "precision", 36)
        active = experiment.definition("open_s3", 8, "precision", 36)
        frontier = experiment.definition("astra_s3", 4, "precision", 36)
    assert active["budget"]["search"]["calls"] is None
    assert static["budget"]["search"]["calls"] == 1
    assert [r["first_images"] for r in (static, active, frontier)] == [10, 10, 10]
    assert active["budget"] == frontier["budget"]
    assert active["public_criteria"] == frontier["public_criteria"]
    assert static["role_instruction"] == active["role_instruction"]
    assert static["catalogue_sha256"] is None and active["catalogue_sha256"]
    assert "search_latency" not in active
