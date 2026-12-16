"""Pure unit tests: no subprocess, no model."""
import argparse
import json

import pytest

from step3.s2_answer_stages import prompts
from step3.s3_agent_loop import cli, config, images
from step3.s3_agent_loop.loop import STAGE_TOOLS, public_question
from step3.s3_agent_loop.retrieval import RetrievalError, parse_ranking
from step3.s3_agent_loop.tracer import EVENT_TYPES, Tracer, read_trace, scrub
from step3.s4_native_harness.adapters.base import canonical_tool
from step4.s1_skills import skills


def test_scrub_removes_cost_and_secret_keys():
    raw = {"input_tokens": 3, "cost": 1.0, "total_cost_usd": 2, "pricing": {"x": 1}, "nested": [{"price": 3, "ok": 1}],
           "api_key": "sk-x", "Authorization": "Bearer y", "upstream": {"billing_tier": "a", "model": "m"}}
    assert scrub(raw) == {"input_tokens": 3, "nested": [{"ok": 1}], "upstream": {"model": "m"}}


def test_trace_has_no_cost_field_and_is_never_overwritten(tmp):
    tracer = Tracer(tmp / "t.jsonl", "r", "q")
    tracer.emit("adapter", "usage", usage={"output_tokens": 5, "cost": 0.2}, credits_used=4)
    with pytest.raises(ValueError):
        tracer.emit("adapter", "cost")
    with pytest.raises(ValueError):
        tracer.emit("model", "usage")
    tracer.close()
    events = read_trace(tmp / "t.jsonl")
    assert events[0]["usage"] == {"output_tokens": 5} and "credits_used" not in events[0]
    assert [e["seq"] for e in events] == [0]
    with pytest.raises(FileExistsError):
        Tracer(tmp / "t.jsonl", "r", "q")
    assert not any("cost" in name for name in EVENT_TYPES)


@pytest.mark.parametrize("text,status,parse_status", [
    ('{"status":"answered","claims":[{"text":"a","pages":["p1"]}]}', "answered", "ok"),
    ('{"status":"insufficient","claims":[]}', "insufficient", "ok"),
    ('```json\n{"status":"insufficient","claims":[]}\n```', "insufficient", "ok_extracted"),
    ('Here it is: {"status":"answered","claims":[{"text":"a","pages":"p1"}]} Done.', "answered", "ok_extracted"),
    ('{"status":"answered","claims":[]}', "answered", "inconsistent"),
    ('{"status":"insufficient","claims":[{"text":"a","pages":[]}]}', "insufficient", "inconsistent"),
    ('{"status":"maybe","claims":[]}', None, "unparsed"),
    ('{"status":"answered","claims":[{"text":"","pages":[]}]}', None, "unparsed"),
    ("The answer is 47 days.", None, "unparsed"),
    ("", None, "unparsed"),
])
def test_parse_final(text, status, parse_status):
    parsed = prompts.parse_final(text)
    assert (parsed["status"], parsed["parse_status"]) == (status, parse_status)
    if parse_status.startswith("ok") and status == "answered":
        assert parsed["claims"] == [{"text": "a", "pages": ["p1"]}]


def test_strip_fence():
    assert prompts.strip_fence('```json\n{"a":1}\n```') == ('{"a":1}', True)
    assert prompts.strip_fence(' {"a":1} ') == ('{"a":1}', False)


def test_parse_ranking_formats():
    official = json.dumps([{"page_id": "a", "image_sha256": "x", "score": 0.9, "rank": 1},
                           {"page_id": "b", "image_sha256": "y", "score": 0.5, "rank": 2},
                           {"page_id": "a", "image_sha256": "x", "score": 0.1, "rank": 3}])
    hits = parse_ranking(official)
    assert [(h.page_id, h.score) for h in hits] == [("a", 0.9), ("b", 0.5)]
    assert [h.page_id for h in parse_ranking('{"page_ids": ["a", "b"]}')] == ["a", "b"]
    assert [h.page_id for h in parse_ranking("a 0.5\nb\n")] == ["a", "b"]
    assert parse_ranking("") == []
    with pytest.raises(RetrievalError):
        parse_ranking('{"unexpected": 1}')
    with pytest.raises(RetrievalError):
        parse_ranking("[1, 2]")


def test_canonical_tool():
    assert canonical_tool("mcp__cardiocite__read_page") == ("read_page", False)
    assert canonical_tool("cardiocite.bash") == ("bash", False)
    assert canonical_tool("apply_patch") == ("apply_patch", True)


def test_public_question_drops_everything_else():
    record = {"question_id": "q1", "question": "Q?", "audience": "expert", "language": "en",
              "reference_answer": "secret", "evidence": ["p"], "split": "dev", "claims": []}
    assert public_question(record) == {"question_id": "q1", "question": "Q?", "audience": "expert", "language": "en"}
    assert public_question({"question_id": 1, "question": "Q", "audience": "patient", "lang": "de"})["language"] == "de"
    with pytest.raises(ValueError):
        public_question({"question_id": "q1", "question": " ", "audience": "expert"})


def test_cli_refuses_test_file(tmp):
    path = tmp / "test_main.jsonl"
    path.write_text('{"question_id":"q","question":"Q","audience":"expert"}\n')
    args = argparse.Namespace(benchmark=str(path), final_test=False, question_id=None, limit=None)
    with pytest.raises(SystemExit, match="refusing"):
        cli.select_questions(args)
    args.final_test = True
    assert len(cli.select_questions(args)) == 1


def test_cli_options_are_the_same_for_every_stage():
    common = None
    for stage in config.STAGES:
        options = {a.dest for a in cli.parser(stage, "")._actions}
        assert {"model", "benchmark", "images", "budget", "seed", "final_test"} <= options
        common = options if common is None else common & options
    assert "skills" in {a.dest for a in cli.parser("s3", "")._actions}
    assert "skills" not in {a.dest for a in cli.parser("s2", "")._actions}
    assert STAGE_TOOLS["s0"] == STAGE_TOOLS["s1"] == STAGE_TOOLS["s2"] == ()


def test_study_models_and_budget_load():
    harnesses = {name: config.load_model(name)["harness"] for name in ("astra", "inkling2", "qwen4", "lfm3")}
    assert harnesses == {"astra": "codex_cli", "inkling2": "codex_sdk", "qwen4": "qwen_agent", "lfm3": "pi"}
    astra = config.load_model("astra")
    assert (astra["codex_binary"], astra["model_id"], astra["reasoning_effort"]) == (
        "/usr/bin/codex", "gpt-6.3-astra", "high"
    )
    from types import SimpleNamespace

    from step3.s4_native_harness.adapters.codex import common_overrides

    assert 'model_reasoning_effort="high"' in common_overrides(SimpleNamespace(model=astra, tools=()))
    assert config.load_model("inkling2")["reasoning_effort"] == "medium"
    assert "endpoint" not in astra or not (astra["endpoint"] or {}).get("api_key_env"), "Astra uses the CLI login only"
    budget = config.load_budget()
    assert "max_steps" not in json.dumps(budget) and "max_turns" not in json.dumps(budget)
    with pytest.raises(config.ConfigError):
        config.load_model("does-not-exist")


def test_endpoint_override(monkeypatch):
    model = config.load_model("lfm3")
    monkeypatch.setenv("CARDIOCITE_LFM3_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("CARDIOCITE_LFM3_MODEL_ID", "served-name")
    ep = config.endpoint(model)
    assert ep["base_url"] == "http://127.0.0.1:9/v1" and ep["model_id"] == "served-name"


def test_safe_id_is_unique():
    assert config.safe_id("abc-1") == "abc-1"
    assert config.safe_id("a/b") != config.safe_id("a:b") and "/" not in config.safe_id("a/b")


def test_skills_discovery_selection_and_staging(tmp):
    available = skills.discover(config.SKILLS_DIR)
    assert set(skills.AUDIENCE_SKILL.values()) <= set(available)
    assert skills.select_for_mode("off", available) == []
    assert [s.name for s in skills.select_for_mode("auto", available)] == sorted(skills.AUDIENCE_SKILL.values())
    only = skills.select_for_mode("writing-for-patients", available)
    staged = skills.stage(only, tmp)
    assert [s.name for s in staged] == ["writing-for-patients"] and staged[0].sha256 == only[0].sha256
    assert sorted(p.name for p in (tmp / ".agents" / "skills").iterdir()) == ["writing-for-patients"]
    assert "<name>writing-for-patients</name>" in skills.catalogue_xml(staged)
    with pytest.raises(skills.SkillError):
        skills.select_for_mode("nope", available)
    assert skills.normalise_audience("Patients and lay readers") == "patient"
    assert skills.normalise_audience("cardiologist") == "expert"
    with pytest.raises(skills.SkillError):
        skills.normalise_audience("unknown")


def test_skill_frontmatter_is_validated(tmp):
    bad = tmp / "some-skill"
    bad.mkdir()
    (bad / "SKILL.md").write_text("---\nname: other-name\ndescription: x\n---\nbody\n")
    with pytest.raises(skills.SkillError):
        skills.parse_skill(bad)


def test_image_delivery(tmp, fixture):
    from step3.s3_agent_loop.corpus import Corpus
    corpus = Corpus(fixture["db"], repo_root=config.REPO_ROOT)
    page = corpus.get_page(fixture["page_ids"]["guideline"][2])
    assert page.image_path.is_file() and page.width and page.height
    full = images.prepare(page.image_path, tmp, 500)
    assert max(full.width, full.height) == 500 and full.scale < 1 and full.mime == "image/png"
    crop = images.prepare(page.image_path, tmp, 2000, box=[-50, 420, 99999, 760], kind="crop")
    assert crop.box == [0, 420, page.width, 760] and crop.scale == 1.0 and crop.height == 340
    assert images.prepare(page.image_path, tmp, 500).sha256 == full.sha256, "delivery is deterministic"
    with pytest.raises(images.ImageError):
        images.prepare(page.image_path, tmp, 500, box=[10, 10, 12, 12])
    with pytest.raises(images.ImageError):
        images.prepare(page.image_path, tmp, 500, box="all")
    corpus.close()


@pytest.mark.parametrize("text, expected", [
    ('{"status":"insufficient","claims":[]}', 'ok'),
    ('```json\n{"status":"insufficient","claims":[]}\n```', 'ok_fence_stripped'),
    ('{"status":"insufficient","claims":[],"answer":"hidden"}', 'unparsed'),
    ('{"status":"insufficient","claims":[],"status":"answered"}', 'unparsed'),
    ('Before {"status":"insufficient","claims":[]}', 'unparsed'),
    ('{"status":"answered","claims":[{"text":"abc", "pages":"p1"}]}', 'unparsed'),
    ('{"status":"answered","claims":[{"text":"abc", "pages":["p1","p1"]}]}', 'unparsed'),
])
def test_strict_registered_envelope(text, expected):
    from step3.s2_answer_stages.prompts import strict_final
    assert strict_final(text)["parse_status"] == expected
