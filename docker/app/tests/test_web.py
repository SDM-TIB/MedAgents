"""Offline checks for web-specific differences from the research harness."""

import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
from agent.tools import bash
from agent.harness import config, skills
import research


@pytest.fixture
def ctx(tmp_path):
    staged = skills.stage(
        list(skills.discover(config.REPO_ROOT / ".agents/skills").values()), tmp_path
    )
    assert len(staged) == 2
    return SimpleNamespace(workspace=tmp_path)


@pytest.mark.parametrize("name", bash.NAMES)
def test_selected_file(ctx, name):
    cmd = f"cat .agents/skills/{name}/SKILL.md"
    result = bash.run(ctx, {"command": cmd})
    assert result.status == "ok" and name in result.text
    assert result.meta["skill_access"][0]["skill"] == name


@pytest.mark.parametrize(
    "cmd",
    [
        "cat /run/secrets/router",
        "cat ../x",
        "pwd",
        "cat .agents/skills/writing-for-experts/SKILL.md; ls",
        "cat .agents/skills/writing-for-experts/SKILL.md | head",
    ],
)
def test_restricted_tools(ctx, cmd):
    assert bash.run(ctx, {"command": cmd}).status == "refused"


def test_prompt(monkeypatch):
    item = SimpleNamespace(
        q={"question": "Was bedeutet Klasse I?"},
        audience="expert",
        corpus=None,
        progress=lambda x: None,
        delivery_dir=Path("."),
        service=SimpleNamespace(ctx=SimpleNamespace()),
    )
    item._retrieve_once = lambda: [
        SimpleNamespace(
            header=lambda: "Page",
            content_md="example",
            image_path="sample",
            image_sha256="0",
            page_id=str(i),
        )
        for i in range(10)
    ]
    monkeypatch.setattr(research, "Channel", lambda: None)
    monkeypatch.setattr(
        research.images,
        "prepare",
        lambda *a, **kw: SimpleNamespace(page_id=kw["page_id"]),
    )
    prompt, pics = research.Research._compose(item, config.load_budget())
    assert len(pics) == 3 and prompt.count("example") == 10
    assert "Infer the intended reader" in prompt and "Reader: a physician" not in prompt
    assert "shell and Python" not in prompt
    assert prompt.count(item.q["question"]) == 1


@pytest.mark.parametrize(
    "kind", ["statement", "patient", "other", "article", None, "guideline"]
)
def test_scope(kind):
    view = research.GuidelineView(
        SimpleNamespace(get_page=lambda key: SimpleNamespace(doc_type=kind))
    )
    assert bool(view.get_page("id")) == (kind == "guideline")


def test_citation_boundary():
    row = dict(
        status="answered",
        pages_unknown=[],
        pages_unseen=[],
        claims=[dict(text="text", pages=["snippet"])],
    )
    assert not research.verified(row, {"opened"})
    row["claims"][0]["pages"] = ["opened"]
    assert research.verified(row, {"opened"})
    row["claims"][0]["pages"] = []
    assert not research.verified(row, {"opened"})
    assert research.verified(dict(status="insufficient", claims=[]), set())


def test_system_prompt(monkeypatch):
    import json

    launch = SimpleNamespace(stdin=json.dumps({"system_suffix": "skills-catalogue"}))
    monkeypatch.setattr(research.loop.QuestionRun, "_run_process", lambda *args: None)
    research.Research._run_process(object.__new__(research.Research), None, launch)
    suffix = json.loads(launch.stdin)["system_suffix"]
    assert "Luna" in suffix and "CardioCite" in suffix and "Never supply facts from memory" in suffix
    assert "skills-catalogue" in suffix and "insufficient" in suffix
    assert "Never use em dashes" in suffix


def test_grounding_is_per_page():
    from passages import match_passage
    quote = "Example threshold ≥ 45 units"
    notes = [dict(page_id="a", quote=quote, why="The passage specifies a threshold.")]
    text = "Before.\n\nExample threshold\n≥ 45 units. After."
    assert match_passage(text,"a",notes)["quote"] == "Example threshold\n≥ 45 units"
    assert not match_passage(text,"b",notes)
    assert not match_passage(text.replace("≥","≤"),"a",notes)
    assert not match_passage(text+text,"a",notes)
    assert not match_passage(text,"a",notes*2)
    assert not match_passage(text,"a",None)


def test_web_schema_keeps_strict_claim_validation():
    from passages import without_passages
    from agent.harness.prompts import strict_final
    raw='{"status":"answered","claims":[{"text":"Example","pages":["a"],"evidence":[]}]}'
    assert strict_final(without_passages(raw)[0])["status"]=="answered"
    for broken in (raw.replace('"text":','"text":"two","text":'),raw.replace('"pages"','"extra"'),raw+"more"):
        assert not strict_final(without_passages(broken)[0])["status"]


def test_visual_choices_only_select_registered_components():
    from passages import without_passages
    import json
    from agent.harness.prompts import strict_final
    for name, count, expected in (("Reader",3,"Reader"),("Compare",2,"Compare"),
                                  ("Compare",1,None),("<script>",3,None),({},2,None)):
        options = {}
        raw = json.dumps(dict(status="answered",visual=name,claims=[dict(text="Example",pages=["a"])]*count))
        projected,_ = without_passages(raw,presentation=options)
        assert strict_final(projected)["status"] == "answered"
        assert options.get("visual") == expected and "visual" not in json.loads(projected)


def test_format_retry_preserves_strings_and_rejects_unknown_content():
    from format_retry import reformat
    raw='{"status":"answered","claims":[{"text":"Example,] only.","pages":["p1"]}]}'
    assert reformat(raw[:-1]+",}") == raw
    assert reformat(raw.replace('"p1"]','"p1",]')) == raw
    assert reformat(raw+"junk") is None
    assert reformat(raw.replace('"pages"', '"other"')[:-1]+",}") is None
    assert reformat(raw[:-1]+',"status":"answered",}') is None
    assert reformat(raw[:-7]) is None


def test_tagged_citation_number_requires_source_confirmation():
    from passages import match_passage
    phrase = 'A sample statement includes a value of 25 units.'
    tagged = phrase + '<sup>367</sup>'
    def find(text, quote):
        return match_passage(text, 'a', [dict(page_id='a', quote=quote)])
    assert find('<td>'+tagged+'</td>', phrase+'367')['quote'] == tagged
    assert not find(tagged, phrase+'368')
    assert not find(tagged, phrase.replace('25','26')+'367')
    assert not find(tagged+tagged, phrase+'367')
    assert not find(phrase, phrase+'367')


def test_layout_preserves_numbers_and_table_boundaries():
    from passages import layout_match
    text = '<td>Follow‑up after inter-\nvention &gt; 0.25 units</td><td>other value</td>'
    assert layout_match(text, 'Follow-up after intervention > 0.25 units') == text.split('</td>')[0][4:]
    assert not layout_match(text, 'Follow-up after intervention > 025 units')
    assert not layout_match(text, 'Follow-up after intervention < 0.25 units')
    assert not layout_match(text, 'intervention > 0.25 units other value')
    assert not layout_match(text*2, 'Follow-up after intervention > 0.25 units')
