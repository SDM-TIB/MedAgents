"""Synthetic P4 contract tests. No patient data, guideline excerpts or models."""

import hashlib
import json

import pytest

from step4.s1_skills import audience_adapter as aa
from step4.s1_skills import skills as native


def example():
    images = [b"synthetic A", b"synthetic B"]
    return {
        "question_id": "Q1",
        "question": "Which option fits the blue group?",
        "audience": "patient",
        "language": "en",
        "status": "answered",
        "images": images,
        "evidence": [
            {"page_id": page, "image_sha256": hashlib.sha256(image).hexdigest(), "boxes": [[1, 2, 4, 6]]}
            for page, image in zip(("P1", "P2"), images, strict=True)
        ],
        "claims": [
            {"text": "Below 4 units, option X may apply to the blue group.", "pages": ["P2", "P1"]},
            {"text": "Above 7 units, option X does not apply.", "pages": ["P1"]},
        ],
    }


def answer(data):
    return {k: data[k] for k in ("status", "claims")}


def test_packages_and_host_staging(tmp_path):
    packages = aa.load_skills()
    assert set(packages) == {"writing-for-experts", "writing-for-patients"}
    found = native.discover(aa.ROOT)
    assert native.select_for_mode("off", found) == []
    staged = native.stage(native.select_for_mode("auto", found), tmp_path)
    assert {s.name: s.sha256 for s in staged} == {s.name: s.sha256 for s in packages.values()}
    for audience, name in aa.EXPECTED.items():
        assert native.expected_skill(audience) == name
        assert [s.name for s in native.select_for_mode(name, found)] == [name]
    assert len({skill.description for skill in staged}) == 2


@pytest.mark.parametrize("audience", ("expert", "patient"))
def test_matching_arms_and_blind_control(audience):
    data = example()
    data["audience"] = audience
    packet = aa.freeze(**data)
    selection = aa.selection_prompt(packet)
    name = aa.EXPECTED[audience]
    on = aa.render_request(packet, "with", selection=json.dumps({"skill": name}))
    off = aa.render_request(packet, "without")
    assert on.metadata["skill_selection"] == "model" and on.metadata["skill"] == name
    assert off.metadata["skill_selection"] == "none" and off.metadata["skill"] is None
    assert on.images == off.images == tuple(data["images"])
    for field in packet.provenance():
        assert on.metadata[field] == off.metadata[field]
    assert on.prompt.endswith(packet.payload) and off.prompt.endswith(packet.payload)
    assert data["claims"][0]["text"] not in selection
    assert data["evidence"][0]["image_sha256"] not in selection
    for skill in aa.load_skills().values():
        assert skill.description in selection and skill.name in selection
        assert skill.body not in selection
        assert skill.body not in off.prompt and skill.name not in off.prompt
        assert (skill.body in on.prompt) == (skill.name == name)


def test_wrong_missing_and_oracle_are_separate():
    packet = aa.freeze(**example())
    wrong = aa.render_request(packet, "with", selection='{"skill":"writing-for-experts"}')
    assert wrong.metadata["skill"] == "writing-for-experts"
    missing = aa.render_request(packet, "with", selection='{"skill":null}')
    assert missing.metadata["skill"] is None and missing.metadata["skill_arm"] == "with"
    assert missing.prompt == aa.render_request(packet, "without").prompt
    oracle = aa.render_request(packet, "with", oracle=True)
    assert oracle.metadata["skill_selection"] == "oracle"
    assert oracle.metadata["skill"] == "writing-for-patients"
    with pytest.raises(ValueError):
        aa.render_request(packet, "without", selection='{"skill":null}')


@pytest.mark.parametrize(
    "selection",
    [
        None,
        "writing-for-experts",
        "[]",
        '{"skill":[]}',
        '{"skill":"../unknown"}',
        '{"skill":"writing-for-experts","skill":null}',
        '{"skill":null,"answer":"extra"}',
    ],
)
def test_bad_choice_is_not_silently_repaired(selection):
    with pytest.raises(ValueError):
        aa.render_request(aa.freeze(**example()), "with", selection=selection)


def test_snapshot_survives_mutations_and_fingerprints_are_sensitive():
    data = example()
    packet = aa.freeze(**data)
    before = packet.provenance()
    data["claims"][0]["text"] += " Added."
    edited = aa.freeze(**data).provenance()
    assert before["claims_sha256"] != edited["claims_sha256"]
    assert before["evidence_sha256"] == edited["evidence_sha256"]
    data["evidence"][0]["boxes"][0][0] = 0
    moved = aa.freeze(**data).provenance()
    assert edited["evidence_sha256"] != moved["evidence_sha256"]
    data["images"].reverse()
    assert packet.provenance() == before and packet.images[0] == b"synthetic A"
    with pytest.raises(ValueError, match="image mismatch"):
        aa.freeze(**data)


@pytest.mark.parametrize(
    "issue", ("count", "page", "duplicate", "box", "gold", "empty", "no-cite", "status")
)
def test_invalid_base_inputs_are_blocked(issue):
    data = example()
    if issue == "count":
        data["images"].pop()
    if issue == "page":
        data["claims"][0]["pages"] = ["P3"]
    if issue == "duplicate":
        data["evidence"][0]["page_id"] = "P2"
    if issue == "box":
        data["evidence"][0]["boxes"] = [[2, 3, 0, 3]]
    if issue == "gold":
        data["evidence"][0]["reference"] = "hidden"
    if issue == "empty":
        data["claims"][0]["text"] = " "
    if issue == "no-cite":
        data["claims"][0]["pages"] = []
    if issue == "status":
        data["status"] = "error"
    with pytest.raises(ValueError):
        aa.freeze(**data)


def test_abstention_stays_empty():
    data = example()
    data.update(status="insufficient", claims=[], images=[], evidence=[])
    packet = aa.freeze(**data)
    assert aa.parse_render(packet, json.dumps(answer(data))) == answer(data)
    with pytest.raises(ValueError):
        aa.parse_render(packet, json.dumps(answer(example())))


@pytest.mark.parametrize("issue", ("abstain", "lost", "extra", "advice", "remap", "prose", "duplicate"))
def test_structure_changes_fail(issue):
    data = example()
    packet = aa.freeze(**data)
    out = answer(data)
    if issue == "abstain":
        out = {"status": "insufficient", "claims": []}
    if issue == "lost":
        out["claims"].pop()
    if issue == "extra":
        out["claims"].append({"text": "Always select X.", "pages": ["P1"]})
    if issue == "advice":
        out["claims"][0]["advice"] = "Always select X."
    if issue == "remap":
        out["claims"][0]["pages"].reverse()
    raw = json.dumps(out)
    if issue == "prose":
        raw += " Talk to someone."
    if issue == "duplicate":
        raw = '{"status":"answered",' + raw[1:]
    with pytest.raises(ValueError):
        aa.parse_render(packet, raw)


@pytest.mark.parametrize(
    ("a", "b", "check"),
    [
        ("≤4 mg", "<4 mg", "quantity"),
        ("7 mg", "7 g", "quantity"),
        ("Class IIa, Level B", "Class I, Level B", "grade"),
        ("Kein X", "X", "negation"),
        ("X may apply.", "X must apply.", "obligation"),
        ("Option X.", "Option X. Ask your clinician.", "advice"),
        ("Option X.", "Option X. Sofort handeln.", "urgency"),
    ],
)
def test_review_signals_are_separate_from_format_errors(a, b, check):
    data = example()
    data["claims"][0]["text"] = a
    packet = aa.freeze(**data)
    data["claims"][0]["text"] = b
    parsed = aa.parse_render(packet, json.dumps(answer(data)))
    assert {"index": 0, "check": check} in aa.review_flags(packet, parsed)


def test_subtle_change_can_escape_lexical_checks():
    data = example()
    packet = aa.freeze(**data)
    data["claims"][0]["text"] = "Below 4 units, option X may apply to the green group."
    parsed = aa.parse_render(packet, json.dumps(answer(data)))
    assert (
        aa.review_flags(packet, parsed) == []
    )  # Independent review is necessary even for unflagged claims.


@pytest.mark.parametrize(
    ("forward", "reverse", "expected"),
    [("yes", "yes", True), ("no", "yes", False), ("yes", "no", False), ("uncertain", "yes", False)],
)
def test_blinded_semantic_audit(forward, reverse, expected):
    from study_support.s1_judge.judge import validate

    data = example()
    packet = aa.freeze(**data)
    raw = json.dumps(answer(data))

    def local_fixture(kind, instructions, evidence, schema):
        assert kind == "p4_meaning"
        assert set(evidence) == {"pairs"}
        assert all(set(row) == {"id", "source", "rewrite"} for row in evidence["pairs"])
        assert [x["id"] for x in evidence["pairs"]] == ["C1", "C2"]
        result = {
            "items": [
                {
                    "id": x["id"],
                    "source_entails_rewrite": forward,
                    "rewrite_entails_source": reverse,
                    "reason": "Synthetic judgment",
                }
                for x in evidence["pairs"]
            ]
        }
        validate(result, schema)
        return result

    verdict = aa.semantic_review(packet, raw, model="qwen4", judge=local_fixture)
    assert verdict["pass"] is expected


def test_reject_contaminated_or_incomplete_semantic_reviews():
    from study_support.s1_judge.judge import JudgeFailure

    data = example()
    packet = aa.freeze(**data)
    raw = json.dumps(answer(data))
    with pytest.raises(ValueError):
        aa.semantic_review(packet, raw, model="gemini", judge=None)
    with pytest.raises(JudgeFailure):
        aa.semantic_review(packet, raw, model="qwen4", judge=lambda *args: {"items": []})
    data["claims"][0]["text"] += " I used writing-for-patients."
    with pytest.raises(ValueError, match="Identifying"):
        aa.semantic_review(packet, json.dumps(answer(data)), model="qwen4", judge=None)


def test_p5_accepts_same_model_and_inputs_but_rejects_forced_assignment():
    from step4.s2_skill_comparison.ab_skills import fixed_inputs

    packet = aa.freeze(**example())
    off = aa.render_request(packet, "without").metadata | {"model": "qwen4"}
    on = aa.render_request(packet, "with", selection='{"skill":null}').metadata | {"model": "qwen4"}
    oracle = aa.render_request(packet, "with", oracle=True).metadata | {"model": "qwen4"}
    assert fixed_inputs(off, on)
    assert not fixed_inputs(off, oracle)
    assert not fixed_inputs(off, on | {"claims_sha256": "a" * 64})
    assert not fixed_inputs(off, on | {"evidence_sha256": "a" * 64})
    assert not fixed_inputs(off, on | {"model": "inkling"})
    assert not fixed_inputs(off, on | {"packet_sha256": "a" * 64})
    assert not fixed_inputs(off, on | {"images": False})
    assert not fixed_inputs(off, on | {"stage": "s3"})


@pytest.mark.parametrize(
    ("name", "harness"),
    [("qwen4", "qwen_agent"), ("inkling2", "codex_sdk"), ("lfm3", "pi"), ("astra", "codex_cli")],
)
def test_native_render_to_p5_without_inference(monkeypatch, tmp_path, name, harness):
    """Exercise the actual render loop and scorer interface with a synthetic one-pixel fixture."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from step3.s3_agent_loop import config, loop
    from step4.s2_skill_comparison.ab_skills import fixed_inputs

    image = tmp_path / "fixture.ppm"
    image.write_bytes(b"P6\n1 1\n255\n\x15\x33\x65")
    page = SimpleNamespace(
        page_id="P1",
        image_path=image,
        image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
        content_md="Synthetic page",
    )
    corpus = SimpleNamespace(
        get_page=lambda page_id: page, has_page=lambda page_id: page_id == page.page_id, close=lambda: None
    )
    monkeypatch.setattr(loop, "Corpus", lambda *args, **kwargs: corpus)
    monkeypatch.setattr(loop, "Sandbox", lambda *args, **kwargs: None)
    monkeypatch.setattr(loop, "ToolServer", Mock())
    monkeypatch.setattr(loop, "_runtime_dir", lambda: tmp_path / "unused-socket")
    monkeypatch.setattr(loop.QuestionRun, "_run_process", lambda *args: (0, False))
    model = config.load_model(name)
    assert model["harness"] == harness and model["vision"]
    question = {
        "question_id": "Q1",
        "question": "Which group?",
        "language": "en",
        "audience": "patient",
        "reference": "GOLD-MUST-STAY-HIDDEN",
    }
    source = {
        "run_id": "synthetic-source",
        "stage": "s3",
        "skill_arm": "without",
        "question_id": "Q1",
        "audience": "patient",
        "model": name,
        "model_id": model["model_id"],
        "model_family": model["model_family"],
        "harness": harness,
        "images": True,
        "parse_status": "ok",
        "pages_unknown": [],
        "pages_unseen": [],
        "foreign_tool_calls": 0,
        "status": "answered",
        "claims": [{"text": "Blue is the eligible group.", "pages": ["P1"]}],
    }
    rendered = {"status": "answered", "claims": [{"text": "The blue group qualifies.", "pages": ["P1"]}]}
    adapter = Mock()
    adapter.result.return_value = loop.AdapterResult(final_text=json.dumps(rendered))
    get_adapter = Mock(return_value=adapter)
    monkeypatch.setattr(loop, "get_adapter", get_adapter)
    records = {}
    for mode in ("off", "auto"):
        spec = loop.RunSpec(
            run_id=mode,
            run_dir=tmp_path / mode,
            stage="render",
            model=model,
            budget=config.load_budget(),
            skills_mode=mode,
        )
        run = loop.QuestionRun(spec, question, source)
        row = run.execute()
        assert row["status"] == "answered", row["error"]
        get_adapter.assert_called_with(harness)
        job = adapter.launch.call_args.args[0]
        assert len(job.images) == 1 and len(job.skills) == (2 if mode == "auto" else 0)
        assert "GOLD-MUST-STAY-HIDDEN" not in job.prompt
        assert row["claims"] == rendered["claims"] != source["claims"]
        assert row["skill"] is None  # Availability alone is not activation.
        records[mode] = row
    assert fixed_inputs(records["off"], records["auto"])
    assert records["off"]["packet_sha256"] == records["auto"]["packet_sha256"]

    judge = Mock(
        return_value={
            "items": [
                {
                    "id": "C1",
                    "source_entails_rewrite": "yes",
                    "rewrite_entails_source": "yes",
                    "reason": "Synthetic judgment",
                }
            ]
        }
    )
    assert aa.review_records(source, records["auto"], judge=judge)["pass"]
    assert judge.call_args.args[2] == {
        "pairs": [
            {"id": "C1", "source": source["claims"][0]["text"], "rewrite": rendered["claims"][0]["text"]}
        ]
    }
    for change in (
        {"source_run_id": "other"},
        {"claims_sha256": "a" * 64},
        {"claims": source["claims"]},
        {"answer": "Unsupported prose."},
    ):
        with pytest.raises(ValueError):
            aa.review_records(source, records["auto"] | change, judge=judge)
    assert judge.call_count == 1
