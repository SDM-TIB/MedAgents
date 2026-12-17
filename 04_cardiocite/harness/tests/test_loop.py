"""The loop end to end with a scripted harness in place of a model."""
import json
import os
import time

import pytest

from step3.s3_agent_loop import config, loop
from step3.s3_agent_loop.tracer import read_trace
from step3.tests.conftest import CANARY, all_text

CONTRACT = {"question_id", "model", "status", "claims", "model_family", "elapsed_seconds", "error_type",
            "skill_arm", "skill_selection", "skill", "skills_loaded", "evidence_sha256", "claims_sha256"}


def by_id(outcome):
    return {r["question_id"]: r for r in outcome["records"]}


def no_cost_keys(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            assert not any(word in key.lower() for word in ("cost", "price", "usd", "billing")), f"{path}.{key}"
            no_cost_keys(item, f"{path}.{key}")
    elif isinstance(value, list):
        for item in value:
            no_cost_keys(item, path)


def test_s3_run_writes_contract_trace_and_manifest(scripted, fixture):
    outcome = scripted("s3", "agent")
    run_dir = outcome["run_dir"]
    lines = [json.loads(line) for line in (run_dir / "responses.jsonl").read_text().splitlines()]
    assert len(lines) == 3 and all(CONTRACT <= set(r) for r in lines)
    for record in lines:
        assert record["status"] == "answered" and record["error_type"] is None and record["parse_status"] == "ok"
        assert record["claims"][0]["pages"][0] in fixture["page_ids"]["guideline"] + fixture["page_ids"]["patient"]
        assert record["pages_unseen"] == [] and record["pages_unknown"] == [] and record["evidence_sha256"]
        assert (record["skill_arm"], record["skill_selection"], record["skill"]) == ("without", "none", None)
        assert record["tool_calls"] == 3 and record["searches_used"] == 1 and record["images_delivered"] == 1
        assert record["usage"] == {"input_tokens": 11, "output_tokens": 7}
        no_cost_keys(record)
        events = read_trace(run_dir / record["trace"])
        assert [e["seq"] for e in events] == list(range(len(events)))
        types = [e["type"] for e in events]
        assert types[:3] == ["run_start", "prompt", "harness_start"] and types[-2:] == ["final", "run_end"]
        assert types.count("tool_call") == types.count("tool_result") == 3
        assert {e["source"] for e in events} == {"loop", "tools", "adapter"}
        no_cost_keys(events)
        start = events[0]
        assert start["tools"] == ["search_corpus", "read_page", "bash"] and start["budget"]["search"]["calls"] == 12
        assert "max_steps" not in json.dumps(start) and "max_turns" not in json.dumps(start)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["state"] == "completed" and manifest["counts"] == {"answered": 3}
    for key in ("git", "hardware", "budget_sha256", "seed", "benchmark", "corpus", "retrieval", "prompts_sha256",
                "runtime_seconds", "harness_versions", "aborted", "model"):
        assert key in manifest
    assert manifest["benchmark"]["sha256"] and manifest["corpus"]["sha256"]
    no_cost_keys(manifest)
    assert (run_dir / "work" / "syn-text-1" / "workspace" / "note.txt").is_file()


def test_reference_fields_never_reach_prompt_trace_or_workspace(scripted, fixture):
    assert CANARY in fixture["benchmark"].read_text(), "the fixture carries reference canaries"
    outcome = scripted("s3", "probe", probe=[fixture["benchmark"], fixture["db"]])
    text = all_text(outcome["run_dir"])
    assert CANARY not in text and "reference_answer" not in text
    record = outcome["records"][0]
    probe = "\n".join(e.get("text", "") for e in read_trace(outcome["run_dir"] / record["trace"])
                      if e["type"] == "model_message")
    assert "No such file or directory" in probe and "tools: search_corpus,read_page,bash" in probe
    assert "OPENROUTER" not in text and "sk-or-" not in text and "CODEX_HOME" not in probe
    for stage in ("s0", "s1", "s2"):
        assert CANARY not in all_text(scripted(stage, "closed")["run_dir"])


def test_stage_prompts_and_images(scripted, fixture, budget):
    def prompt_event(outcome, qid="syn-image-1"):
        return next(e for e in read_trace(outcome["run_dir"] / by_id(outcome)[qid]["trace"]) if e["type"] == "prompt")

    s0 = scripted("s0", "closed")
    assert by_id(s0)["syn-image-1"]["tool_calls"] == 0 and not prompt_event(s0)["images"]
    assert not any(pid[:16] in prompt_event(s0)["text"] for pid in fixture["page_ids"]["guideline"])
    assert json.loads((s0["run_dir"] / "manifest.json").read_text())["corpus"] is None

    s1 = scripted("s1", "closed")
    record = by_id(s1)["syn-image-1"]
    assert record["searches_used"] == 1 and record["search_limit"] == 1 and record["prompt_images"] == 0
    assert sum(pid in prompt_event(s1)["text"] for ids in fixture["page_ids"].values() for pid in ids) == 6

    s2 = scripted("s2", "closed")
    event = prompt_event(s2)
    assert by_id(s2)["syn-image-1"]["prompt_images"] == budget["rag"]["image_pages"] == len(event["images"])
    assert all(i["kind"] == "page" and i["source_sha256"] and os.path.isfile(i["path"]) for i in event["images"])
    assert prompt_event(s1)["text"] != event["text"]

    off = scripted("s2", "closed", images=False)
    assert by_id(off)["syn-image-1"]["prompt_images"] == 0 and not prompt_event(off)["images"]
    no_vision = scripted("s2", "closed", vision=False)
    assert by_id(no_vision)["syn-image-1"]["prompt_images"] == 0


def test_identical_search_budget_and_refusal(scripted, budget):
    budget["search"]["calls"] = 3
    outcome = scripted("s3", "exhaust", env={"FAKE_SEARCHES": "5"}, budget_override=budget)
    for record in outcome["records"]:
        assert record["searches_used"] == 3 and record["search_limit"] == 3 and record["status"] == "insufficient"
        messages = [e["text"] for e in read_trace(outcome["run_dir"] / record["trace"]) if e["type"] == "model_message"]
        assert json.loads(messages[0]) == ["ok", "ok", "ok", "refused", "refused"]


def test_wall_clock_limit_stops_harness_and_children(scripted, fixture, budget):
    budget.update(wall_clock_s=3, kill_grace_s=1)
    started = time.monotonic()
    outcome = scripted("s3", "hang", questions=fixture["questions"][:1], budget_override=budget)
    assert time.monotonic() - started < 30
    record = outcome["records"][0]
    assert (record["status"], record["error_type"]) == ("error", "timeout") and record["claims"] == []
    events = read_trace(outcome["run_dir"] / record["trace"])
    assert any(e["type"] == "abort" and e["reason"] == "wall_clock" for e in events)
    assert any(e["type"] == "budget" and e.get("kind") == "wall_clock" and e["exhausted"] for e in events)
    pids = (outcome["run_dir"] / "work" / "syn-text-1" / "workspace" / "pids.txt").read_text().split()
    time.sleep(0.5)
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat") as handle:
                assert handle.read().split(") ")[1][0] == "Z", f"process {pid} survived the limit"
        except FileNotFoundError:
            pass
    manifest = json.loads((outcome["run_dir"] / "manifest.json").read_text())
    assert manifest["aborted"] == [{"question_id": "syn-text-1", "error_type": "timeout"}]
    assert manifest["counts"] == {"error:timeout": 1}


@pytest.mark.parametrize("mode,error_type", [("garbage", "format"), ("inconsistent", "format"),
                                             ("crash", "harness_error"), ("silent", "empty_output")])
def test_failures_are_reported_not_repaired(scripted, fixture, mode, error_type):
    outcome = scripted("s0", mode, questions=fixture["questions"][:1])
    record = outcome["records"][0]
    assert (record["status"], record["error_type"]) == ("error", error_type) and record["claims"] == []
    if mode == "garbage":
        assert record["raw_output"] == "I believe the answer is 47 days." and record["parse_status"] == "unparsed"


def test_run_directory_is_never_reused(scripted, tmp, fixture, budget):
    outcome = scripted("s0", "closed")
    model = {"name": "scripted", "model_family": "test", "model_id": "x", "harness": "codex_cli", "scripted_mode": "closed"}
    spec = loop.RunSpec(run_id="again", run_dir=outcome["run_dir"], stage="s0", model=model, budget=budget)
    with pytest.raises(FileExistsError):
        loop.run(spec, fixture["questions"])
    with pytest.raises(ValueError, match="duplicate"):
        loop.run(loop.RunSpec("dup", tmp / "dup", "s0", model, budget), fixture["questions"][:1] * 2)
    assert not (tmp / "dup").exists()


def test_skill_arms_and_observed_loading(scripted, fixture):
    off = by_id(scripted("s3", "skills", skills="off"))
    oracle = by_id(scripted("s3", "skills", skills="oracle"))
    auto = by_id(scripted("s3", "skills", skills="auto"))
    not_read = by_id(scripted("s3", "closed", skills="auto"))
    for qid, audience in (("syn-text-1", "expert"), ("syn-gap-1", "patient")):
        expected = f"writing-for-{audience}s"
        assert (off[qid]["skill_arm"], off[qid]["skill_selection"], off[qid]["skill"], off[qid]["skills_loaded"]) == \
            ("without", "none", None, [])
        assert (oracle[qid]["skill_arm"], oracle[qid]["skill_selection"], oracle[qid]["skill"]) == ("with", "oracle", expected)
        assert oracle[qid]["skill_expected"] == expected
        # Both skills were read: the full list is kept, no single skill is reported.
        assert (auto[qid]["skill_arm"], auto[qid]["skill_selection"], auto[qid]["skill"]) == ("with", "model", None)
        assert sorted(auto[qid]["skills_loaded"]) == ["writing-for-experts", "writing-for-patients"]
        # Present but never read: counted as not loaded.
        assert (not_read[qid]["skill_arm"], not_read[qid]["skill"], not_read[qid]["skills_loaded"]) == ("with", None, [])


def test_skills_exist_only_in_the_skill_arms(scripted, fixture):
    for stage, skills_mode, present in (("s3", "off", 0), ("s3", "oracle", 1), ("s3", "auto", 2), ("s2", "auto", 0)):
        outcome = scripted(stage, "closed", skills=skills_mode, questions=fixture["questions"][:1])
        directory = outcome["run_dir"] / "work" / "syn-text-1" / "workspace" / ".agents" / "skills"
        assert (len(list(directory.iterdir())) if directory.exists() else 0) == present


def test_paired_rendering_uses_identical_evidence(scripted, fixture):
    source = scripted("s3", "agent")
    sources = by_id(source)
    arms = {mode: by_id(scripted("render", "render", skills=mode, sources=sources,
                                 env={"FAKE_READ_SKILL": "1"} if mode != "off" else None))
            for mode in ("off", "auto", "oracle")}
    for qid, original in sources.items():
        records = [arms[mode][qid] for mode in ("off", "auto", "oracle")]
        for key in ("evidence_sha256", "claims_sha256", "packet_sha256"):
            assert len({r[key] for r in records}) == 1 and records[0][key], key
        for record in records:
            assert record["status"] == original["status"] and record["parse_status"] == "ok"
            assert record["source_record_sha256"] == config.canonical_sha256(original)
            assert [c["pages"] for c in record["claims"]] == [c["pages"] for c in original["claims"]]
            assert [c["text"] for c in record["claims"]] == ["Rewritten: " + c["text"] for c in original["claims"]]
            assert record["searches_used"] == 0 and record["source_run_id"] == original["run_id"]
        assert [r["skill_arm"] for r in records] == ["without", "with", "with"]
        assert [r["skill_selection"] for r in records] == ["none", "model", "oracle"]
        assert records[0]["skills_loaded"] == [] and len(records[1]["skills_loaded"]) == 2 and records[1]["skill"] is None
        assert records[2]["skill"] == records[2]["skill_expected"]
        assert [r["tool_calls"] for r in records] == [0, 2, 1]


@pytest.mark.parametrize("reason", ["missing_citation", "unknown_page", "unseen_citation", "format"])
def test_unrenderable_s3_has_two_bound_failures_and_no_writer_call(scripted, fixture, reason):
    pages = {
        "unknown_page": ["no-such-page"],
        "unseen_citation": [fixture["page_ids"]["guideline"][0]],
    }.get(reason, [])
    questions = fixture["questions"][:1]
    research = scripted("s3", "garbage" if reason == "format" else "uncited",
                        questions=questions, env={"PAGES": json.dumps(pages)})
    original = research["records"][0]
    assert original["status"] == ("error" if reason == "format" else "answered")
    if reason != "format":
        assert original["claims"] == [{"text": "Blue.", "pages": pages}]
    for mode in ("off", "auto"):
        result = scripted("render", "render", questions=questions, skills=mode, sources=by_id(research))
        row = result["records"][0]
        assert row["source_run_id"] == original["run_id"]
        assert row["source_record_sha256"] == config.canonical_sha256(original)
        assert (row["status"], row["error_type"], row["source_error_type"]) == (
            "error", "source_not_completed", reason
        )
        assert row["claims"] == [] and row["evidence_sha256"] is None and "packet_sha256" not in row
        assert row["raw_output"] == "" and row["tool_calls"] == row["prompt_images"] == 0
        events = read_trace(result["run_dir"] / row["trace"])
        assert all(event["type"] not in ("harness_start", "tool_call", "prompt") for event in events)


def test_render_rejects_structural_changes_and_incomplete_sources(scripted, fixture):
    sources = by_id(scripted("s3", "agent"))
    changed = scripted("render", "render", sources=sources, env={"FAKE_DROP_CLAIM": "1"})
    for record in changed["records"]:
        assert (record["status"], record["error_type"], record["parse_status"]) == ("error", "format", "rejected")
    failed = by_id(scripted("s0", "garbage"))
    for record in scripted("render", "render", sources=failed)["records"]:
        assert (record["status"], record["error_type"]) == ("error", "source_not_completed")
    for record in scripted("render", "render", sources={})["records"]:
        assert record["error_type"] == "source_not_completed"


def test_p4_preserves_abstention_without_model_call(scripted):
    sources = by_id(scripted("s3", "skills", skills="off"))
    rendered = scripted("render", "render", skills="auto", sources=sources)
    assert rendered["manifest"]["outputs_sha256"]["responses.jsonl"]
    for row in rendered["records"]:
        assert row["status"] == "insufficient" and row["carried_abstention"]
        assert row["claims"] == [] and not row["skills_loaded"] and not row["usage"]
        assert not row["tool_calls"]


@pytest.mark.parametrize("valid", [False, True])
def test_native_render_records_bind_to_paired_evaluator(monkeypatch, tmp, fixture, budget, valid):
    """Run the actual S3 and writing loops with scripted processes and zero inference requests."""
    from unittest.mock import Mock

    from step3.tests.conftest import ScriptedAdapter
    from step4.s2_skill_comparison import ab_skills
    from study_support.s2_levels import decision
    from study_support.s3_scoring import core

    monkeypatch.setattr(loop, "get_adapter", lambda _: ScriptedAdapter())
    monkeypatch.setattr(core, "ROOT", tmp)
    q = dict(fixture["questions"][0], family_id="synthetic", answerable=True, criteria=["Blue"],
             reference="Blue", evidence=[{"page_id": "p1"}])
    questions = tmp / "questions.jsonl"
    core.write_rows(questions, [q])
    paths, scores = [], []
    for name in ("research", "without", "with"):
        research = name == "research"
        model = config.load_model("qwen4")
        model.update(scripted_mode=("agent" if valid else "uncited") if research else "render",
                     scripted_env={"PAGES": '["no-such-page"]', "FAKE_READ_SKILL": "1"})
        spec = loop.RunSpec(
            name, tmp / "runs" / name, "s3" if research else "render", model, budget,
            skills_mode="auto" if name == "with" else "off", corpus_path=fixture["db"],
            retrieval_cmd=fixture["retrieval_cmd"], seed=20261213,
        )
        result = loop.run(
            spec, [q], benchmark_path=questions, source_path=paths[0] if paths else None,
            sources={r["question_id"]: r for r in core.rows(paths[0])} if paths else None,
        )
        paths.append(spec.run_dir / "responses.jsonl")
        if not research:
            row = decision.decision(q, result["records"][0])
            scores.append(dict(row, correct=False))

    evaluate = ab_skills.prepare_preferences(questions, paths[1:], [tuple(scores)], expected_source=paths[0])
    judge = Mock(tasks=0, return_value={"preference": "tie", "reason": "Same"})
    rating = evaluate(0, judge)
    if valid:
        judge.assert_called_once()
        assert rating["equal_input_protocol"] and rating["preference"] == 0.5
    else:
        judge.assert_not_called()
        assert rating["source_error_type"] == "unknown_page" and rating["reason"] == "source_not_completed"
