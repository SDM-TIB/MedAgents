"""Offline native pairing checks with fictional questions and sealed response files."""

import shutil
from unittest.mock import Mock

import pytest

from step4.s2_skill_comparison import ab_skills
from study_support.s2_levels import audience
from study_support.s3_scoring import core, stats


def pair_summary(pairs, ratings):
    """Account for each question once, keeping failed research outside the packet count."""
    core.require(
        [r["question_id"] for r in ratings] == [x["question_id"] for x, _ in pairs],
        "Missing or reordered preference rows",
    )
    verified = sum(
        r["equal_input_protocol"] is True and r["reason"] != "source_not_completed" for r in ratings
    )
    failures = sum(
        r["equal_input_protocol"] is False
        and r["reason"] == "source_not_completed"
        and core.string(r.get("source_error_type"))
        for r in ratings
    )
    core.require(verified + failures == len(pairs), "Unverified pair")
    return {
        "pairs": verified,
        "source_not_completed": failures,
        "rates": {r["question_id"]: r["reason"] for r in ratings},
    }


@pytest.fixture
def native(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    questions = tmp_path / "synthetic.jsonl"
    qs = [
        {
            "question_id": qid,
            "family_id": "triangle",
            "question": "What color is the triangle?",
            "audience": "expert",
            "answerable": qid != "gap",
            "reference": "Blue" if qid != "gap" else None,
            "criteria": ["Blue"] if qid != "gap" else [],
            "evidence": [{"page_id": "p1"}] if qid != "gap" else [],
        }
        for qid in ("failure", "good", "gap")
    ]
    core.write_rows(questions, qs)
    paths = {name: tmp_path / "runs" / name / "responses.jsonl" for name in ("research", "without", "with")}
    records = {name: [] for name in paths}
    traces = {name: {} for name in paths}
    for name in paths:
        for q in qs:
            research = name == "research"
            qid = q["question_id"]
            failed = qid == "failure"
            claims = [{"text": "Blue", "pages": ["p1"]}] if qid == "good" else []
            row = {
                "run_id": name,
                "stage": "s3" if research else "render",
                "question_id": qid,
                "audience": "expert",
                "model": "qwen4",
                "model_id": "qwen/qwen4",
                "model_family": "qwen",
                "harness": "synthetic",
                "images": True,
                "skill_arm": "with" if name == "with" else "without",
                "skill_selection": "model" if name == "with" else "none",
                "skill": None,
                "skills_loaded": [],
                "status": "error" if failed else "answered" if claims else "insufficient",
                "claims": claims,
                "claims_sha256": core.digest(core.canonical(claims).encode()),
                "evidence_sha256": "a" * 64 if claims else None,
                "pages_unknown": [],
                "pages_unseen": [],
                "parse_status": None if failed else "ok",
            }
            if not research:
                row.update(
                    source_run_id="research",
                    source_record_sha256=core.digest(
                        core.canonical(records["research"][len(records[name])]).encode()
                    ),
                )
            if failed:
                row.update(
                    error_type="format" if research else "source_not_completed",
                    raw_output="unparseable" if research else "",
                    prompt_images=0,
                    tool_calls=0,
                )
                if not research:
                    row.update(source_error_type="format")
            elif not research:
                row.update(
                    evidence_sha256="b" * 64 if claims else core.digest(b"[]"),
                    packet_sha256=core.digest(qid.encode()),
                    trace=f"traces/{qid}.jsonl",
                )
                traces[name][row["trace"]] = dict(row, type="run_start", source="loop")
            records[name].append(row)

    def scores(name):
        return [
            {
                **{k: q[k] for k in ("question_id", "family_id", "audience", "answerable")},
                "correct": row["status"] != "error",
                "status": row["status"],
                "judge_errors": {},
            }
            for q, row in zip(qs, records[name], strict=True)
        ]

    pairs = stats.pair_rows(scores("without"), scores("with"))

    def prepare(change=None, *, joint=False):
        for name, path in paths.items():
            path.parent.mkdir(parents=True)
            core.write_rows(path, records[name])
            manifest = {
                "stage": "s3" if name == "research" else "render",
                "run_id": name,
                "images": True,
                "skills_mode": "auto" if name == "with" else "off",
                "state": "completed",
                "model_file": {"sha256": "f" * 64},
                "benchmark": {"sha256": core.sha(questions)},
                "outputs_sha256": {"responses.jsonl": core.sha(path)},
            }
            if name != "research":
                source = paths["research"]
                manifest["source_responses"] = {"path": str(source), "sha256": core.sha(source)}
                (path.parent / "traces").mkdir()
                for rel, event in traces[name].items():
                    core.write_rows(path.parent / rel, [event])
                    manifest["outputs_sha256"][rel] = core.sha(path.parent / rel)
            if change:
                change(name, manifest)
            if manifest:
                core.write(path.with_name("manifest.json"), manifest)
        return ab_skills.prepare_preferences(
            questions,
            [paths["without"], paths["with"]],
            pairs,
            expected_source=paths["research"] if joint else None,
        )

    return records, pairs, prepare


@pytest.mark.parametrize("joint", [False, True])
def test_symmetric_failure_is_a_zero_in_both_arms_without_a_judgment(native, joint):
    records, pairs, prepare = native
    evaluate = prepare(joint=joint)
    judge = Mock(tasks=0, return_value={"preference": "tie", "reason": "Identical"})
    ratings = [evaluate(i, judge) for i in range(len(pairs))]
    judge.assert_called_once()
    failed, gap, answered = ratings
    assert not ab_skills.fixed_inputs(records["without"][0], records["with"][0])
    assert failed["equal_input_protocol"] is False
    assert (failed["reason"], failed["source_error_type"]) == ("source_not_completed", "format")
    assert failed["preference"] is failed["judgment"] is failed["judge_task"] is None
    assert gap["equal_input_protocol"] and gap["reason"] == "gap"
    assert answered["equal_input_protocol"] and answered["preference"] == 0.5
    assert pair_summary(pairs, ratings) == {
        "pairs": 2,
        "source_not_completed": 1,
        "rates": {"failure": "source_not_completed", "gap": "gap", "good": None},
    }
    assert stats.paired(pairs)["n"] == 3
    result = ab_skills.skill_summary(pairs, ratings)
    assert result["source_not_completed_all_questions"] == 1
    assert result["source_errors_all_questions"] == {"format": 1}
    summary = result["all"]
    assert summary["skill_correct"]["n"] == 2 and summary["skill_correct_observed"]["n"] == 1
    assert failed["routing"] == gap["routing"] == "unobservable"
    assert summary["source_not_completed"] == 1 and summary["unverified_pairs"] == 0
    assert summary["unrated"] == {"source_not_completed": 1}
    assert summary["coverage"] == 0.5 and summary["candidate_preference"]["n"] == 1
    ni = summary["noninferiority"]
    assert ni["result"] == "inconclusive" and "unverified_inputs" in ni["limitations"]
    assert (ni["delta"]["n"], ni["delta"]["baseline"], ni["delta"]["candidate"]) == (2, 1, 1)


def unrenderable(records, reason):
    source = records["research"][0]
    pages = [] if reason == "missing_citation" else ["no-such-page" if reason == "unknown_page" else "p1"]
    claims = [{"text": "Blue.", "pages": pages}]
    source.update(
        status="answered",
        error_type=None,
        parse_status="ok",
        claims=claims,
        claims_sha256=core.digest(core.canonical(claims).encode()),
        evidence_sha256="b" * 64 if pages else None,
        raw_output=core.canonical({"status": "answered", "claims": claims}),
        pages_unknown=pages if reason == "unknown_page" else [],
        pages_unseen=pages if reason in ("unknown_page", "unseen_citation") else [],
        foreign_tool_calls=int(reason == "foreign_tool_calls"),
    )
    for arm in ("without", "with"):
        records[arm][0].update(
            source_record_sha256=core.digest(core.canonical(source).encode()), source_error_type=reason
        )


@pytest.mark.parametrize(
    "reason", ["missing_citation", "unknown_page", "unseen_citation", "foreign_tool_calls"]
)
def test_s3_keeps_answer_while_two_writers_fail(native, reason):
    records, pairs, prepare = native
    unrenderable(records, reason)
    evaluate = prepare()
    judge = Mock(tasks=0)
    row = evaluate(0, judge)
    judge.assert_not_called()
    assert row["reason"] == "source_not_completed" and row["source_error_type"] == reason
    assert row["preference"] is None and not row["equal_input_protocol"]
    assert row["routing"] == "unobservable" and not row["skill_correct"]
    assert records["research"][0]["status"] == "answered"
    assert not any(x["correct"] for x in pairs[0]) and stats.paired(pairs)["n"] == 3


@pytest.mark.parametrize("change", ["packet", "wrong_reason", "stale_hash", "wrong_source_id"])
def test_agreeing_arms_cannot_fabricate_a_packet_or_exclusion(native, change):
    records, _, prepare = native
    unrenderable(records, "unknown_page")
    for arm in ("without", "with"):
        row = records[arm][0]
        if change == "packet":
            row.update(
                status="answered",
                error_type=None,
                claims=records["research"][0]["claims"],
                packet_sha256="a" * 64,
                evidence_sha256="b" * 64,
                claims_sha256=records["research"][0]["claims_sha256"],
            )
            del row["source_error_type"]
        elif change == "wrong_reason":
            row["source_error_type"] = "missing_citation"
        elif change == "wrong_source_id":
            row["source_run_id"] = "other"
        else:
            row["source_record_sha256"] = "a" * 64
    with pytest.raises(ValueError):
        prepare()


def test_technical_failures_cannot_gain_routing_credit(native):
    records, _, _ = native
    row = dict(records["with"][0], skill="writing-for-experts", skills_loaded=["writing-for-experts"])
    for reason in ("timeout", "provider_error", "source_not_completed"):
        row.update(error_type=reason)
        assert audience.routing("expert", row) == "unobservable"
        assert audience.skill_correct("expert", row) is False


@pytest.mark.parametrize("key", ["packet_sha256", "evidence_sha256", "source_record_sha256"])
def test_forged_matching_response_hashes_disagree_with_native_trace(native, key):
    records, _, prepare = native
    for arm in ("without", "with"):
        records[arm][1][key] = "d" * 64
    with pytest.raises(ValueError, match="pre-write trace"):
        prepare()


def test_joint_check_rejects_an_unaccounted_or_misclassified_row(native):
    _, pairs, prepare = native
    evaluate = prepare(joint=True)
    judge = Mock(tasks=0, return_value={"preference": "tie", "reason": "Identical"})
    ratings = [evaluate(i, judge) for i in range(len(pairs))]
    with pytest.raises(ValueError):
        pair_summary(pairs, ratings[:-1])
    for changed in (
        {"reason": "unverified_pair"},
        {"equal_input_protocol": True},
        {"source_error_type": None},
    ):
        with pytest.raises(ValueError):
            pair_summary(pairs, [dict(ratings[0], **changed), *ratings[1:]])


def test_explicit_run_ids_require_the_same_actual_source(native):
    records, _, prepare = native
    for name in ("without", "with"):
        records[name][0]["source_run_id"] = "other_source"
    with pytest.raises(ValueError):
        prepare()


def test_no_render_metadata_can_substitute_for_a_failed_source(native):
    records, _, prepare = native
    for name in ("without", "with"):
        records[name][0].update(source_run_id="research", packet_sha256="e" * 64, evidence_sha256="f" * 64)
    assert not ab_skills.fixed_inputs(records["without"][0], records["with"][0])
    with pytest.raises(ValueError):
        prepare()


def test_failure_needs_manifests_even_when_both_records_name_the_same_run(native):
    records, _, prepare = native
    for name in ("without", "with"):
        records[name][0]["source_run_id"] = "research"
    with pytest.raises(ValueError):
        prepare(lambda _, manifest: manifest.clear())


@pytest.mark.parametrize(
    "name,index,field,value",
    [
        ("research", 0, "question_id", "other"),
        ("research", 0, "run_id", "other"),
        ("research", 0, "status", "insufficient"),
        ("research", 0, "error_type", None),
        ("research", 0, "skill_arm", "with"),
        ("research", 0, "evidence_sha256", "d" * 64),
        ("research", 1, "claims", []),
        ("research", 1, "evidence_sha256", None),
        ("with", 0, "question_id", "good"),
        ("with", 0, "run_id", "without"),
        ("with", 0, "source_run_id", None),
        ("with", 0, "error_type", "format"),
        ("with", 0, "status", "answered"),
        ("with", 0, "model_id", "qwen/other"),
        ("with", 0, "skill_selection", "oracle"),
        ("with", 0, "evidence_sha256", "a" * 64),
        ("with", 0, "packet_sha256", "a" * 64),
        ("with", 0, "claims_sha256", "b" * 64),
        ("with", 0, "raw_output", "Blue"),
        ("with", 0, "tool_calls", 1),
        ("with", 0, "images_delivered", 1),
        ("with", 0, "parse_status", "ok"),
        ("with", 1, "source_run_id", "other"),
        ("with", 1, "claims_sha256", "d" * 64),
        ("with", 1, "evidence_sha256", "d" * 64),
        ("with", 1, "packet_sha256", "d" * 64),
    ],
)
def test_mismatches_fail_before_any_preference_call(native, name, index, field, value):
    records, _, prepare = native
    records[name][index][field] = value
    with pytest.raises(ValueError):
        prepare()


@pytest.mark.parametrize("name", ["research", "without", "with"])
@pytest.mark.parametrize("issue", ["missing_id", "missing_row", "duplicate_row", "missing_manifest"])
def test_no_implicit_failure_when_source_or_arm_is_incomplete(native, name, issue):
    records, _, prepare = native
    if issue == "missing_id":
        del records[name][0]["question_id"]
    if issue == "missing_row":
        records[name].pop(0)
    if issue == "duplicate_row":
        records[name].append(records[name][0])

    def change(stage, manifest):
        if stage == name and issue == "missing_manifest":
            manifest.clear()

    with pytest.raises(ValueError):
        prepare(change)


@pytest.mark.parametrize(
    "index,field", [(0, "evidence_sha256"), (1, "packet_sha256"), (1, "source_run_id")]
)
def test_missing_on_both_sides_is_not_proof(native, index, field):
    records, _, prepare = native
    for arm in ("without", "with"):
        del records[arm][index][field]
    with pytest.raises(ValueError):
        prepare()


@pytest.mark.parametrize("change", [{"correct": True}, {"status": "answered"}])
def test_never_overwrite_an_inconsistent_score(native, change):
    _, pairs, prepare = native
    pairs[0][0].update(change)
    with pytest.raises(ValueError):
        prepare()


@pytest.mark.parametrize("issue", ["other_source", "wrong_hash", "changed_arm", "missing_source"])
def test_sealed_provenance_is_required_even_for_identical_payloads(native, tmp_path, issue):
    _, _, prepare = native

    def change(stage, manifest):
        if stage != "with":
            return
        if issue == "other_source":
            copy = tmp_path / "runs" / "copy"
            shutil.copytree(tmp_path / "runs" / "research", copy)
            manifest["source_responses"]["path"] = str(copy / "responses.jsonl")
        elif issue == "wrong_hash":
            manifest["source_responses"]["sha256"] = "0" * 64
        elif issue == "changed_arm":
            manifest["outputs_sha256"]["responses.jsonl"] = "0" * 64
        else:
            del manifest["source_responses"]

    with pytest.raises(ValueError):
        prepare(change)
