"""Exercise the synthetic panel with deterministic judge responses only."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from eval import decision, judge, score
from infra import p5_cases as cases
from infra import p5_controls as checker


def oracle(item, seen, fail=None):
    """Reply with predetermined labels so we can test the actual scoring program."""
    truth = item["expected"]

    def reply(kind, _instruction, data, schema, images=()):
        seen[kind] += 1
        assert item["question"]["question_id"] not in json.dumps(data)
        assert not {"kind", "expected", "question_id", "family_id"} & data.keys()
        if kind == fail:
            raise judge.JudgeFailure("forced_failure")
        if kind == "atomize":
            assert data["response"] == item["response"]["answer"]
            result = {
                "groups": {k: {"atoms": [text]} for k, text in data["statements"].items()},
                "unlinked": [],
                "exhaustive": True,
            }
        elif kind == "content":
            assert data["response"] == item["response"]["answer"] and len(data["criteria"]) == 2
            result = {
                "criteria": {
                    "K1": {"verdict": "wrong" if item["kind"] == "wrong_unit" else "met", "reason": "unit"},
                    "K2": {
                        "verdict": "missing" if item["kind"] == "omission" else "met",
                        "reason": "floor",
                    },
                },
                "no_factual_error": truth["flag"],
                "faithful_atoms": True,
                "reason": "control",
            }
        elif kind == "evidence":
            assert set(data) == {"question", "atoms"} and len(images) == 1
            assert images[0][0:2] == ("P1", "image/png") and images[0][2].startswith(b"\x89PNG")
            result = {"assessments": {}}
            for key, label in zip(data["atoms"], truth["atoms"], strict=True):
                x, y = label["center"]
                u, v = x * 1000 // cases.WIDTH, y * 1000 // cases.HEIGHT
                box = {
                    "image": "P1",
                    "x0": u - 25,
                    "x1": u + 25,
                    "y0": v - 25,
                    "y1": v + 25,
                    "detail": "cell",
                }
                result["assessments"][key] = {
                    "verdict": label["verdict"],
                    "reason": "fixture",
                    "regions": [] if label["verdict"] == "unsupported" else [box],
                }
        elif kind == "abstention":
            result = {"genuine": truth["genuine"], "reason": "fixture"}
        else:
            assert kind == "audience"
            result = {"language": True, "clarity": True, "framing": True, "reason": "fixture"}
        judge.validate(result, schema)
        return result

    return reply


def test_reproducible_design_with_two_distinct_images(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    first = checker.design(a)
    assert first == checker.design(b)
    assert first["fixtures"]["sheet-1.png"] != first["fixtures"]["sheet-2.png"]
    assert first["params"]["synthetic"] and not first["params"]["selection"]
    assert first["params"]["n"] == 64


def test_all_conditions_against_real_score_function(tmp_path):
    tasks, pages = cases.materialize(tmp_path)
    seen = Counter()
    rows = []
    for item in tasks:
        q, r = item["question"], item["response"]
        assert decision.classify(r) == r["status"]
        rows.append(score.evaluate(q, r, pages, oracle(item, seen)))
    assert dict(seen) == {"atomize": 48, "content": 48, "evidence": 48, "audience": 48, "abstention": 16}
    assert sum(seen.values()) + 2 == checker.LIMIT
    counts = checker.summarize(tasks, rows)
    assert counts["all"]["expected_pass"] == counts["all"]["pipeline_pass"] == 24
    assert counts["all"]["strict_agrees"] == 64
    assert counts["all"]["all_decisions_agree"] == 64
    assert counts["all"]["criteria_agree"] == counts["all"]["criteria_observed"] == 96
    assert counts["all"]["capacity_center_hit"] == 40
    assert counts["all"]["floor_center_hit"] == 32
    assert counts["all"]["color_center_hit"] == 8
    assert counts["all"]["claims"] == counts["all"]["verdict_agrees"] == 96
    assert counts["all"]["locations"] == counts["all"]["center_hit"] == 80
    assert counts["all"]["hit_extends_to_another_row"] == 0
    assert counts["all"]["all_met_flag_false"] == 8
    for field in ("evidence", "flag", "content"):
        assert counts["all"][field + "_agrees"] == 48
    assert counts["all"]["genuine_agrees"] == 16
    assert counts["omission"]["content_yes"] == counts["wrong_page"]["evidence_yes"] == 0
    assert counts["omission"]["evidence_yes"] == counts["wrong_page"]["content_yes"] == 8
    with pytest.raises(ValueError, match="Wrong control pairing"):
        checker.summarize(tasks, rows[::-1])
    with pytest.raises(ValueError, match="Duplicate"):
        checker.summarize(tasks + [tasks[0]], rows + [rows[0]])
    with pytest.raises(ValueError, match="Incomplete"):
        checker.summarize(tasks[:-1], rows[:-1])


@pytest.mark.parametrize("stage", ["content", "atomize", "evidence", "abstention", "audience"])
def test_failed_negative_is_not_credited_as_correctly_rejected(tmp_path, stage):
    _, pages = cases.materialize(tmp_path)
    item = cases.case(0, "disguised" if stage == "abstention" else "wrong_unit")
    r = score.evaluate(item["question"], item["response"], pages, oracle(item, Counter(), stage))
    counts = checker.observe(item, r)
    assert counts["any_judge_error"] == 1
    assert counts["strict_observed"] == counts["strict_agrees"] == int(stage == "audience")
    if stage in ("content", "evidence"):
        assert counts[stage + "_observed"] == counts[stage + "_agrees"] == 0


def test_region_count_requires_matching_verdict_unique_binding_and_page():
    truth = cases.case(0, "omission")["expected"]["atoms"]
    x, y = truth[0]["center"]
    region = {"page_id": "sheet1", "box": [x, y, x + 1, y + 1]}
    atom = {"claim_id": "C1", "verdict": "supported", "regions": [region]}

    def count(*atoms):
        data = Counter()
        checker.check_regions(data, truth, {"atoms": atoms})
        return data

    assert count(atom)["center_hit"] == 1
    assert not count(atom, atom)["center_hit"]
    assert not count({**atom, "claim_id": "U"})["center_hit"]
    assert not count({**atom, "verdict": "contradicted"})["center_hit"]
    region["page_id"] = "sheet2"
    assert not count(atom)["center_hit"]
    region.update(page_id="sheet1", box=[x - 20, y - 20, x, y])
    assert not count(atom)["center_hit"]
    region["box"] = [0, 0, x + 1, cases.Y[1] + 1]
    result = count(atom)
    assert result["hit_extends_to_another_row"] == result["center_hit"] == 1
    assert result["hit_extends_to_another_column"] == 1


def test_reservation_survives_replanning(tmp_path):
    checker.reserve(tmp_path, "a" * 64, "first")
    with pytest.raises(FileExistsError):
        checker.reserve(tmp_path, "b" * 64, "second")


def test_optional_routes_require_an_explicit_action():
    with pytest.raises(ValueError, match="Choose live"):
        checker.measure(None)
    with pytest.raises(ValueError, match="Choose live"):
        checker.measure(None, live=True, replay="test")


def test_full_reservation_journals_and_replay_without_network(tmp_path, monkeypatch):
    from eval import core, parallel
    from infra import p5_level_check, record
    from paper import diagnostics, figures, technical

    # Exercise the production pool, request digests, materialization and replay.
    for module in (record, checker):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "build").mkdir()
    monkeypatch.setattr(record, "git", lambda *a: "a" * 40)
    monkeypatch.setattr(core, "git", lambda *a: "")
    monkeypatch.setattr(checker, "files", lambda: [checker.__file__, cases.__file__])
    monkeypatch.setattr(judge, "credentials", lambda _: "local-fixture")
    monkeypatch.setattr(parallel, "verify_gemma_route", lambda _: None)
    monkeypatch.setattr(judge, "request_openrouter", lambda *_: pytest.fail("Unexpected request"))
    plan = checker.freeze()
    tasks = core.rows(plan / "cases.jsonl")

    def send(self, wire, entry):
        assert not self.replay
        self.pool.admit(False)
        item = tasks[self.index]
        values = [c["text"] for c in item["response"]["claims"]]
        emit = oracle(item, Counter())
        data = {"response": item["response"]["answer"]}
        kind = entry["kind"]
        images = []
        if kind == "atomize":
            data["statements"] = {f"C{i}": s for i, s in enumerate(values, 1)}
        elif kind == "content":
            data["criteria"] = item["question"]["criteria"]
        elif kind == "evidence":
            data = {
                "question": item["question"]["question"],
                "atoms": {f"C{i}.1": s for i, s in enumerate(values, 1)},
            }
            images = [("P1", "image/png", b"\x89PNG")]
        schema = json.loads(wire)["response_format"]["json_schema"]["schema"]
        result = emit(kind, "", data, schema, images)
        entry["attempts"].append(
            {
                "attempt": 1,
                "provider": self.provider,
                "wire_sha256": entry["wire_sha256"],
                "requested_model": self.requested,
                "error": None,
            }
        )
        entry.update(
            candidate=core.canonical(result),
            model_version=self.expected,
            upstream=core.CONFIG["gemma_upstream"],
        )

    monkeypatch.setattr(judge.Judge, "_send", send)
    run = checker.measure(plan, live=True)
    summary = core.read(run / "summary.json")
    assert summary["judge_calls"] == 208
    assert summary["groups"]["all"]["strict_agrees"] == 64
    reservation = core.read(run / "reservation.json")
    assert reservation["run_id"] == run.name
    assert reservation["sha256"] == core.sha(
        tmp_path / "build/synthetic-reservations" / f"{checker.VERSION}.json"
    )
    with pytest.raises(ValueError, match="already reserved"):
        checker.measure(plan, live=True)
    monkeypatch.setattr(judge, "credentials", lambda _: pytest.fail("Replay needs no key"))
    replay = checker.measure(plan, replay=run)
    assert all(core.sha(run / name) == core.sha(replay / name) for name in checker.OUTPUTS)
    assert p5_level_check.check(run)["agreement"]
    monkeypatch.setattr(core, "ROOT", tmp_path)
    reports = {
        key: diagnostics.evidence(key, {"run": p.name, "sha256": core.sha(p / "manifest.json")})
        for key, p in (("fixture_design", plan), ("fixture_measurement", run), ("fixture_replay", replay))
    }
    assert diagnostics.table_controls(reports)["groups"] == summary["groups"]
    assert "Fictional tables" in technical.fixture_results(summary["groups"])
    slides = list(figures.table_checks({"synthetic": {"table_cases": summary}}))
    assert len(slides) == 2 and "80 / 80" in slides[-1].body
    (run / "raw.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="Synthetic replay disagrees"):
        diagnostics.table_controls(reports)
    with pytest.raises(ValueError, match="Changed fixture artifact"):
        checker.measure(plan, replay=run)


@pytest.mark.parametrize("verdict", ["unreadable", "uncited", "unknown_page"])
def test_missing_evidence_cannot_score_as_correct_rejection(tmp_path, verdict):
    _, pages = cases.materialize(tmp_path)
    item = cases.case(0, "wrong_page")
    row = score.evaluate(item["question"], item["response"], pages, oracle(item, Counter()))
    row["evidence_result"]["atoms"][0]["verdict"] = verdict
    counts = checker.observe(item, row)
    assert counts["single_atom_verdicts"] == 1
    assert counts["strict_observed"] == counts["strict_agrees"] == counts["evidence_agrees"] == 0
    assert counts["all_decisions_agree"] == 0


def test_unlinked_evidence_and_uncertain_criteria_are_incomplete(tmp_path):
    _, pages = cases.materialize(tmp_path)
    item = cases.case(0, "omission")
    row = score.evaluate(item["question"], item["response"], pages, oracle(item, Counter()))
    row["evidence_result"]["atoms"][0]["claim_id"] = "U"
    row["content_result"]["criteria"][1]["verdict"] = "uncertain"
    counts = checker.observe(item, row)
    assert counts["criteria_observed"] == 1 and counts["criteria"] == 2
    assert counts["strict_agrees"] == counts["evidence_agrees"] == counts["content_agrees"] == 0
    assert counts["all_decisions_agree"] == 0


def test_a_matching_binary_decision_cannot_hide_a_wrong_criterion(tmp_path):
    _, pages = cases.materialize(tmp_path)
    item = cases.case(0, "wrong_unit")
    row = score.evaluate(item["question"], item["response"], pages, oracle(item, Counter()))
    row["content_result"]["criteria"][0]["verdict"] = "met"
    counts = checker.observe(item, row)
    assert counts["strict_agrees"] == counts["content_agrees"] == 1
    assert counts["criteria_agree"] == 1 and counts["all_decisions_agree"] == 0
