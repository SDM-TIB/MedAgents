"""Synthetic checks of the path from run artifacts to tables. They establish software behavior only."""

from __future__ import annotations

import json

import pytest
from conftest import PLAN, entry

from eval import core
from paper import __main__ as cli
from paper.build import build, check, trace
from paper.guards import GuardError


def full_study(world) -> dict:
    """A frozen search with its add-on, a development screen and a registered test with skills."""
    frozen = world.freeze()
    sha = core.sha(world.root / "retrieval/FROZEN.yaml")
    dev = [world.score(world.generation(f"gen-dev-{i}", frozen=sha), offset=i) for i in range(2)]
    without = world.generation("gen-test-without", stage="render", frozen=sha)
    with_skill = world.generation("gen-test-with", stage="render", skills="auto", frozen=sha)
    world.plan(
        {"without": without, "with": with_skill},
        {"skills": {"baseline": "without", "candidate": "with", "skills": True}},
    )
    test = [
        world.score(without, split="test", arm="without"),
        world.score(with_skill, split="test", arm="with", offset=2),
    ]
    return {
        "retrieval": {"figure_text_run": world.figure_text(frozen)},
        "panels": [
            {
                "id": "dev_screen", "split": "dev", "title": "Development screen",
                "arms": [entry("first", dev[0]), entry("second", dev[1])],
                "comparisons": [entry("second_vs_first", world.compare(dev[0], dev[1]))],
            },
            {
                "id": "test", "split": "test", "title": "Locked test", "plan": PLAN,
                "arms": [entry("without", test[0], "Without skill"), entry("with", test[1], "With skill")],
                "comparisons": [entry("skills", world.compare(*test, split="test", arm="skills", skills=True))],
            },
        ],
    }  # fmt: skip


def registered_test(world, arms=("a", "b"), **score_options) -> tuple[dict, dict]:
    """A minimal registered test with two arms. Returns the spec content and the response paths."""
    responses = {arm: world.generation(f"gen-{arm}") for arm in arms}
    world.plan(responses, {})
    runs = {
        arm: world.score(path, split="test", arm=arm, **score_options) for arm, path in responses.items()
    }
    panel = {"id": "test", "split": "test", "title": "Locked test", "plan": PLAN,
             "arms": [entry(arm, run) for arm, run in runs.items()]}  # fmt: skip
    return {"panels": [panel]}, responses


def expect(code, world, content, **options):
    """The build stops with this guard and leaves no output behind, not even a partial one."""
    with pytest.raises(GuardError) as caught:
        build(world.spec(content), world.root / "build/rejected", **options)
    assert caught.value.code == code
    assert [
        p.name for p in (world.root / "build").iterdir() if "rejected" in p.name or p.name.startswith(".")
    ] == []


# ---------------------------------------------------------------------------------------------
# The complete path
# ---------------------------------------------------------------------------------------------


def test_full_study_builds_tables_with_traceable_cells(world):
    content = full_study(world)
    out = world.root / "build/out"
    record = build(world.spec(content), out)

    assert record["status"] == "verified" and record["relaxed_guards"] == []
    expected = {"p2_dev_retrieval", "p2_dev_figure_text", "dev_screen_systems", "dev_screen_primary",
                "dev_screen_checks", "dev_screen_failures", "dev_screen_paired", "test_systems", "test_primary",
                "test_checks", "test_failures", "test_paired", "test_skills"}  # fmt: skip
    assert set(record["tables"]) == expected
    for table in expected:
        for suffix in ("tsv", "md", "tex"):
            assert (out / f"tables/{table}.{suffix}").is_file()

    # A printed cell carries the exact recorded value and points at the artifact it came from.
    run = content["panels"][1]["arms"][1]["run"]
    summary = core.read(world.root / "runs" / run / "summary.json")
    cell = next(c for c in record["tables"]["test_primary"]["cells"]
                if c["row"] == "with" and c["column"] == "Correct (%)")  # fmt: skip
    assert cell["value"] == summary["correct"]
    assert cell["text"] == f"{100 * summary['correct']['estimate']:.1f}"
    assert cell["sources"] == [{"file": "summary.json", "pointer": "/correct", "run_id": run}]
    assert cell["questions"] == {"run_id": run, "file": "scores.jsonl", "subset": "all", "field": "correct"}
    assert record["runs"][run]["generation"]["stage"] == "render"
    assert record["panels"]["test"]["plan"]["sha256"] == core.sha(world.root / PLAN)

    # Captions and notes state the split. The add-on stays outside the primary retrieval table.
    primary = (out / "tables/test_primary.md").read_text()
    assert (
        "Locked test set, one registered run per arm" in primary
        and "human calibration is pending" in primary
    )
    assert "exploratory" in (out / "tables/dev_screen_primary.md").read_text()
    assert "bm25_figure_ocr" not in (out / "tables/p2_dev_retrieval.tsv").read_text()
    assert "not part of the frozen search" in (out / "tables/p2_dev_figure_text.tex").read_text()

    # Nothing protected or local leaves the run folders.
    everything = "".join(p.read_text() for p in out.rglob("*") if p.is_file())
    for private in ("synthetic region text", "must never be exported", "synthetic atom", str(world.root)):
        assert private not in everything


def test_check_detects_changes_and_rebuilds_identically(world):
    spec = world.spec(full_study(world))
    out = world.root / "build/out"
    build(spec, out)

    assert check(out, spec)["rebuilt"] is True
    (out / "evidence_chain.tsv").unlink()
    assert check(out)["absent"] == ["evidence_chain.tsv"]  # may be withheld from a public copy
    table = out / "tables/test_primary.tsv"
    table.write_text(table.read_text().replace("Without skill", "Our system"))
    with pytest.raises(GuardError, match="altered-output"):
        check(out)
    table.unlink()
    assert "tables/test_primary.tsv" in check(out)["absent"]  # other formats of the table remain
    for suffix in ("md", "tex"):
        (out / f"tables/test_primary.{suffix}").unlink()
    with pytest.raises(GuardError, match="missing-output"):
        check(out)


def test_example_spec_is_valid():
    from pathlib import Path

    from paper.spec import load

    example = load(Path(__file__).resolve().parents[1] / "spec.example.json")
    assert [panel.split for panel in example.panels] == ["dev", "test"] and example.retrieval


def test_trace_follows_a_cell_to_page_regions(world):
    content = full_study(world)
    out = world.root / "build/out"
    build(world.spec(content), out)

    lines = trace(out, "test_primary", "with", "Correct (%)")
    assert "questions: 18 in subset 'all'" in "\n".join(lines)
    assert trace(out, "test_primary", "with", "4") == lines  # a column may be given by its number
    paired = "\n".join(trace(out, "test_paired", "skills", "Δ correct (pp)"))
    assert "deltas.jsonl" in paired and "delta=-1" in paired

    run = content["panels"][1]["arms"][1]["run"]
    supported = next(
        r for r in core.rows(world.root / "runs" / run / "scores.jsonl") if r["correct"] and r["answerable"]
    )
    chain = "\n".join(trace(out, "test_primary", "with", "Correct (%)", supported["question_id"]))
    assert supported["question_id"] in chain and "scores.jsonl" in chain
    with pytest.raises(GuardError, match="unknown-cell"):
        trace(out, "test_primary", "with", "No such column")


def test_command_line_reports_a_guard_without_a_traceback(world, capsys):
    content, _ = registered_test(world)
    content["panels"][0]["arms"].pop()
    spec, out = world.spec(content), world.root / "build/out"

    assert cli.main(["build", "--spec", str(spec), "--out", str(out)]) == 2
    assert "[unreported-registered-result]" in capsys.readouterr().err
    assert cli.main(["build", "--spec", str(spec), "--out", str(out), "--draft"]) == 0
    assert (
        "DRAFT, not for submission. Relaxed guards: unreported-registered-result" in capsys.readouterr().out
    )
    assert cli.main(["check", "--out", str(out)]) == 0


# ---------------------------------------------------------------------------------------------
# Guards against incomplete results
# ---------------------------------------------------------------------------------------------


def test_missing_registered_arm_stops_and_a_draft_is_watermarked(world):
    content, _ = registered_test(world)
    content["panels"][0]["arms"].pop()
    expect("unreported-registered-result", world, content)

    out = world.root / "build/draft"
    record = build(world.spec(content), out, draft=True)
    assert record["status"] == "draft"
    assert [item["code"] for item in record["relaxed_guards"]] == ["unreported-registered-result"]
    for suffix in ("tsv", "md", "tex"):
        assert "DRAFT" in (out / f"tables/test_primary.{suffix}").read_text()


def test_unregistered_or_exchanged_test_results_stop_even_a_draft(world):
    content, responses = registered_test(world)
    first, second = content["panels"][0]["arms"]
    first["run"], second["run"] = second["run"], first["run"]  # results printed under the other arm
    expect("unregistered-arm", world, content, draft=True)

    first["run"], second["run"] = second["run"], first["run"]
    world.plan({"a": responses["a"]}, {})  # the plan was rewritten after scoring
    expect("run-integrity", world, content, draft=True)


def test_further_test_attempts_must_be_disclosed(world):
    content, responses = registered_test(world)
    repeat = world.score(responses["a"], split="test", arm="a", offset=1)
    expect("undisclosed-test-attempt", world, content)

    content["panels"][0]["disclosed_attempts"] = {repeat: "DEVIATIONS.md, synthetic repeat"}
    out = world.root / "build/out"
    record = build(world.spec(content), out)
    assert record["panels"]["test"]["other_test_attempts"] == {"a": [repeat]}
    assert (
        "1 further recorded test run(s) are not reported (DEVIATIONS.md, synthetic repeat)"
        in (out / "tables/test_primary.md").read_text()
    )

    content["panels"][0]["disclosed_attempts"]["eval-score-unknown"] = "no such run"
    expect("invalid-spec", world, content)


def test_incomplete_judgments_are_marked_in_every_format(world):
    content, _ = registered_test(world, judge_errors=True)
    out = world.root / "build/out"
    record = build(world.spec(content), out)

    cell = next(c for c in record["tables"]["test_primary"]["cells"] if c["column"] == "Correct (%)")
    assert cell["flags"] == ["incomplete"] and cell["text"].endswith("†")
    assert "incomplete measurement" in (out / "tables/test_primary.md").read_text()
    assert r"$^{\dagger}$" in (out / "tables/test_primary.tex").read_text()
    # Six families are fewer than the registered minimum of twenty.
    assert "Descriptive interval only" in (out / "tables/test_primary.md").read_text()


# ---------------------------------------------------------------------------------------------
# Guards against altered or mixed results
# ---------------------------------------------------------------------------------------------


def test_edited_or_aborted_runs_are_rejected(world):
    content, _ = registered_test(world)
    summary = world.root / "runs" / content["panels"][0]["arms"][0]["run"] / "summary.json"
    summary.write_text(summary.read_text().replace('"correct_count": ', '"correct_count": 1'))
    expect("run-integrity", world, content, draft=True)


def test_summary_must_follow_from_its_rows(world):
    """A summary that was changed before sealing has valid hashes but fails the replay."""
    content, _ = registered_test(world)
    run = world.root / "runs" / content["panels"][0]["arms"][0]["run"]
    summary = core.read(run / "summary.json")
    summary["correct"]["estimate"] = 0.99
    (run / "summary.json").write_text(json.dumps(summary))
    manifest = core.read(run / "manifest.json")
    manifest["outputs_sha256"]["summary.json"] = core.sha(run / "summary.json")
    (run / "manifest.json").write_text(json.dumps(manifest))
    expect("aggregate-mismatch", world, content, draft=True)


def test_development_runs_cannot_enter_a_test_table(world):
    content, _ = registered_test(world)
    content["panels"][0]["arms"][1]["run"] = world.score(world.generation("gen-dev"))
    expect("wrong-split", world, content, draft=True)


def test_uncommitted_scoring_is_a_soft_guard(world, monkeypatch):
    monkeypatch.setattr(
        core, "git", lambda *args: "c" * 40 if args[0] == "rev-parse" else " M eval/core.py"
    )
    content, _ = registered_test(world)
    monkeypatch.setattr(core, "git", lambda *args: "c" * 40 if args[0] == "rev-parse" else "")
    expect("dirty-tree", world, content)
    assert build(world.spec(content), world.root / "build/out", draft=True)["status"] == "draft"


def test_existing_output_is_never_replaced(world):
    content, _ = registered_test(world)
    (world.root / "build/out").mkdir()
    with pytest.raises(GuardError, match="output-exists"):
        build(world.spec(content), world.root / "build/out")


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda c: c.update(tables=[]), "invalid-spec"),  # an unknown key must not drop a table silently
        (lambda c: c["panels"][0].pop("plan"), "invalid-spec"),  # a test table needs its pinned plan
        (lambda c: c["panels"][0]["arms"][0].update(run="../outside"), "invalid-spec"),
        (lambda c: c["panels"][0]["arms"][0].update(run="eval-score-absent"), "missing-run"),
    ],
)
def test_spec_errors(world, change, code):
    content, _ = registered_test(world)
    change(content)
    expect(code, world, content, draft=True)


# ---------------------------------------------------------------------------------------------
# Retrieval tables
# ---------------------------------------------------------------------------------------------


def test_retrieval_table_requires_an_intact_freeze(world):
    expect("missing-freeze", world, {"retrieval": {}})
    world.freeze()
    table = world.root / "retrieval/dev_results.tsv"
    original = table.read_text()
    table.write_text(original.replace("bm25_page", "bm25_best"))
    expect("freeze-integrity", world, {"retrieval": {}})
    table.write_text(original)
    record = build(world.spec({"retrieval": {}}), world.root / "build/out")
    roles = [c for c in record["tables"]["p2_dev_retrieval"]["rows"]]
    assert (
        len(roles) >= 19
        and "frozen search" in (world.root / "build/out/tables/p2_dev_retrieval.md").read_text()
    )


def test_figure_text_addon_must_be_bound_and_separate(world):
    frozen = world.freeze()
    expect(
        "figure-text-unbound",
        world,
        {"retrieval": {"figure_text_run": world.figure_text(frozen, bound=False)}},
    )
    primary = "dense_page" if frozen["selected"] != "dense_page" else "late_page"
    merged = world.figure_text(frozen, methods=(primary,))
    expect("figure-text-merged", world, {"retrieval": {"figure_text_run": merged}})


def test_answers_from_another_search_are_flagged(world):
    world.freeze()
    responses = {arm: world.generation(f"gen-{arm}", frozen="f" * 64) for arm in ("a", "b")}
    world.plan(responses, {})
    arms = [entry(arm, world.score(path, split="test", arm=arm)) for arm, path in responses.items()]
    panel = {"id": "test", "split": "test", "title": "Locked test", "plan": PLAN, "arms": arms}
    expect("search-mismatch", world, {"retrieval": {}, "panels": [panel]})


def test_paired_trace_includes_both_sides_and_checks_chain(world):
    content = full_study(world)
    out = world.root / "build/out"
    result = build(world.spec(content), out)
    first, second = [a["run"] for a in content["panels"][1]["arms"]]
    chains = []
    for run in (first, second):
        chains.append(
            {
                r["question_id"]
                for r in core.rows(world.root / "runs" / run / "scores.jsonl")
                if r["answerable"]
            }
        )
    qid = min(chains[0] & chains[1])
    assert result["status"] == "verified"
    lines = "\n".join(trace(out, "test_paired", "skills", "Δ correct (pp)", qid))
    assert qid in lines and "deltas.jsonl" in lines
    (out / "evidence_chain.tsv").write_text("changed")
    with pytest.raises(GuardError, match="altered-output"):
        trace(out, "test_paired", "skills", "Δ correct (pp)", qid)


def test_trace_retrieval_per_question_and_subset(world):
    frozen = world.freeze(save_rankings=True)
    spec = world.spec({"retrieval": {}})
    folder = world.root / "build/out"
    build(spec, folder)
    args = (folder, "p2_dev_retrieval", "bm25_chunk", "Recall@10 figure (%)")
    summary = "\n".join(trace(*args))
    assert "questions: 4" in summary and "in subset 'figure'" in summary
    assert "source: retrieval/dev_results.tsv" in summary
    detail = "\n".join(trace(*args, "dev-0"))
    assert "target ranks" in detail and "page-" in detail and " image " in detail
    delta = "\n".join(trace(folder, "p2_dev_retrieval", "late_crop", "Δ Recall@10 (pp)", "dev-1"))
    assert "at ten" in delta
    with pytest.raises(GuardError, match="denominator"):
        trace(*args, "dev-1")
    (world.root / "runs" / frozen["run_id"] / "responses.jsonl").write_text("")
    with pytest.raises(GuardError, match="run-integrity"):
        trace(*args, "dev-0")
