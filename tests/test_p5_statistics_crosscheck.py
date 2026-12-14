"""Synthetic cross-probe of the independent statistics control against the evaluator's own functions.

Both implementations receive the same fictional rows. Nothing here reads a run, a question or an answer.
The evaluator is imported only for its pure functions and its two file writers, which write into the
temporary folder of the test. The module is skipped where the evaluator or PyYAML cannot be imported.

Agreement here shows that two separately written readings of P5 give the same numbers on these inputs.
It does not show that either reading is the right statistic.
"""

import json
import math
import sys
from pathlib import Path
from random import Random

import pytest

HERE = Path(__file__).resolve()
REPO = next(
    (p for p in HERE.parents if (p / "eval/stats.py").is_file() and (p / "protocols/P5.md").is_file()), None
)
if REPO is None:
    pytest.skip("the evaluator is not available next to this test", allow_module_level=True)
sys.path[:0] = [path for path in (str(HERE.parent), str(REPO)) if path not in sys.path]

yaml = pytest.importorskip("yaml")
stats = pytest.importorskip("eval.stats")
ab_skills = pytest.importorskip("eval.ab_skills")
score = pytest.importorskip("eval.score")
core = pytest.importorskip("eval.core")

import test_p5_statistics_check as fixtures

check = fixtures.check
ROUTE, FALLBACK = fixtures.ROUTE, fixtures.FALLBACK
F = fixtures.F


def same(reported, recomputed, *, partial=False, minimum=1):
    """The evaluator's values against the control's, with the control's own comparison."""
    deviations = []
    cells = check.walk("evaluator", reported, recomputed, deviations, partial=partial)
    assert deviations == []
    assert cells >= minimum
    return cells


def test_registered_constants_are_the_evaluators():
    assert (check.SEED, check.REPLICATES) == (core.SEED, core.CONFIG["bootstrap_replicates"])
    assert check.MINIMUM_FAMILIES == core.CONFIG["minimum_families"]
    assert float(check.MARGIN) == core.CONFIG["noninferiority_margin"]
    assert list(check.COLUMNS) == score.COLUMNS
    assert {key: fixtures.JUDGE[key] for key in fixtures.JUDGE} == {
        key: core.CONFIG[key] for key in fixtures.JUDGE
    }


@pytest.mark.parametrize("seed", range(12))
def test_family_bootstrap_matches(seed):
    draw = Random(seed)
    families = draw.choice((0, 1, 2, 3, 5, 19, 20, 21, 40, 75))
    values = draw.choice(((0, 1), (-1, 0, 1), (0.0, 0.5, 1.0), None))
    observations = []
    for number in range(families):
        for _ in range(draw.choice((1, 1, 1, 2, 3, 6))):
            value = round(draw.uniform(-300, 300), 3) if values is None else draw.choice(values)
            observations.append((f"fam-{number:02d}", value))
    draw.shuffle(observations)
    reported = stats.bootstrap(observations)
    recomputed = check.family_bootstrap((family, F(str(value))) for family, value in observations)
    same(reported, recomputed, minimum=8)
    if reported["ci95"]:
        for bound, exact in zip(reported["ci95"], recomputed["ci95"], strict=True):
            assert math.isclose(bound, exact, rel_tol=1e-12, abs_tol=1e-12)


def test_percentile_matches():
    draw = Random(3)
    for size in (1, 2, 3, 10, 101, 10000):
        ordered = sorted(draw.randrange(-50, 50) for _ in range(size))
        for p in (F(25, 1000), F(1, 2), F(95, 100), F(975, 1000)):
            assert math.isclose(
                stats.percentile(ordered, float(p)), check.quantile(ordered, p), abs_tol=1e-9
            )


@pytest.mark.parametrize(
    ("seed", "questions", "families"), [(1, 72, 24), (2, 15, 4), (3, 300, 60), (4, 40, 40)]
)
def test_run_summary_matches(seed, questions, families):
    rows = fixtures.fictional(seed, seed + 50, questions, families)
    reported = stats.summarize(rows)
    reported["route_sensitivity"] = stats.route_sensitivity(rows, ROUTE)
    recomputed = check.summarize(fixtures.typed(rows), ROUTE)
    same(reported, recomputed, partial=True, minimum=120)
    assert recomputed.keys() <= reported.keys()
    # The control leaves out only the counts that need the judgments themselves.
    assert reported.keys() - recomputed.keys() == {
        "criterion_counts",
        "atom_counts",
        "unassessed_atoms",
        "answers_without_decomposition",
        "unseen_citations",
        "unlinked_answer",
        "changed_decomposition",
    }
    assert check.row_findings(fixtures.typed(rows)) == ([], reported["changed_decomposition"])


@pytest.mark.parametrize(("seed", "questions", "families"), [(1, 72, 24), (2, 15, 4), (3, 300, 60)])
def test_paired_comparison_matches(seed, questions, families):
    baseline = fixtures.fictional(seed, seed + 50, questions, families)
    candidate = fixtures.fictional(seed, seed + 90, questions, families)
    Random(seed).shuffle(candidate)
    pairs = stats.pair_rows(baseline, candidate)
    reported = stats.comparison(pairs)
    reported["route_sensitivity"] = stats.paired_route_sensitivity(pairs, ROUTE)
    own_pairs = check.pair_rows(fixtures.typed(baseline), fixtures.typed(candidate))
    assert [x["question_id"] for x, _ in pairs] == [x["question_id"] for x, _ in own_pairs]
    same(reported, check.comparison(own_pairs, ROUTE), minimum=80)


def exact(ratings):
    return [
        dict(entry, preference=None if entry["preference"] is None else F(entry["preference"]))
        for entry in ratings
    ]


@pytest.mark.parametrize("families", [6, 24, 40])
@pytest.mark.parametrize("audited", [True, False])
def test_writing_summary_matches(tmp_path, families, audited):
    baseline, candidate, ratings = fixtures.writing_runs(tmp_path, families)
    ratings[1].update(preference=None, reason="judge_error/http_429", judge_group="no_judge")
    ratings[3].update(preference=None, reason="source_not_completed", equal_input_protocol=False)
    ratings[3].update(routing="unobservable", skill_correct=False, source_error_type="timeout")
    pairs = stats.pair_rows(baseline[1], candidate[1])
    own_pairs = check.pair_rows(fixtures.typed(baseline[1]), fixtures.typed(candidate[1]))
    reported = ab_skills.skill_summary(pairs, ratings, complete=audited)
    same(reported, check.skill_summary(own_pairs, exact(ratings), audited), minimum=150)
    answerable = [entry for entry in ratings if entry["answerable"]]
    same(
        stats.route_sensitivity(answerable, ROUTE, field="preference"),
        check.by_route(exact(answerable), ROUTE, "preference"),
        minimum=15,
    )


def test_noninferiority_cases_match():
    cases = {
        "met": (fixtures.writing_pairs(25), None, True),
        "few": (fixtures.writing_pairs(19), None, True),
        "flat": (fixtures.writing_pairs(25, improved=lambda i: False), None, True),
        "unaudited": (fixtures.writing_pairs(25), None, False),
        "short": (fixtures.writing_pairs(25), slice(0, -1), True),
        "lost": (
            fixtures.writing_pairs(25, improved=lambda i: False, worsened=lambda i: i < 6),
            None,
            True,
        ),
        "margin": (
            fixtures.writing_pairs(40, improved=lambda i: False, worsened=lambda i: i < 1),
            None,
            True,
        ),
    }
    results = {}
    for name, (pairs, cut, audited) in cases.items():
        ratings = fixtures.ratings_for(pairs)[cut or slice(None)]
        reported = ab_skills.noninferiority(
            pairs, [dict(entry, preference=1.0) for entry in ratings], complete=audited
        )
        same(reported, check.noninferiority(pairs, ratings, audited), minimum=12)
        results[name] = reported["result"]
    assert set(results.values()) == {"criterion_met", "criterion_not_met", "inconclusive"}


def written_score(runs, name, rows, audit=()):
    """A fictional run whose tables and summary come from the evaluator's own writers."""
    folder = runs / name
    folder.mkdir(parents=True)
    score.save_scores(folder, rows)
    core.write_rows(folder / "response_audit.jsonl", list(audit))
    summary = stats.summarize(rows)
    summary.update(
        generator="qwen4",
        route_sensitivity=stats.route_sensitivity(rows, ROUTE),
        response_audit_entries=len(audit),
        human_calibration="pending",
        complete_judgments=not audit and not summary["judge_errors"],
    )
    core.write(folder / "summary.json", summary)
    fixtures.seal(
        folder, "score", fixtures.score_parameters(**fixtures.SWITCHED, responses=f"runs/{name}/r.jsonl")
    )
    return folder, summary


def test_files_written_by_the_evaluator_are_read_back_in_agreement(tmp_path):
    runs = tmp_path / "runs"
    rows = {name: fixtures.fictional(5, seed, 120, 30) for name, seed in (("a", 61), ("b", 62))}
    folders = {name: written_score(runs, f"eval-score-{name}", rows[name]) for name in rows}
    for folder, summary in folders.values():
        assert (
            core.checked_run(folder, "score")["run_id"] == folder.name
        )  # The fictional seal is a valid one.
        for mode in (False, True):
            report = check.score_report(check.load_score(folder, tabular_only=mode), expect_questions=120)
            assert report["verdict"] == "agreement", report["deviations"]
            assert report["counts"]["strict"] == summary["strict_count"]
            assert report["counts"]["failed_only_by_decomposition"] == summary["changed_decomposition"]

    pairs = stats.pair_rows(rows["a"], rows["b"])
    summary = stats.comparison(pairs)
    summary["route_sensitivity"] = stats.paired_route_sensitivity(pairs, ROUTE)
    switch = fixtures.SWITCHED["judge_switch"]
    summary.update(
        arm_judge_switches={"baseline": switch, "candidate": switch}, human_calibration="pending"
    )
    summary["complete_judgments"] = all(entry["complete_judgments"] for _, entry in folders.values())
    members = [(folders[name][0], rows[name]) for name in ("a", "b")]
    compared = fixtures.write_compare(
        runs, "eval-compare-a", *members, summary=json.loads(core.canonical(summary))
    )
    report = check.check_compare(compared)
    assert report["verdict"] == "agreement", report["deviations"]
    assert report["counts"]["improved"] == summary["strict_delta"]["improved"]

    # The same summary one unit off in a count, or beyond the tolerance in a bound, is a deviation.
    fixtures.edit_json(compared / "summary.json", fixtures.set_path("strict_delta", "worsened", value=0))
    fixtures.reseal(compared)
    assert [text.split(":")[0] for text in check.check_compare(compared)["deviations"]] == [
        "summary.json.strict_delta.worsened"
    ]


def test_selection_record_reader_matches_the_yaml_library(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    folders, rows = fixtures.screening(runs)
    record = fixtures.recorded_selection(folders, rows)
    record.update(
        model_id="fictional-org/Model-2.5-A4B-it",
        harness="native",
        model_file_sha256="0" * 63 + "1",
        rule="highest pooled strict success on the development split; ties: fewer technical failures, "
        "then the fixed order qwen4, inkling2, lfm3",
        screen="runs/screen/20261213T101500Z/screen.json",
        git="1234567",
        note="Development measurement; judge-error upper bounds are sensitivity bounds, not confidence intervals.",
    )
    draw = Random(11)
    alphabet = "abcXYZ019 :;,-_/.#'\"@%&*!?()[]{}|>üß·"
    for number in range(300):
        text = "".join(draw.choice(alphabet) for _ in range(draw.randrange(0, 140))).strip()
        record[f"text{number}"] = draw.choice(
            (text, text[:6], "1.3.1", "yes", "0123", "1e5", "null", "~", "007")
        )
    record["numbers"] = {
        "values": [0.1 + 0.2, 1e-05, 1e16, -0.0, 3, -7, 1.0, 1 / 3, 123456789.123, 5e-324],
        "empty_list": [],
        "empty_map": {},
        "nothing": None,
        "flags": [True, False],
        "deep": {"a": {"b": {"c": ["x", "y: z", ""]}}},
        "entries": [{"id": "q1", "layers": ["content"], "more": {"n": 1}}, {"id": "q2", "layers": []}, "x"],
    }
    for name in check.CANDIDATES:  # The evaluator's own judge configuration, as the record carries it.
        record["candidates"][name]["config"] = {
            "questions": "benchmark/dev.jsonl",
            "pages": "corpus/pages.tsv",
            "judge": json.loads(
                json.dumps(core.CONFIG)
            ),  # One object per candidate, as read from each manifest.
            "judge_provider": ROUTE,
            "judge_fallback": FALLBACK,
            "max_calls": 3000,
        }
    path = tmp_path / "SELECTED.yaml"
    with path.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(record, handle, sort_keys=False, allow_unicode=True)
    read = check.BlockYaml.read(path)
    assert read == yaml.safe_load(path.read_text(encoding="utf-8")) == record
    assert json.dumps(read, sort_keys=True) == json.dumps(
        record, sort_keys=True
    )  # Types and signs as well.

    report = check.check_select(folders, path, None)
    assert report["verdict"] == "agreement", [entry["deviations"] for entry in report["items"]]
