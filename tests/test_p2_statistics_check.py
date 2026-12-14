"""Synthetic checks of the independent P2 statistics control.

No real run, question or ranking is read. The existing P2 implementation appears only in this test file,
where it produces reference artifacts for fictional rankings.
"""

import csv
import json
import shutil
import subprocess
import sys
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

from infra import p2_statistics_check as check
from retrieval.channels.fusion import Hit
from retrieval.corpus import Gold
from retrieval.metrics import evaluate_rankings
from retrieval.pipeline import _report, evaluate
from retrieval.tests.conftest import indexed, project  # noqa: F401

FAMILIES = tuple(f"family-{letter}" for letter in "abcdef")
SHAPES = (((), (2,)), ((0,), (1,)), ((0, 1), (1, 2)), ((0,), ()))  # Text and figure targets per question.
HOPS = (
    ({"evidence_statements_required": 2}, True),
    ({"hops": {"declared": 1}}, False),
    ({"hops_declared": 3}, True),
    ({}, None),
)


def entry(*ranks):
    found = [rank for rank in ranks if rank is not None]
    counts = {f"r{k}": sum(rank <= k for rank in found) for k in (1, 3, 10)}
    return {"gold": len(ranks), "ranks": list(ranks), "first": min(found, default=None), **counts}


def row(family, **strata):
    return {"family_id": family, "metrics": {name: entry(*ranks) for name, ranks in strata.items()}}


# Hand-calculated statistics


def test_question_measures_count_each_distinct_target_once():
    found = entry(1, None, 11, 3)
    assert [check.recall(found, k) for k in (1, 3, 10)] == [F(1, 4), F(1, 2), F(1, 2)]
    assert check.reciprocal(found) == 1 and check.complete(found) == 0
    assert check.reciprocal(entry(None, 4)) == F(1, 4) and check.reciprocal(entry(None)) == 0
    assert check.complete(entry(10, 2)) == 1 and check.complete(entry(11)) == 0


def test_summary_is_a_macro_average_with_separate_subgroups():
    rows = {
        "one": row("a", all=(1, None), text=(1,), figure=(None,)),
        "two": row("a", all=(4,), text=(4,)),
        "three": row("b", all=(2, 9, 10), text=(2, 9, 10)),
        "gap": row(None),
    }
    hops = {"one": True, "two": None, "three": False, "gap": None}
    result = check.summarize(rows, "all", hops)
    assert result == {
        "n": 3,
        "families": 2,
        "recall_1": F(1, 6),
        "recall_3": F(5, 18),
        "recall_10": F(5, 6),
        "mrr": F(7, 12),
        "complete_10": F(2, 3),
        "multi_page_n": 2,
        "multi_page_complete_10": F(1, 2),
        "multi_hop_n": 1,
        "multi_hop_complete_10": F(0),
    }
    assert check.summarize(rows, "figure", hops)["multi_page_complete_10"] is None
    assert check.summarize({"gap": row(None)}, "all", hops) is None
    assert "multi_hop_n" not in check.summarize(rows, "all", None)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ({"evidence_statements_required": 2, "hops": 1}, True),
        ({"evidence_statements_required": 1, "hops_declared": 4}, False),
        ({"hops": {"declared": 2}}, True),
        ({"hops_declared": 2}, True),
        ({"evidence_statements_required": "2"}, None),
        ({"hops": True}, None),
        ({}, None),
    ],
)
def test_first_available_hop_declaration_decides(question, expected):
    assert check.multihop(question) is expected


def test_bootstrap_resamples_whole_families_with_outward_percentiles():
    ours = {
        "q1": row("b", text=(1, None)),
        "q2": row("b", text=(None,)),
        "q3": row("a", text=(None, None, None)),
        "q4": row("c", text=(1,)),
        "q5": row("c", text=(1, 2, 3, None)),
        "q6": row("c", text=(None,)),
        "gap": row(None),
    }
    reference = {
        "q1": row("b", text=(None, None)),
        "q2": row("b", text=(None,)),
        "q3": row("a", text=(1, None, None)),
        "q4": row("c", text=(None,)),
        "q5": row("c", text=(1, 2, None, None)),
        "q6": row("c", text=(None,)),
        "gap": row(None),
    }
    result = check.compare(ours, reference, "text")
    assert result["delta_10"] == F(17, 72)
    groups = [[F(-1, 3)], [F(1, 2), F(0)], [F(1), F(1, 4), F(0)]]  # Sorted by family identifier.
    generator = Random(20261213)
    values = []
    for _ in range(10000):
        drawn = generator.choices(groups, k=3)
        values.append(sum(map(sum, drawn)) / sum(map(len, drawn)))
    values.sort()
    assert (result["ci_low"], result["ci_high"]) == (float(values[249]), float(values[9750]))
    assert result["adjusted_low"] == float(values[83])
    assert result["adjusted_low"] <= result["ci_low"] < result["delta_10"] < result["ci_high"]
    assert len(check.draws(3)) == 10000 and {len(pick) for pick in check.draws(3)} == {3}

    one_family = {key: value for key, value in ours.items() if value["family_id"] in ("c", None)}
    assert check.compare(one_family, reference, "text") == {
        "delta_10": F(5, 12),
        "ci_low": None,
        "ci_high": None,
        "adjusted_low": None,
    }
    constant = check.compare(ours, ours, "text")
    assert (constant["delta_10"], constant["ci_low"], constant["ci_high"]) == (0, 0, 0)
    assert check.compare(ours, reference, "figure")["delta_10"] is None


def hand_records(extra_family_gain):
    """Five channels carry signal. All other channels miss every target."""
    shape = {
        "q1": ("a", True, True),
        "q2": ("b", True, False),
        "q3": ("c", False, True),
        "q4": ("a", True, False),
    }
    if extra_family_gain:
        shape["q5"] = ("b", False, True)

    def rows(text_rank=None, figure_rank=None):
        result = {"gap": row(None)}
        for qid, (family, text, figure) in shape.items():
            ranks = [text_rank] * text + [figure_rank] * figure
            strata = {"text": (text_rank,)} if text else {}
            strata |= {"figure": (figure_rank,)} if figure else {}
            result[qid] = row(family, all=ranks, **strata)
        return result

    records = {method: rows() for method in check.SINGLES}
    records["bm25_page"] = rows(text_rank=1)
    records["bm25_en_page"] = rows(text_rank=1)
    records["dense_page"] = rows(text_rank=11)
    records["dense_crop"] = rows(figure_rank=2)
    records["late_crop"] = rows(figure_rank=2)
    records["rrf+bm25_page+dense_page"] = rows(text_rank=1)
    records["rrf+bm25_page+dense_crop"] = rows(text_rank=1, figure_rank=2)
    records["rrf+bm25_page+dense_crop+dense_page"] = rows(text_rank=1, figure_rank=2)
    return records


def test_selection_keeps_the_single_channel_unless_the_guarded_bound_is_positive():
    decision, table, contrasts, with_captions = check.replay(hand_records(False), None)
    assert decision["single"] == "bm25_page"  # Tie with the translated arm.
    assert decision["roles"] == {
        "lexical": "bm25_page",
        "semantic": "dense_page",  # Recall and coverage tie at zero. Reciprocal rank 1/11 decides.
        "text": "bm25_page",
        "visual": "dense_crop",  # Identical to late_crop. The name decides.
        "figure": "dense_crop",
    }
    assert decision["fusions"] == {
        "rrf+bm25_page+dense_page": ["bm25_page", "dense_page"],
        "rrf+bm25_page+dense_crop": ["bm25_page", "dense_crop"],
        "rrf+bm25_page+dense_crop+dense_page": ["bm25_page", "dense_crop", "dense_page"],
    }
    assert with_captions == "bm25_page"
    single = table["bm25_page", "all"]
    assert (single["recall_10"], single["complete_10"], single["mrr"]) == (F(5, 8), F(1, 2), F(3, 4))
    assert (single["n"], single["families"], single["multi_page_n"]) == (4, 3, 1)
    assert table["dense_page", "text"]["mrr"] == F(1, 11) and table["dense_page", "text"]["recall_10"] == 0
    assert ("dense_page", "figure") in table and ("bm25_page", "figure") in table
    fused = table["rrf+bm25_page+dense_crop", "all"]
    # Family b gains nothing. One draw in 27 holds only b, which exceeds both lower percentiles.
    assert fused["delta_10"] == F(3, 8) and (fused["ci_low"], fused["adjusted_low"]) == (0, 0)
    assert fused["ci_high"] == 1
    assert decision["eligible"] == [] and decision["selected"] == "bm25_page"
    assert decision["channels"] == ["bm25_page"]
    assert len(contrasts) == 15
    assert contrasts["dense_crop", "dense_image", "figure"]["delta_10"] == 1
    assert contrasts["bm25_en_page", "bm25_page", "text"] == {
        "n": 3,
        "families": 2,
        "delta_10": 0,
        "ci_low": 0,
        "ci_high": 0,
    }


def test_selection_promotes_a_fusion_that_gains_in_every_family():
    decision, table, _, _ = check.replay(hand_records(True), None)
    fused = table["rrf+bm25_page+dense_crop", "all"]
    assert fused["delta_10"] == F(1, 2) and fused["adjusted_low"] > 0
    assert decision["single"] == "bm25_page"
    assert decision["eligible"] == ["rrf+bm25_page+dense_crop", "rrf+bm25_page+dense_crop+dense_page"]
    assert decision["selected"] == "rrf+bm25_page+dense_crop"  # Equal results. The name decides.
    assert decision["channels"] == ["bm25_page", "dense_crop"]


def test_missing_roles_and_repeated_parts_remove_fusions():
    records = {method: {"q": row("a", all=(None,), figure=(None,))} for method in check.SINGLES}
    decision, _, contrasts, _ = check.replay(records, None)
    assert decision["roles"]["lexical"] is None and decision["roles"]["text"] is None
    assert decision["roles"]["visual"] == "dense_crop" and decision["roles"]["figure"] == "bm25_caption"
    assert decision["fusions"] == {} and decision["selected"] == decision["single"] == "bm25_caption"
    assert contrasts["bm25_chunk", "bm25_page", "text"] == {
        "n": 0,
        "families": 0,
        "delta_10": None,
        "ci_low": None,
        "ci_high": None,
    }

    # The whole-page image wins the text/table and the graphical role. Their fusion has one part only.
    records = {
        method: {"q": row("a", all=(None, None), text=(None,), figure=(None,))} for method in check.SINGLES
    }
    records["dense_image"] = {"q": row("a", all=(1, 2), text=(1,), figure=(2,))}
    decision, _, _, with_captions = check.replay(records, None)
    assert decision["roles"] == {
        "lexical": "bm25_chunk",
        "semantic": "dense_chunk",
        "text": "dense_image",
        "visual": "dense_image",
        "figure": "dense_image",
    }
    assert list(decision["fusions"]) == [
        "rrf+bm25_chunk+dense_chunk",
        "rrf+bm25_chunk+dense_chunk+dense_image",
    ]
    assert with_captions == "dense_image" and decision["eligible"] == []


def test_cells_use_twelve_significant_digits_and_blank_for_undefined():
    assert check.same("0.333333333333", F(1, 3)) and not check.same("0.33333333", F(1, 3))
    assert check.same("", None) and not check.same("0", None) and not check.same("", F(0))
    assert check.same("3", 3) and not check.same("3.0", 3) and not check.same(None, None)
    assert check.same("bm25_page", "bm25_page") and not check.same("text", F(1))


# Reference artifacts from the existing implementation on fictional rankings


def digest(text):
    return sha256(text.encode()).hexdigest()


def scenario(seed, promote):
    generator = Random(seed)
    pool = {family: [digest(f"{family}/{i}") for i in range(12)] for family in FAMILIES}
    images = sorted(sha for group in pool.values() for sha in group)
    gold, questions = {}, []
    for family in FAMILIES:
        for number, (text, figure) in enumerate(SHAPES):
            picks = generator.sample(pool[family], 3)
            text, figure = {picks[i] for i in text}, {picks[i] for i in figure}
            if promote:
                text, figure = {picks[0]}, {picks[1]}
            qid, targets = f"{family}-q{number}", sorted(text | figure)
            gold[qid] = Gold(
                family, frozenset(targets), frozenset(text), frozenset(figure), HOPS[number][1]
            )
            regions = [
                {"page_id": "page-" + sha[:8], "image_sha256": sha} for sha in [*targets, targets[0]]
            ]
            common = {"question_id": qid, "question": "synthetic", "family_id": family, "split": "dev"}
            questions.append({**common, "answerable": True, "evidence": regions, **HOPS[number][0]})
    for qid, family in (("gap-1", None), ("gap-2", "blocked")):
        gold[qid] = Gold(family, frozenset(), frozenset(), frozenset(), None)
        questions.append({"question_id": qid, "family_id": family, "answerable": False, "evidence": []})
    rankings = {}
    for position, method in enumerate(check.SINGLES):
        keep = 0.05 if method == "bm25_caption" else 0.4 if method.startswith("bm25") else 1.0
        skill = 2.0 if promote else 0.3 + 0.04 * position
        graphical = method.endswith(("_crop", "_image", "_caption"))
        for qid, target in gold.items():
            favoured = target.figure if graphical else target.text
            # With promotion every channel leaves its other targets just outside the top ten.
            near = target.all - favoured if promote else ()
            scores = {
                sha: 0.8 if sha in near else round(generator.random() + skill * (sha in favoured), 2)
                for sha in images
                if generator.random() < keep
            }
            order = sorted(scores, key=lambda sha: (-scores[sha], sha))
            rankings.setdefault(method, {})[qid] = [
                Hit("page-" + sha[:8], sha, scores[sha]) for sha in order
            ]
    rankings["bm25_en_page"] = rankings["bm25_page"]  # Unchanged translated arm.
    return rankings, gold, questions


def seal(folder, dev=None):
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.setdefault("phase", "evaluate")
    manifest.setdefault("run_id", folder.name)
    manifest.setdefault("abort", None)
    manifest.setdefault("commit", "synthetic")
    manifest.setdefault("seed", 20261213)
    manifest.setdefault("parameters", {"bootstrap": 10000, "rrf_k": 60, "methods": list(check.SINGLES)})
    manifest["outputs_sha256"] = {name: check.digest(folder / name) for name in check.FILES}
    if dev is not None:
        manifest["inputs_sha256"] = {"source": {"files": {"benchmark/dev.jsonl": check.digest(dev)}}}
    path.write_text(json.dumps(manifest))


def build(root, seed, promote=False):
    rankings, gold, questions = scenario(seed, promote)
    folder = root / "runs" / f"search-evaluate-20261214T000000Z-{seed:08x}"
    dev = root / "benchmark" / "dev.jsonl"
    folder.mkdir(parents=True)
    dev.parent.mkdir()
    dev.write_text("".join(json.dumps(question) + "\n" for question in questions))
    lines = []
    decision, aggregates, contrasts = evaluate_rankings(
        rankings, gold, lambda r: lines.append(json.dumps(r))
    )
    (folder / "responses.jsonl").write_text("".join(line + "\n" for line in lines))
    (folder / "decision.json").write_text(json.dumps(decision))
    (folder / "paired.tsv").write_text(_report(contrasts, {"bm25_en_page"}))
    (folder / "scores.tsv").write_text(_report(aggregates, {"bm25_en_page"}, {}))
    seal(folder, dev)
    return folder, dev, decision


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    root = tmp_path_factory.mktemp("p2-check")
    build(root, 1)
    return root


@pytest.fixture
def work(baseline, tmp_path):
    root = shutil.copytree(baseline, tmp_path / "work")
    return next((root / "runs").iterdir()), root / "benchmark" / "dev.jsonl"


def edit_records(folder, change):
    path = folder / "responses.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = change(rows) or rows
    path.write_text("".join(json.dumps(record) + "\n" for record in rows))


def edit_table(folder, name, change):
    path = folder / name
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    fields = list(rows[0])
    rows = change(rows) or rows
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(("seed", "promote"), [(1, False), (2, False), (3, False), (4, True), (5, True)])
def test_agrees_with_existing_implementation(tmp_path, seed, promote):
    folder, dev, decision = build(tmp_path, seed, promote)
    report = check.check(folder, dev)
    assert report["verdict"] == "agreement" and report["deviations"] == []
    assert report["decision"] == decision
    assert decision["selected"].startswith("rrf+") is promote and bool(decision["eligible"]) is promote
    assert report["counts"]["questions"] == 26 and report["counts"]["answerable"] == 24
    assert report["counts"]["all_families"] == 6
    assert report["checked"]["scores_cells"] == len(report["table"]) * 16
    assert report["checked"]["paired_cells"] == 15 * 5
    json.dumps(report)

    without = check.check(folder)
    assert without["verdict"] == "agreement" and "dev.jsonl was not supplied" in without["notes"][0]
    assert without["checked"]["scores_cells"] == len(report["table"]) * 14
    assert "multi_hop_n" not in without["table"][0]


def test_agrees_with_a_run_of_the_synthetic_pipeline(project, indexed):  # noqa: F811
    evaluation = evaluate(indexed, project)
    report = check.check(evaluation, project / "benchmark" / "dev.jsonl")
    assert report["verdict"] == "agreement", report["deviations"]
    assert report["decision"] == json.loads((evaluation / "decision.json").read_text())
    assert report["counts"]["questions"] == 4 and report["counts"]["all_families"] == 2
    assert report["checked"]["fused_records"] == 4 * len(report["decision"]["fusions"]) > 0


# Rejections of inconsistent input


def move_target_out_of_the_top_ten(rows):
    for record in rows:
        ranks = record["metrics"].get("all", {}).get("ranks")
        if record["method"] == "dense_page" and ranks and len(ranks) == 1 and ranks[0] <= 10:
            record["metrics"] = {name: entry(11) for name in record["metrics"]}
            return
    raise AssertionError("No suitable synthetic record")


def swap_first_hits(rows):
    record = next(r for r in rows if len(r["hits"]) > 1 and r["hits"][0]["score"] > r["hits"][1]["score"])
    record["hits"][:2] = reversed(record["hits"][:2])


def raise_fused_score(rows):
    record = next(r for r in rows if r["method"].startswith("rrf+") and r["hits"])
    for hit in record["hits"]:
        hit["score"] *= 1.5


def change(field, value, method="dense_chunk"):
    def apply(rows):
        next(r for r in rows if r["method"] == method and r["metrics"])[field] = value

    return apply


def change_count(rows):
    next(r for r in rows if r["metrics"] and r["metrics"]["all"]["r10"])["metrics"]["all"]["r10"] -= 1


def rename_method(rows):
    name = next(r["method"] for r in rows if r["method"].startswith("rrf+"))
    for record in rows:
        if record["method"] == name:
            record["method"] = "rrf+bm25_page+tuned"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda rows: rows + rows[:1], "repeated record"),
        (lambda rows: rows[1:], "coverage differs"),
        (lambda rows: rows[:-1], "not paired"),
        (lambda rows: [r for r in rows if r["method"] != "late_crop"], "single channel is missing"),
        (swap_first_hits, "strict ranking"),
        (change_count, "stored counts differ"),
        (move_target_out_of_the_top_ten, "contradicts the top ten"),
        (change("family_id", "family-z"), "family differs"),
        (change("n_ranked", 3), "ranking length"),
        (change("metrics", {}), "answerability differs"),
        (change("hits", None), "malformed record"),
        (raise_fused_score, "fused score contradicts"),
        (rename_method, "Unexpected method"),
    ],
)
def test_inconsistent_records_are_rejected(work, mutation, message):
    folder, dev = work
    edit_records(folder, mutation)
    with pytest.raises(check.Rejected, match="was changed"):
        check.check(folder, dev)
    seal(folder)
    with pytest.raises(check.Rejected, match=message):
        check.check(folder, dev)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("abort", "ValueError", "finished"),
        ("phase", "freeze", "finished"),
        ("run_id", "search-evaluate-other", "identity"),
        ("seed", 1, "differ from P2"),
        ("parameters", {"bootstrap": 1000, "rrf_k": 60, "methods": list(check.SINGLES)}, "differ from P2"),
        ("parameters", {"bootstrap": 10000, "rrf_k": 60, "methods": ["bm25_page"]}, "Channel list"),
    ],
)
def test_unfinished_or_foreign_runs_are_rejected(work, field, value, message):
    folder, dev = work
    manifest = json.loads((folder / "manifest.json").read_text())
    (folder / "manifest.json").write_text(json.dumps({**manifest, field: value}))
    with pytest.raises(check.Rejected, match=message):
        check.check(folder, dev)


def test_only_the_bound_development_file_is_read(work):
    folder, dev = work
    holdout = dev.with_name("test.jsonl")
    with pytest.raises(check.Rejected, match="Only the locked development file"):
        check.check(folder, holdout)  # Refused by name. The path does not exist and is never opened.
    original = dev.read_text()
    dev.write_text(original + "\n")
    with pytest.raises(check.Rejected, match="not the file bound"):
        check.check(folder, dev)
    questions = [json.loads(line) for line in original.splitlines()]
    for position, changes, message in [
        (0, {"split": "test"}, "Non-development"),
        (0, {"answerable": False}, "Unclear answerability"),
        (1, {"question_id": questions[0]["question_id"]}, "duplicated"),
        (0, {"question_id": "another"}, "not in dev.jsonl"),
        (2, {"evidence": questions[2]["evidence"][:1]}, "target images differ"),
        (0, {"evidence": None}, "Unclear answerability"),
    ]:
        changed = [dict(q, **changes) if i == position else q for i, q in enumerate(questions)]
        dev.write_text("".join(json.dumps(question) + "\n" for question in changed))
        seal(folder, dev)
        with pytest.raises(check.Rejected, match=message):
            check.check(folder, dev)
    dev.write_text(original + json.dumps({**questions[-1], "question_id": "gap-3"}) + "\n")
    seal(folder, dev)
    with pytest.raises(check.Rejected, match="coverage differs"):
        check.check(folder, dev)


def test_empty_first_hop_field_is_noted(work):
    folder, dev = work
    questions = [json.loads(line) for line in dev.read_text().splitlines()]
    assert "hops_declared" in questions[2]
    questions[2] = {"evidence_statements_required": None, **questions[2]}
    dev.write_text("".join(json.dumps(question) + "\n" for question in questions))
    seal(folder, dev)
    report = check.check(folder, dev)
    assert report["verdict"] == "agreement"
    assert report["notes"] == ["1 questions have an empty first hop field. The next declaration is used."]


# Deviations of reported statistics from the recomputation


def set_cell(method, stratum, column, value):
    def apply(rows):
        next(r for r in rows if r["method"] == method and r["stratum"] == stratum)[column] = value

    return apply


@pytest.mark.parametrize(
    ("name", "mutation", "message"),
    [
        (
            "scores.tsv",
            set_cell("dense_page", "all", "recall_10", "0.5"),
            "scores.tsv dense_page/all recall_10",
        ),
        ("scores.tsv", set_cell("late_crop", "figure", "mrr", ""), "scores.tsv late_crop/figure mrr"),
        ("scores.tsv", set_cell("bm25_page", "text", "ci_low", "-0.9"), "scores.tsv bm25_page/text ci_low"),
        (
            "scores.tsv",
            set_cell("dense_image", "all", "adjusted_low", "0.1"),
            "dense_image/all adjusted_low",
        ),
        ("scores.tsv", set_cell("late_page", "all", "multi_hop_n", "0"), "late_page/all multi_hop_n"),
        ("scores.tsv", set_cell("bm25_chunk", "all", "reference", "late_page"), "bm25_chunk/all reference"),
        (
            "scores.tsv",
            set_cell("bm25_en_chunk", "all", "identity_control_for", "bm25_chunk"),
            "no identity",
        ),
        ("scores.tsv", lambda rows: rows[:-1], "is missing"),
        ("paired.tsv", set_cell("dense_crop", "figure", "ci_high", "0.75"), "paired.tsv dense_crop/"),
        ("paired.tsv", set_cell("bm25_chunk", "text", "stratum", "all"), "paired.tsv: row bm25_chunk/"),
        (
            "paired.tsv",
            set_cell("late_image", "text", "families", "7"),
            "late_image/late_page/text families",
        ),
    ],
)
def test_changed_tables_are_reported_as_deviations(work, name, mutation, message):
    folder, dev = work
    edit_table(folder, name, mutation)
    seal(folder)
    report = check.check(folder, dev)
    assert report["verdict"] == "deviations"
    assert any(message in text for text in report["deviations"]), report["deviations"]
    assert report["decision"] == json.loads((folder / "decision.json").read_text())


def test_changed_decision_and_untraceable_rank_are_reported(work):
    folder, dev = work
    decision = json.loads((folder / "decision.json").read_text())
    changed = {**decision, "selected": "late_page", "channels": ["late_page"], "eligible": ["late_page"]}
    (folder / "decision.json").write_text(json.dumps(changed))
    seal(folder)
    report = check.check(folder, dev)
    assert [text.split(":")[0] for text in report["deviations"]] == [
        "decision.json channels",
        "decision.json eligible",
        "decision.json selected",
    ]
    assert report["decision"] == decision
    # Without dev.jsonl a moved evidence rank cannot be tied to the top ten. The tables still expose it.
    (folder / "decision.json").write_text(json.dumps(decision))
    edit_records(folder, move_target_out_of_the_top_ten)
    seal(folder)
    report = check.check(folder)
    assert report["verdict"] == "deviations"
    assert any(text.startswith("scores.tsv dense_page/all recall_10") for text in report["deviations"])


def test_command_line_uses_relative_paths_and_exit_codes(work):
    folder, dev = work
    root = dev.parents[1]
    script = Path(check.__file__).resolve()

    def call(*arguments):
        command = [sys.executable, str(script), str(folder.relative_to(root)), *arguments]
        return subprocess.run(command, check=False, cwd=root, capture_output=True, text=True, timeout=120)

    agreed = call("--dev", "benchmark/dev.jsonl")
    assert agreed.returncode == 0 and "Verdict: AGREEMENT (0 deviations)" in agreed.stdout
    assert "Not verifiable: 8" in agreed.stdout and agreed.stderr == ""
    assert json.loads(call("--dev", "benchmark/dev.jsonl", "--json").stdout)["verdict"] == "agreement"
    refused = call("--dev", "benchmark/test.jsonl")
    assert refused.returncode == 2 and refused.stdout == ""
    assert refused.stderr.startswith("REJECTED: Only the locked development file")
    edit_table(folder, "scores.tsv", set_cell("dense_page", "all", "mrr", "1"))
    seal(folder)
    deviating = call()
    assert deviating.returncode == 1 and "Verdict: DEVIATIONS (1 deviations)" in deviating.stdout
    assert "scores.tsv dense_page/all mrr: reported '1'" in deviating.stdout
