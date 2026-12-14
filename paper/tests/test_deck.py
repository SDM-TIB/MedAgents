"""The private deck takes aggregates. These tests need no source deck or study files."""

from datetime import date

import pytest
from bs4 import BeautifulSoup

from eval import core
from infra.study_design import matrix
from paper import build, deck, figures, measurements
from paper.guards import GuardError
from retrieval import metrics, records


def invented_results():
    """Exercise all display branches, including empty cells, without clinical material."""
    a = {"count": 1, "denominator": 4, "rate": 0.25}
    boot = {"estimate": 0.25, "ci95": [-0.5, 0.75], "improved": 1, "worsened": 1, "families": 3}
    summary = {
        "n": 4,
        "correct_count": 1,
        "judge_error_questions": 1,
        "correct": {**boot, "ci95": [0.0, 0.5]},
        "correct_answerable": boot,
        "decision": a,
        "correct_abstention": a,
        "gap_answer": a,
        "unnecessary_abstention": a,
        "content_success": a,
    }
    skill = {
        "wins": 0,
        "ties": 0,
        "losses": 0,
        "coverage": 0.0,
        "noninferiority": {"delta": boot},
        "skill_correct": {"estimate": None},
    }
    comparison = {"correct_delta": boot, "skills": {"expert": skill, "patient": skill}}
    arms, pairs = matrix("test", "qwen4")
    models = list(matrix("screen")[0])
    candidate = {
        "n": 4,
        "strict_count": 1,
        "judge_error_questions": 1,
        "strict": 0.25,
        "errors": 2,
        "upper_bound": 0.5,
    }
    single = metrics.SINGLES[0]
    hybrid = "rrf+bm25_page+dense_chunk+late_image+late_caption"
    rows = [
        {
            "method": m,
            "reference": single,
            "stratum": s,
            "n": 4,
            "families": 3,
            "recall_1": "0.5",
            "recall_3": "0.6",
            "recall_10": "0.75",
            "complete_10": "0.5",
            "delta_10": "-0.012",
            "ci_low": "-0.25",
            "ci_high": "0.27",
        }
        for m in (*metrics.SINGLES, hybrid)
        for s in metrics.SLICES
    ]
    return {
        "split": {"test": {"formulations": 4, "primary_pairs": 1}},
        "retrieval": {"selected": hybrid, "rows": rows, "channels": hybrid.split("+")[1:]},
        "supplement": [
            {**r, "method": m}
            for r in rows[:3]
            for m in ("editor", "lettering", "frozen+editor", "frozen+lettering")
        ],
        "dev_screen": {},
        "selection": {
            "selected": models[0],
            "ranking": models,
            "ranking_invariant": False,
            "candidates": {m: candidate for m in models},
        },
        "test": {"arms": dict.fromkeys(arms, summary), "comparisons": dict.fromkeys(pairs, comparison)},
    }


def test_figures_use_labels_and_pair_counts(monkeypatch):
    monkeypatch.setattr(figures, "preparation", lambda _: [])
    slides = figures.slides(invented_results())
    assert len(slides) == 11
    soup = BeautifulSoup("".join(s.render(i, 11) for i, s in enumerate(slides, 1)), "html.parser")
    assert len(soup.select(".result")) == 11
    assert len(soup.select("tbody .r-key")) >= 3
    assert all(r.select_one("th[scope=row]") for r in soup.select("tbody tr"))
    assert all(c.get("data-label") for c in soup.select("td"))
    assert "−1,2" in soup.text and "Astra High" in soup.text
    assert "0 / 0 / 0" in soup.text and "−50,0 bis +75,0" in soup.text
    assert "None" not in soup.text


def test_preparation_does_not_infer_further_results(monkeypatch):
    monkeypatch.setattr(figures, "preparation", lambda _: [])
    slides = figures.slides({})
    assert len(slides) == 1 and "Grenzen" in slides[-1].source


def test_escape_input_and_handle_missing_values():
    markup = figures.table(["<col>", "<head>"], [("<script>", "&")])
    assert "<script>" not in markup and "&lt;head&gt;" in markup and "&amp;" in markup
    assert figures.interval(["", 1]) == figures.pct(None) == figures.DASH
    assert figures.pct(0) != figures.DASH
    assert figures.delta(-0.15) == "−15,0"
    assert figures.integer(1234) == "1.234"
    with pytest.raises(ValueError):
        figures.pct(1.05)
    with pytest.raises(ValueError):
        figures.number(float("nan"))
    with pytest.raises(ValueError):
        figures.table(["Label", "Value"], [("Empty",)])


def test_refuse_partial_performance_and_modified_sources(tmp_path):
    with pytest.raises(ValueError, match="together"):
        measurements.load(tables=tmp_path)
    f = tmp_path / "a"
    f.write_text("original")
    digest = core.sha(f)
    assert measurements.checked(tmp_path, "a", digest) == f
    (tmp_path / "link").symlink_to(f)
    with pytest.raises(ValueError, match="Changed source"):
        measurements.checked(tmp_path, "link", digest)
    f.write_text("different")
    with pytest.raises(ValueError, match="Changed source"):
        measurements.checked(tmp_path, "a", digest)


@pytest.mark.parametrize("with_run", [True, False])
def test_rebuilt_p2_only(monkeypatch, world, with_run):
    # This fixture has no licensed concept index or private edition.
    edition = world.root / "example-edition.json"
    core.write(edition, {"schema": "cardiocite-edition-1"})
    monkeypatch.setattr(measurements, "EDITION", edition)
    frozen = world.freeze(save_rankings=with_run)
    frozen.update(counts={"queries": 12}, index_sha256="7" * 64)
    del frozen["integrity_sha256"]
    frozen["integrity_sha256"] = records.stamp(frozen)
    (world.root / "retrieval/FROZEN.yaml").write_text(core.canonical(frozen))
    spec = world.spec({"retrieval": {}})
    folder = world.root / "tables"
    build.build(spec, folder)
    values = {
        "lock_sha256": core.sha(world.root / "benchmark/LOCK.sha256"),
        "index": {"queries": 12},
        "index_sha256": "7" * 64,
    }
    measurements.performance(values, folder, spec)
    assert values["retrieval"]["selected"] == frozen["selected"]
    assert len(values["retrieval"].get("paired", [])) == (15 if with_run else 0)
    assert len(list(figures.retrieval(values))) == 3
    assert "test" not in values
    with pytest.raises(ValueError, match="Unexpected retrieval index"):
        measurements.performance({**values, "index_sha256": "8" * 64}, folder, spec)
    (folder / "evidence_chain.tsv").unlink()
    with pytest.raises(ValueError, match="full, rebuilt"):
        measurements.performance(values, folder, spec)


def test_provenance_fields_cannot_disappear(world):
    world.freeze()
    spec = world.spec({"retrieval": {}})
    folder = world.root / "tables"
    build.build(spec, folder)
    path = folder / build.PROVENANCE
    data = core.read(path)
    del data["inputs_sha256"]
    path.write_text(core.canonical(data))
    with pytest.raises(GuardError, match="inputs_sha256"):
        build.check(folder, spec)


def test_source_and_outputs_are_immutable(monkeypatch, tmp_path):
    original = tmp_path / "original.html"
    dest = tmp_path / "copy.html"
    original.write_text("unregistered")
    opts = {"as_of": date(2026, 1, 1), "source": original}
    with pytest.raises(ValueError, match="Unrecognized"):
        deck.create(dest, **opts)
    monkeypatch.setattr(deck, "read", lambda _: {"slides": core.sha(original)})
    with pytest.raises(ValueError, match="new HTML"):
        deck.create(original, **opts)
    dest.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="new HTML"):
        deck.create(dest, **opts)
    assert original.read_text() == "unregistered"


def test_dev_concepts_are_bound_to_the_actual_frozen_search(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from paper import inputs, spec, tables

    monkeypatch.setattr(core, "ROOT", tmp_path)
    monkeypatch.setattr(figures, "preparation", lambda _: [])
    test = invented_results()
    values = {"retrieval": test["retrieval"], "split": {"dev": {"formulations": 6}}}
    selected = test["retrieval"]["selected"]
    entry = {"run": "search-concept-diagnostic-example"}
    path = tmp_path / "runs" / entry["run"]
    path.mkdir(parents=True)
    (tmp_path / "protocols").mkdir()
    side = tmp_path / "protocols/umls-dev.sha256"
    side.write_text("test edition")
    anchor = {
        group: {
            "n": "4",
            "families": "2",
            "recall_1": "0.5",
            "recall_3": "0.75",
            "recall_10": "0.75",
            "complete_10": "0.5",
            "mrr": "0.6",
            "delta_10": "0",
            "ci_low": "0",
            "ci_high": "0",
        }
        for group in metrics.SLICES
    }
    search = SimpleNamespace(
        frozen={"selected": selected, "inputs_sha256": {}},
        files={"retrieval/FROZEN.yaml": "f"},
        rows={(selected, group): row for group, row in anchor.items()},
    )
    rows = [
        dict(method=m, stratum=k, reference=selected, **r)
        for k, r in anchor.items()
        for m in ("frozen", "umls", "frozen+umls")
    ]
    (path / "scores.tsv").write_text(metrics.tsv(rows))
    records.write(
        path / "coverage.json",
        {
            group: {"questions": n, "with_mention": n, "with_cui": n, "with_posting": n - 1}
            for group, n in (("answerable", 4), ("gap", 2), ("all", 6))
        },
    )
    meta = {
        "phase": "concept-diagnostic",
        "run_id": entry["run"],
        "abort": None,
        "seed": 20261213,
        "parameters": {
            "phase": "dev",
            "selected": selected,
            "eligible_for_selection": False,
            "rrf_k": 60,
            "bootstrap": 10000,
        },
        "outputs_sha256": {f: core.sha(path / f) for f in ("scores.tsv", "coverage.json")},
        "inputs_sha256": {"source": {}, "frozen": "f", "protocol": core.sha(side)},
    }
    records.write(path / "manifest.json", meta)
    entry["sha256"] = core.sha(path / "manifest.json")
    values["concept_dev"] = measurements.concept_results(entry, search, values)
    spec_path = tmp_path / "registration.json"
    records.write(spec_path, {"schema": spec.SCHEMA, "retrieval": {"concept_dev": entry}})
    assert spec.load(spec_path).concept_dev == entry
    addon = inputs.load_concepts(entry, search, 6)
    rank, coverage = tables.concept_tables(addon)
    assert len(rank.rows) == 9 and len(coverage.rows) == 3
    assert rank.rows[0][1][4].sources[0].file == "scores.tsv"
    assert coverage.rows[0][1][1].sources[0].file == "coverage.json"
    assert coverage.rows[0][1][1].value == 6
    assert rank.rows[0][1][4].sources[0].run_id == entry["run"]
    with pytest.raises(ValueError, match="Inconsistent concept coverage"):
        inputs.load_concepts(entry, search, 5)
    slide = [slide for slide in figures.slides(values) if "UMLS" in slide.source]
    assert len(slide) == 1 and "Suche + UMLS" in slide[0].body
    assert "UMLS" not in next(figures.retrieval(values)).body
    search.files["retrieval/FROZEN.yaml"] = "unrelated"
    with pytest.raises(ValueError, match="different study"):
        measurements.concept_results(entry, search, values)
    search.files["retrieval/FROZEN.yaml"] = "f"
    anchor["figure"]["recall_10"] = "0.5"
    with pytest.raises(ValueError, match="Baseline differs"):
        measurements.concept_results(entry, search, values)


def example_checks():
    """Fictitious diagnostics. A missing rank category has zero occurrences."""
    controls = {"all": {"n": 48, "flag_agrees": 16}}
    for k in ("short", "joined", "split"):
        for expected in ("match", "conflict"):
            controls[k + "_" + expected] = {
                "accepted": 3 if expected == "match" else 2,
                "assessed": 8,
                "n": 8,
            }
    orders = {
        "n": 4,
        "answerable": 2,
        "stored_complete": 1,
        "live_complete": 1,
        "orders": {"identical": 3, "reordered": 1},
    }
    content = {
        "content": {
            "assessed": 1,
            "content_tasks": 2,
            "answerable": 2,
            "all_criteria_met": 1,
            "all_met_flag_false": 1,
            "flag_only_barrier": 0,
        }
    }
    arms = [
        model + "_" + stage for model in ("open", "astra") for stage in ("s0", "s1", "s2", "no_image", "s3")
    ]
    exact = {
        "any_page": 2,
        "all_pages": 2,
        "exact": 1,
        "extra": 1,
        "interval": {"n": 2, "estimate": 0.5, "ci95": [0.0, 1.0]},
    }
    return {
        "synthetic": {"controls": controls},
        "dev_alignment": {"top3": orders, "top10": orders},
        "test": {
            "delivery": {"pairs": {str(i): {"n": 4, "counts": {"identical": 4}} for i in range(6)}},
            "levels": dict.fromkeys(arms, content),
            "citations": {
                "arms": dict.fromkeys(arms, exact),
                "contrasts": {
                    "frontier_s3": {
                        "n": 2,
                        "estimate": 0,
                        "improved": 1,
                        "worsened": 1,
                        "ci95": [-0.5, 0.5],
                        "families": 2,
                    }
                },
            },
        },
    }


def test_figures_include_controls_before_ranking_and_keep_reference_measure_separate(monkeypatch):
    monkeypatch.setattr(figures, "preparation", lambda _: [])
    values = {**invented_results(), "diagnostics": example_checks()}
    slides = figures.slides(values)
    control = next(i for i, s in enumerate(slides) if s.tag.startswith("Methodenkontrolle"))
    screening = next(i for i, s in enumerate(slides) if s.source == "Auswahl · P3")
    assert control < screening
    assert "9 / 24" in slides[control].body and "6 / 24" in slides[control].body
    assert "16 / 48" in slides[control].body
    assert "24 von 24" in slides[control - 1].body
    references = [s for s in slides if s.source == "Seitenabgleich"]
    assert len(references) == 2 and "1 / 2" in references[1].body
    assert "−50,0 bis +50,0" in references[1].note
    assert "vor der ersten Testantwort" in references[1].note
    assert any("gemeldetem Sachfehler" in s.body and "umgewertet" in s.note for s in slides)
    selected = figures.MODELS[values["selection"]["selected"]].split("-")[0]
    assert "Exakt " + selected in references[0].body
    assert "Astra minus " + selected in references[1].body


def test_outcome_slide_uses_correctness_without_strict_or_evidence_pass():
    values = invented_results()
    slides = list(figures.outcome(values))
    assert "Korrektheit" in slides[0].title
    assert "Paarvergleich" in slides[1].title
    assert "Bildprüfung bestanden" not in slides[-1].body


def test_control_slide_rejects_missing_or_incomplete_tasks():
    checks = example_checks()
    checks["synthetic"]["controls"]["short_match"]["assessed"] = 7
    with pytest.raises(ValueError, match="Incomplete controls"):
        list(figures.controls(checks))
