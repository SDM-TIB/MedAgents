"""Private export tests. No production question or source image is needed."""

from datetime import date

import pytest

from paper import report

DATE = date(2026, 12, 14)


@pytest.fixture()
def environment(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report.build, "git_state", lambda: {"commit": "c" * 40, "dirty": False})
    monkeypatch.setattr(report.measurements, "load", lambda *_: {"example_sha256": "a" * 64})
    for module in (report.manuscript, report.technical):
        monkeypatch.setattr(module, "render", lambda data, as_of: as_of.isoformat())
    monkeypatch.setattr(report.review_guide, "render", lambda as_of: as_of.isoformat())
    return tmp_path / "build" / "release"


def test_new_report_has_exact_inputs_outputs_and_no_overwrite(environment):
    out = environment
    result = report.export(out, as_of=DATE)
    assert result["inputs_sha256"] == {"example_sha256": "a" * 64}
    assert sorted(result["outputs_sha256"]) == [
        "manuscript.tex",
        "review-guide.tex",
        "technical-report.tex",
    ]
    for path, digest in result["outputs_sha256"].items():
        assert report.sha(out / path) == digest
    with pytest.raises(ValueError, match="exists"):
        report.export(out, as_of=DATE)


def test_dirty_tree_and_unpaired_inputs_precede_export(environment, monkeypatch):
    out = environment
    with pytest.raises(ValueError, match="together"):
        report.export(out, as_of=DATE, dev_tables=out)
    with pytest.raises(ValueError, match="under build"):
        report.export(out.parent.parent / "outside", as_of=DATE)
    monkeypatch.setattr(report.build, "git_state", lambda: {"commit": "c" * 40, "dirty": True})
    with pytest.raises(ValueError, match="clean"):
        report.export(out, as_of=DATE)
    assert not out.exists()


def test_no_files_left_after_incomplete_build(environment, monkeypatch):
    def fail(*unused):
        raise RuntimeError("expected failure")

    monkeypatch.setattr(report, "compile_pdf", fail)
    with pytest.raises(RuntimeError, match="expected failure"):
        report.export(environment, as_of=DATE, pdf=True)
    assert not list(environment.parent.iterdir())
