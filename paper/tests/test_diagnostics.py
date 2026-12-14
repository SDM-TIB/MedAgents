"""Verify aggregate export boundaries without a private study, service or GPU."""

import json

import pytest

from eval import core
from paper import build, spec
from paper import diagnostics as audit
from paper.guards import GuardError


def pins():
    return {
        key: {"run": f"20260101T000000Z-{tag}-aaaaaaaaaa", "sha256": "a" * 64}
        for key, (tag, _) in audit.SOURCES.items()
    }


@pytest.mark.parametrize("kind", ["path", "wrong_kind", "digest", "omitted", "extra"])
def test_only_exact_manifest_bindings(kind):
    data = pins()
    audit.validate(data)
    if kind == "path":
        data["control"]["run"] = "../" + data["control"]["run"]
    elif kind == "wrong_kind":
        data["control"] = data["control_replay"]
    elif kind == "digest":
        data["labels"]["sha256"] = "z" * 64
    elif kind == "omitted":
        del data["plan"]
    else:
        data["other"] = data["control"]
    with pytest.raises(ValueError):
        audit.validate(data)


def test_synthetic_extension_pins_all_three_records_or_none():
    data = pins()
    audit.validate(data)
    for key in ("fixture_design", "fixture_measurement"):
        del data[key]
        with pytest.raises(ValueError, match="Incomplete diagnostic run set"):
            audit.validate(data)
    del data["fixture_replay"]
    audit.validate(data)


def test_diagnostics_cannot_attach_to_a_retrieval_only_spec(tmp_path):
    p = tmp_path / "example.json"
    core.write(p, {"schema": spec.SCHEMA, "retrieval": {}, "diagnostics": pins()})
    with pytest.raises(GuardError, match="require screen"):
        spec.load(p)


def test_discrepancies_remain_private():
    data = {
        "distinct_queries": 1,
        "repeated_queries": 1,
        "repeated_with_different_rankings": 1,
        "arms": {},
        "pairs": {
            "a__b": {"n": 1, "counts": {"order_changed": 1}, "differences": [{"question_id": "hidden-id"}]}
        },
    }
    public = audit.delivery(data)
    assert public["pairs"]["a__b"] == {"n": 1, "counts": {"order_changed": 1}}
    assert "hidden-id" not in json.dumps(public)


def test_completed_run_and_file_hashes_are_both_required(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    ref = pins()["control"]
    folder = tmp_path / "runs" / ref["run"]
    folder.mkdir(parents=True)
    artifact = folder / "summary.json"
    meta = folder / "manifest.json"
    core.write(artifact, {"count": 2})
    core.write(
        meta,
        {
            "run_id": ref["run"],
            "abort": None,
            "parameters": {"selection": False},
            "outputs_sha256": {"summary.json": core.sha(artifact)},
        },
    )
    with pytest.raises(ValueError, match="manifest changed"):
        audit.evidence("control", ref)
    ref["sha256"] = core.sha(meta)
    assert audit.evidence("control", ref)[1] == {"count": 2}
    artifact.write_text('{"count":3}')
    with pytest.raises(ValueError, match="Changed diagnostic"):
        audit.evidence("control", ref)


def test_public_copy_must_keep_the_registered_control_report(tmp_path):
    core.write(
        tmp_path / "provenance.json",
        {"status": "verified", "outputs_sha256": {"diagnostics.json": "a" * 64}},
    )
    with pytest.raises(GuardError, match="limitations"):
        build.check(tmp_path)


@pytest.mark.parametrize("phase", audit.PHASES)
def test_only_join_diagnostics_from_the_same_design(tmp_path, monkeypatch, phase):
    monkeypatch.setattr(core, "ROOT", tmp_path)
    name = "build/study/" + "a" * 64 + "/" + phase + "/design.json"
    design = tmp_path / name
    design.parent.mkdir(parents=True)
    core.write(design, {"version": 1})
    inputs = {name: core.sha(design)}
    reports = {
        key: ({"inputs_sha256": dict(inputs)}, {}) for key in audit.SOURCES if key.endswith("_" + phase)
    }
    audit.check_design(reports, phase)
    needle = reports["launch_" + phase][0]["inputs_sha256"]
    needle.clear()
    with pytest.raises(ValueError, match="Missing"):
        audit.check_design(reports, phase)
    needle[name] = "1" * 64
    with pytest.raises(ValueError, match="different designs"):
        audit.check_design(reports, phase)
    needle.update(inputs)
    design.write_text("{}")
    with pytest.raises(ValueError, match="Changed diagnostic design"):
        audit.check_design(reports, phase)
