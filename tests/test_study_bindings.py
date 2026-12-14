"""A local export must carry the matching checks and builder alongside measured tables."""

import json

import pytest

from infra import release_guard, study_release


@pytest.mark.parametrize("name", ["paper/spec.json", "paper/build.py", "paper/diagnostics.json"])
def test_check_builder_requires_every_member_of_the_recorded_edition(name):
    files = {
        path: path.encode() for path in ("paper/spec.json", "paper/build.py", "paper/diagnostics.json")
    }
    record = {
        "builder": {
            "code_sha256": {"paper/build.py": release_guard.sha(files["paper/build.py"])},
            "spec_sha256": release_guard.sha(files["paper/spec.json"]),
        },
        "outputs_sha256": {"diagnostics.json": release_guard.sha(files["paper/diagnostics.json"])},
    }
    files["paper/provenance.json"] = json.dumps(record).encode()
    study_release.check_builder(files)
    files[name] += b"changed"
    with pytest.raises(study_release.ExportError, match="differs"):
        study_release.check_builder(files)
    del files[name]
    with pytest.raises(study_release.ExportError, match="differs"):
        study_release.check_builder(files)


def test_diagnostics_present_but_unregistered():
    with pytest.raises(study_release.ExportError, match="builder"):
        study_release.check_builder({"paper/provenance.json": b"{}", "paper/diagnostics.json": b"{}"})
