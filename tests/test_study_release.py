"""The study export is exercised on a fabricated repository only. No study file is opened."""

from __future__ import annotations

import json
import os
import subprocess
import zipfile

import pytest
from test_release_guard import full, put, seal  # noqa: F401  (full is the synthetic guard fixture)

from infra import release_guard as guard
from infra import study_release as sr

MARKER = b"withheld synthetic bytes"
BENCHMARK = "benchmark payload, clearance pending"
IDENTITY = {
    f"GIT_{role}_{key}": value
    for role in ("AUTHOR", "COMMITTER")
    for key, value in (
        ("NAME", "Synthetic"),
        ("EMAIL", "synthetic@example.invalid"),
        ("DATE", "2000-01-01T00:00:00Z"),
    )
}


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), *args], env={**os.environ, **IDENTITY}, text=True
    ).strip()


def commit(root):
    """Record the working tree with plumbing only, so no hook or user setting takes part."""
    git(root, "add", "-A", ".")
    git(root, "update-ref", "HEAD", git(root, "commit-tree", git(root, "write-tree"), "-m", "synthetic"))


def stopped(match):
    return pytest.raises(sr.ExportError, match=match)


@pytest.fixture
def study(full, monkeypatch):  # noqa: F811
    """A committed synthetic checkout that holds every required file and each kind of withheld path."""
    root = full
    monkeypatch.setattr(guard, "ROOT", root)
    put(root, ".gitignore", b"/build/\n")
    put(root, "agent/harness/setup.sh", b"#!/bin/sh\nexit 0\n")
    (root / "agent/harness/setup.sh").chmod(0o755)
    for path in sr.REQUIRED - sr.LOCKS - {"paper/provenance.json"}:
        if not (root / path).exists():
            put(root, path, f"Synthetic placeholder for {path}\n".encode())
    for path in sr.LOCKS:
        if not (root / path).exists():
            seal(root, path, {"README.md"})

    table = b"Arm\tValue\nsynthetic\tnot a measurement\n"
    outputs = {f"tables/dev_primary.{kind}": table + kind.encode() for kind in ("tsv", "md", "tex")}
    outputs["evidence_chain.tsv"] = b"run_id\tquestion_id\n"
    for path, raw in outputs.items():
        put(root, "paper/" + path, raw)
    put(
        root,
        "paper/provenance.json",
        {
            "status": "verified",
            "outputs_sha256": {path: guard.sha(raw) for path, raw in outputs.items()},
            "tables": {"dev_primary": {"files": {k: f"tables/dev_primary.{k}" for k in ("tsv", "md")}}},
        },
    )
    for path in (*guard.WITHHELD, "evaluation/brink/tool.jar", "Experiment-Log.md"):
        put(root, path, MARKER + path.encode())
    git(root, "init", "-q")
    commit(root)
    return root


@pytest.mark.parametrize(
    ("path", "verdict"),
    [
        ("infra/study_release.py", sr.SHIP),
        ("agent/harness/adapters/base.py", sr.SHIP),
        ("agent/.agents/skills/writing-for-patients/SKILL.md", sr.SHIP),
        ("eval/clinician_form/README.md", sr.SHIP),
        ("protocols/P1-native.sha256", sr.SHIP),
        ("paper/tables/test_primary.tsv", sr.SHIP),
        ("corpus/sample_oa/abstract.png", sr.SHIP),
        ("benchmark/test.jsonl", BENCHMARK),
        ("benchmark/evidence.tsv", BENCHMARK),
        ("paper/tables/test_primary.tex", "LaTeX table, belongs to the manuscript"),
        ("paper/evidence_chain.tsv", "evidence chain, separate rights decision"),
        ("evaluation/brink/data/AgentKG/facts.tsv", "upstream BRINK material, outside the study software"),
        ("Experiment-Log.md", "working log, individual review pending"),
        ("benchmark/Test.jsonl", None),
        ("benchmark/copy/test.jsonl", None),
        ("retrieval/results.tsv", None),
        ("agent/models/extra.yaml", None),
        ("agent/.agents/skills/other/SKILL.md", None),
        ("runs/example/manifest.json", None),
        ("infra/notes.txt", None),
        ("infra/.hidden/tool.py", None),
        ("docs/draft.v2.md", None),
        ("corpus/sample_oa/other.png", None),
        (".env", None),
        ("manifest.sha256", None),
    ],
)
def test_every_path_has_one_decision(path, verdict):
    assert sr.decision(path) == verdict


def test_named_and_required_files_are_publishable_paths():
    for path in sr.SHIPPED_BY_NAME | sr.REQUIRED:
        assert sr.decision(path) == sr.SHIP and guard.path_issue(path, "full") is None
    assert {guard.IMAGE, guard.RECORD, guard.RIGHTS, guard.INVENTORY, *guard.CATALOG} <= sr.SHIPPED_BY_NAME
    assert {guard.LOCK, guard.FROZEN, guard.SELECTED, "retrieval/dev_results.tsv"} <= sr.REQUIRED
    assert {f"protocols/P{n}.sha256" for n in range(1, 6)} <= sr.REQUIRED


def test_export_is_sealed_reproducible_and_passes_the_guard(study, capsys):
    first, record = sr.build(study / "build/a")
    second, repeat = sr.build(study / "build/b")
    assert record == repeat and record["commit"] == git(study, "rev-parse", "HEAD")
    assert (first / "CardioCite-Study.zip").read_bytes() == (second / "CardioCite-Study.zip").read_bytes()
    assert not record["checks"]["blocked"] and not record["checks"]["pending"]
    assert record["withheld"][BENCHMARK] == 4 and sum(record["withheld"].values()) == 8
    assert record["tables"] == {
        "verified": ["tables/dev_primary.md", "tables/dev_primary.tsv"],
        "absent": ["evidence_chain.tsv", "tables/dev_primary.tex"],
    }

    root = first / sr.NAME
    names = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert sr.REQUIRED | {guard.MANIFEST, ".gitignore"} <= names
    assert all(sr.decision(name) == sr.SHIP for name in names - {guard.MANIFEST})
    listed = guard.hashes((root / guard.MANIFEST).read_bytes())
    assert listed == {name: guard.sha((root / name).read_bytes()) for name in names - {guard.MANIFEST}}
    assert not any(MARKER in (root / name).read_bytes() for name in names)
    assert os.access(root / "agent/harness/setup.sh", os.X_OK)

    with zipfile.ZipFile(first / "CardioCite-Study.zip") as packed:
        assert {name.removeprefix(sr.NAME + "/") for name in packed.namelist()} == names
        modes = {info.filename: info.external_attr >> 16 for info in packed.infolist()}
        assert modes.pop(sr.NAME + "/agent/harness/setup.sh") == 0o100755
        assert set(modes.values()) == {0o100644}
    digest, _, name = (first / "archive.sha256").read_text().strip().partition("  ")
    assert digest == guard.sha((first / name).read_bytes()) == record["archive_sha256"]
    assert json.loads((first / "checks.json").read_text())["manifest_sha256"] == record["manifest_sha256"]

    # A recipient can repeat the public check on the unpacked export alone.
    assert guard.main(["--candidate", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    with pytest.raises(FileExistsError):
        sr.build(first)


def test_withheld_files_are_never_opened(study, monkeypatch):
    _, entries = sr.snapshot()
    private = {oid for path, (_, oid) in entries.items() if sr.decision(path) != sr.SHIP}
    assert len(private) == 8
    read_blob, read_file = guard.git, guard.regular_file

    def watched_git(*args):
        assert args[0] != "cat-file" or args[-1] not in private
        return read_blob(*args)

    def watched_file(root, name):
        assert sr.decision(name) == sr.SHIP or name == guard.MANIFEST
        return read_file(root, name)

    monkeypatch.setattr(guard, "git", watched_git)
    monkeypatch.setattr(guard, "regular_file", watched_file)
    sr.build()
    assert [v for v, _ in sr.review()].count(BENCHMARK) == 4

    # A renamed copy of a payload is refused by its object ID, still without reading it.
    put(study, "docs/notes.md", MARKER + b"benchmark/test.jsonl")
    commit(study)
    with stopped("not publishable: docs/notes.md"):
        sr.build(study / "build/renamed")
    assert not (study / "build/renamed").exists()


@pytest.mark.parametrize(
    "path",
    [
        guard.LOCK,
        guard.FROZEN,
        guard.SELECTED,
        "retrieval/dev_results.tsv",
        "protocols/P5.sha256",
        "protocols/captions.sha256",
        "paper/provenance.json",
        "infra/study_run.py",
    ],
)
def test_required_files_are_mandatory(study, path):
    (study / path).unlink()
    commit(study)
    with stopped(f"The complete study requires: {path}"):
        sr.build()
    assert not (study / "build").exists()
    assert ("required but absent", path) in sr.review()


def test_unreviewed_and_linked_paths_stop_the_export(study, capsys):
    put(study, "notes/todo.txt", b"unreviewed\n")
    commit(study)
    with stopped("No release decision for: notes/todo.txt"):
        sr.build()
    assert sr.main(["--list"]) == 1
    assert "undecided\tnotes/todo.txt\n" in capsys.readouterr().out

    (study / "notes/todo.txt").unlink()
    (study / "docs/link.md").symlink_to("RIGHTS.md")
    commit(study)
    with stopped("not publishable: docs/link.md"):
        sr.build()
    assert not (study / "build").exists()


def test_checkout_must_match_the_exported_commit(study):
    put(study, "README.md", b"edited after the commit\n")
    with stopped("working copy differs for: README.md"):
        sr.build()


def test_stale_checksum_list_stops_the_export(study):
    put(study, "protocols/figure-ocr.sha256", b"not a checksum list\n")
    commit(study)
    with stopped("protocols/figure-ocr.sha256 is not a valid checksum list"):
        sr.build()
    # The guard does not read this list, so the export has to.
    seal(study, "protocols/figure-ocr.sha256", {"README.md"})
    put(study, "README.md", b"changed without a new seal\n")
    commit(study)
    with stopped("protocols/P1-compare.sha256 does not match the snapshot for: README.md"):
        sr.build()
    assert not (study / "build").exists()


def test_guard_findings_stop_the_export(study):
    put(study, "docs/guide.md", b"X_API_KEY=" + b"ABC" * 12)
    commit(study)
    with stopped("release guard blocks this export.*credential-pattern"):
        sr.build()
    assert not list((study / "build").rglob("*.zip"))


def test_only_verified_and_unaltered_tables_ship(study):
    record = json.loads((study / "paper/provenance.json").read_bytes())
    put(study, "paper/provenance.json", {**record, "status": "draft"})
    commit(study)
    with stopped("draft"):
        sr.build()
    put(study, "paper/provenance.json", record)
    put(study, "paper/tables/dev_primary.tsv", b"Arm\tValue\nsynthetic\tedited\n")
    commit(study)
    with pytest.raises(ValueError, match="altered-output"):
        sr.build()


def test_destination_is_new_and_inside_the_build_area(study, tmp_path_factory, capsys):
    with stopped("below build/"):
        sr.build(tmp_path_factory.mktemp("elsewhere") / "export")
    with stopped("below build/"):
        sr.build(study / "build/../export")
    (study / "build/taken").mkdir(parents=True)
    assert sr.main(["--out", str(study / "build/taken")]) == 2
    assert "Study export stopped. taken already exists" in capsys.readouterr().err

    assert sr.main([]) == 0
    default = study / "build/release" / ("study-" + git(study, "rev-parse", "HEAD")[:12])
    assert (default / sr.NAME / guard.MANIFEST).is_file()
    assert sr.main([]) == 2
