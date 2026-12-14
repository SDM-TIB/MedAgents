"""Boundary checks for the software-only distribution. Requires no study data."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile

import pytest

from infra import corpus_release as cr


def test_pins_are_immutable_and_bind_instructions():
    assets = cr.contents()
    for name in (
        "schema-example.txt",
        "merge.txt",
        "caption.txt",
        "figure_ocr.txt",
        "figure_ocr.py",
        "gpu_ocr.py",
        "models.json",
    ):
        key = cr.PIPELINE + name
        assert hashlib.sha256(assets[key]).hexdigest() == cr.PINS[name]
        with pytest.raises(ValueError, match="Recorded method"):
            cr.code(key, assets[key] + b" ")
    assert assets[cr.PIPELINE + "merge.txt"] == (cr.ROOT / "corpus/native/instruction.txt").read_bytes()
    assert assets[cr.PIPELINE + "caption.txt"] == (cr.ROOT / "corpus/pipeline/caption.txt").read_bytes()
    assert "figure-index.md" in assets
    assert b"(figure-index.md)" in assets["README.md"]
    assert cr.PIPELINE + "figure_index.py" in assets
    assert "tests/test_figure_index.py" in assets
    assert "gpt-6.3-astra" in b"\n".join(assets.values()).decode().lower().replace(" ", "-")


@pytest.mark.parametrize(
    "snippet",
    [
        b"from infra.vision import digest",
        b"from corpus.native import editor",
        b"import agent.harness",
        b"codex exec --json",
    ],
)
def test_internal_transport_does_not_ship(snippet):
    with pytest.raises(ValueError, match="Private transport"):
        cr.code("example.py", snippet)


def test_distribution_archive_is_sealed_and_reproducible(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    first = cr.build(a)
    second = cr.build(b)
    assert first == second
    name = cr.NAME + ".zip"
    assert (a / name).read_bytes() == (b / name).read_bytes()
    with zipfile.ZipFile(a / name) as payload:
        assert payload.testzip() is None
        assert {k.removeprefix(cr.NAME + "/") for k in payload.namelist()} == set(cr.contents())
        assert all(
            not p.lower().endswith((".pdf", ".sqlite", ".webp", ".jsonl", ".png"))
            for p in payload.namelist()
        )
        assert not any(
            part in {"runs", ".env", "data", "images", "node_modules", ".git", "build", "native", "infra"}
            for name in payload.namelist()
            for part in name.split("/")
        )
    with pytest.raises(FileExistsError):
        cr.build(a)


def test_archive_rejects_late_source_change(tmp_path):
    root = tmp_path / "corpus"
    files = {"example.txt": b"approved"}
    cr.write_tree(root, files)
    (root / "example.txt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source changed"):
        cr.archive(root, tmp_path / "untrusted.zip", files)


def test_standalone_layout_digest_matches_study(tmp_path):
    from infra.vision import digest

    root = tmp_path / "code"
    cr.write_tree(root, cr.contents())
    example = {
        "word": "<x> 1.0 α → ö",
        "n": [None, True, False, 7, 3.124],
        "table": {"a": 1, "c": 2, "b": 0},
    }
    child = """import json,sys
sys.path.insert(0,sys.argv[1])
from corpus.pipeline.layout import digest
print(digest(json.load(sys.stdin)))
"""
    out = subprocess.run(
        [sys.executable, "-I", "-B", "-c", child, str(root)],
        text=True,
        input=json.dumps(example),
        capture_output=True,
        check=True,
    )
    assert out.stdout.strip() == digest(example)


def test_offline_and_gpu_locks_are_compatible():
    def pins(name):
        return dict(
            line.split("==")
            for line in (cr.ROOT / cr.PIPELINE / name).read_text().splitlines()
            if line and not line.startswith("#")
        )

    cpu = pins("requirements-portable.txt")
    cuda = pins("requirements-gpu.txt")
    assert cpu.items() <= cuda.items()
    assert {"torch", "vllm", "chandra-ocr", "mineru-vl-utils", "transformers"} <= cuda.keys()
    assert not cpu.keys() & {"torch", "vllm"}
