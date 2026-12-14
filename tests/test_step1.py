"""Offline reading copies, independent of protected benchmark payloads."""

import ast

import pytest

from infra.step1_notes import ROOT, annotate, notes, prompt_files, publish, render


def test_insert_before_decorator_and_preserve_prompt():
    source = '@decorate\ndef demo():\n    return "Hello"\n'
    result = annotate(source, {"demo": "An explanation."})
    assert result.startswith("# An explanation.\n@decorate\n")
    assert ast.dump(ast.parse(source)) == ast.dump(ast.parse(result))
    with pytest.raises(ValueError, match="Missing symbol"):
        annotate(source, {"renamed": "A stale comment."})
    with pytest.raises(ValueError):
        notes("### [sample.py](../elsewhere.py)")


def test_review_copy_preserves_every_prompt(tmp_path):
    files, count = render()
    assert count > len(files)
    prompts = prompt_files()
    assert len(prompts) == 11
    # One request template covers both wordings. The private document is
    # injected later, so the review copy must never import its five examples.
    assert prompts["prompts/verbalize.txt"].startswith(b"You write evaluation")
    for name in ("caption.txt", "merge.txt", "schema-example.txt", "figure_ocr.txt"):
        assert prompts["prompts/" + name] == (ROOT / "corpus/pipeline" / name).read_bytes()
    target = tmp_path / "reading"
    publish(prompts, target)
    publish(prompts, target)
    changed = target / "prompts/merge.txt"
    changed.write_text("local edit")
    with pytest.raises(ValueError, match="Different reading copy"):
        publish(prompts, target)
    assert changed.read_text() == "local edit"
