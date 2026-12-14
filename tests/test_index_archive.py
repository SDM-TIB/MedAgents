"""Restore a synthetic P2 index with no credentials, model calls or actual GPU."""

from pathlib import Path

import pytest

from infra import index_archive as archive
from infra.retrieval_gpu.bundle import live_files
from infra.retrieval_gpu.run import execute
from infra.retrieval_gpu.tests.conftest import fake, fixtures, local, offline, site  # noqa: F401
from retrieval.pipeline import evaluate, freeze
from retrieval.records import digest, read


def test_recover_complete_search_without_new_embeddings(request):
    synthetic = request.getfixturevalue("fixtures")
    transport = request.getfixturevalue("fake")
    root, index = synthetic.root, synthetic.index
    for model in ("dense", "late"):
        execute(index, model, root=root)
    freeze(evaluate(index, root), root)
    live = live_files(root)
    expected = {name: digest(path) for name, path in live.files.items()}
    (index / "gpu/.unrelated").write_text("never copy")
    folder = archive.create(root)
    relative = folder.relative_to(root)
    original = index / "gpu/late-text/corpus/tokens.npy"
    saved = folder / "index" / original.relative_to(index)
    assert not original.samefile(saved) and saved.stat().st_mode & 0o777 == 0o400
    assert not (folder / "index/gpu/.unrelated").exists()
    assert not (folder / "index/gpu/.resume").exists()
    assert read(folder / "manifest.json")["abort"] is None
    with pytest.raises(ValueError, match="overwrite"):
        archive.restore(root, relative, rehearse=False)
    assert not archive.restore(root, relative, rehearse=True)["restored"]
    assert not list((root / "build").glob(".restore-*"))
    index.rename(root / "build/simulated-original")
    assert archive.restore(root, relative, rehearse=False)["restored"]
    assert {name: digest(path) for name, path in live_files(root).files.items()} == expected
    for model in ("dense", "late"):
        execute(index, model, root=root)
    assert len(transport.leases) == 2 and len(transport.commands) == 4
    saved.chmod(0o600)
    saved.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        archive.restore(root, relative, rehearse=True)
    assert original.stat().st_size > len(b"corrupted")


@pytest.mark.parametrize("name", ["../other", "/absolute", "link"])
def test_no_copy_through_paths(tmp_path, name):
    f = tmp_path / "source"
    f.write_bytes(b"ok")
    (tmp_path / "link").symlink_to(f)
    with pytest.raises(ValueError):
        archive.ordinary(tmp_path, name)
    with pytest.raises(ValueError):
        archive.checked(tmp_path, Path(name))


def test_changed_during_copy(tmp_path):
    file = tmp_path / "source"
    file.write_bytes(b"123")
    with pytest.raises(ValueError):
        archive.copy_members({"f": file}, tmp_path / "new", {"f": "f" * 64})
