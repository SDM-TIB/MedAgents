"""Verify retained output, interruption handling and finite lifecycle."""

import pytest

from infra.retrieval_gpu.artifacts import Job
from infra.retrieval_gpu.bundle import batch
from infra.retrieval_gpu.run import execute
from retrieval.pipeline import evaluate
from retrieval.records import digest, read


def test_exact_two_jobs_reconstructed_after_release(fixtures, fake, monkeypatch):
    root, index = fixtures.root, fixtures.index
    original = Job.publish

    def publish(self, *args):
        assert fake.terminated and fake.terminated[-1] == "retrieval-" + self.family
        return original(self, *args)

    monkeypatch.setattr(Job, "publish", publish)
    for model in ("dense", "late"):
        folder = execute(index, model, root=root)
        assert read(folder / "manifest.json")["abort"] is None
        assert read(folder / "released.json")["verified"]
        for kind in ("image", "text"):
            key = model + "-" + kind
            original_output = fixtures.remote / key
            for source in original_output.rglob("*"):
                if source.is_file():
                    assert digest(source) == digest(
                        index / "gpu" / key / source.relative_to(original_output)
                    )
    assert len(fake.leases) == 2 and len(fake.commands) == 4
    execute(index, "dense", root=root)
    assert len(fake.leases) == 2
    assert (evaluate(index, root) / "scores.tsv").exists()
    for uploaded in fake.uploads:
        assert "uv" in uploaded and any(k.endswith("/queries.jsonl") for k in uploaded)
        assert not any(
            k.startswith(("benchmark/", "runs/", ".git"))
            or k.endswith((".env", ".sqlite", "items.json", "translations.json", "FROZEN.yaml"))
            for k in uploaded
        )


def test_partial_download_resumes_and_preserves_previous_modality(fixtures, fake):
    root, index = fixtures.root, fixtures.index
    fake.failure = "late-text"
    with pytest.raises(ValueError, match="frame"):
        execute(index, "late", root=root)
    assert fake.terminated == ["retrieval-late"]
    assert (index / "gpu/late-image/manifest.json").is_file()
    assert not (index / "gpu/late-text").exists()
    assert (index / "gpu/.resume/late-text/shards/document/shard_00000/shard_meta.json").is_file()
    fake.failure = None
    folder = execute(index, "late", root=root)
    assert len(fake.commands) == 3
    assert (
        "shards/document/shard_00000" in read(folder / "manifest.json")["parameters"]["resume"]["late-text"]
    )
    assert any("shards/document" in key for key in fake.uploads[-1])
    assert not any(key.startswith(("data/images", "build/figures")) for key in fake.uploads[-1])
    assert len(fake.terminated) == 2


def test_wrong_commands_rejected_before_lease(site, fake):
    (site.index / "gpu_jobs.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        execute(site.index, "dense", root=site.root)
    assert not fake.leases


def test_setup_failure_releases_worker(site, fake):
    fake.failure = "bootstrap"
    with pytest.raises(RuntimeError, match="setup"):
        execute(site.index, "dense", ["text"], root=site.root)
    assert fake.terminated == ["retrieval-dense"]
    assert not any(x.startswith("data/images/") for x in fake.uploads[0])


def test_late_vector_tampering_blocks_resume(fixtures, fake):
    fake.failure = "late-image"
    with pytest.raises(ValueError):
        execute(fixtures.index, "late", ["image"], root=fixtures.root)
    folder = fixtures.index / "gpu/.resume/late-image/shards/document/shard_00000"
    (folder / "tokens.npy").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="tokens.npy"):
        execute(fixtures.index, "late", ["image"], root=fixtures.root)
    assert len(fake.leases) == 1


def test_image_digest_is_checked_before_transfer(site):
    image = next((site.root / "data/images").iterdir())
    image.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        batch(site.root, site.index, ["image"])


def test_native_edition_only_accepts_named_crops_of_the_source_image():
    from infra.retrieval_gpu.bundle import approved_image

    item = {"unit": "crop", "image_sha256": "a" * 64}
    filename = "build/figures/astra-native-v1/" + item["image_sha256"] + "-001.png"
    assert approved_image(filename, item)
    assert not approved_image(filename, {**item, "unit": "image"})
    assert not approved_image(filename, {**item, "image_sha256": "b" * 64})
    for other in ("-000.png", "-42.png", "-001.webp", "-001.png.bak", "/../file.png"):
        assert not approved_image(filename.replace("-001.png", other), item)
    assert not approved_image(filename.replace("v1/", "v2/"), item)
