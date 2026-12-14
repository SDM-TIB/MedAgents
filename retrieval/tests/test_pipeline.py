"""End-to-end, leakage and integrity regressions on synthetic inputs."""

import json
import shutil
import subprocess
import sys
from io import StringIO

import pytest

from retrieval import FrozenSearch, enrichment
from retrieval.__main__ import serve
from retrieval.adapter import neural_rankings
from retrieval.corpus import load_dev, pages_from_db
from retrieval.metrics import SINGLES
from retrieval.pipeline import context, evaluate, freeze, prepare
from retrieval.records import DB, DEV, PROTOCOL, ROOT, code_hashes, digest, inputs, read, rows


def test_end_to_end_and_standalone_worker(project, indexed):
    index = indexed
    info = read(index / "index.json")
    assert info["counts"]["distinct_images"] == 14
    assert info["counts"]["empty_text"] == 2
    assert info["counts"]["gaps"] == 1
    assert all(
        set(r) == {"id", "text"} and "PRIVATE" not in r["text"] for r in rows(index / "queries.jsonl")
    )
    assert not read(index / "translations.json")
    evaluation = evaluate(index, project)
    decision = read(evaluation / "decision.json")
    assert decision["selected"].startswith("bm25_")
    assert not decision["selected"].startswith("bm25_en_")
    assert len(SINGLES) == 19 and 0 < len(decision["fusions"]) <= 3
    observations = list(rows(evaluation / "responses.jsonl"))
    assert len(observations) == (19 + len(decision["fusions"])) * 4
    for obs in observations:
        hits = obs["hits"]
        assert len({h["image_sha256"] for h in hits}) == len(hits)
        if obs["question_id"] == "gap":
            assert not obs["metrics"]
        if obs["question_id"] == "q1":
            assert obs["metrics"]["all"]["gold"] == 1
            assert set(obs["metrics"]) == {"all", "text"}
        if obs["question_id"] == "q2":
            assert set(obs["metrics"]) == {"all", "figure"}
    frozen = freeze(evaluation, project)
    assert frozen["translation_identity"]
    assert frozen["inputs_sha256"]["files"][DB] == digest(project / DB)
    assert digest(project / "retrieval/dev_results.tsv") == frozen["dev_results_sha256"]
    assert "\tbm25_page\n" in (project / "retrieval/dev_results.tsv").read_text()
    with pytest.raises(FileExistsError):
        freeze(evaluation, project)
    with FrozenSearch(root=project) as search:
        result = search("taga1")
        assert len(result) == 1 and result[0]["rank"] == 1
        assert search("missing") == []
        assert search("taga1 taga3", k=1) == search("taga1 taga3")[:1]
        with pytest.raises(ValueError):
            search("test", k=11)
        sink = StringIO()
        serve(search, StringIO('{"query":"taga1","k":1}\n{}\n{"query":"missing"}\n'), sink)
        assert [json.loads(line) for line in sink.getvalue().splitlines()] == [
            result,
            {"error": "TypeError"},
            [],
        ]
    with pytest.raises(ValueError):
        search("taga1")
    for relative in code_hashes():
        (project / relative).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / relative, project / relative)
    once = subprocess.run(
        [sys.executable, "-m", "retrieval", "search", "--query", "taga1", "--k", "10"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert json.loads(once.stdout) == result
    (project / DEV).unlink()
    (project / DB).unlink()
    (index / "queries.jsonl").unlink()
    with FrozenSearch(root=project, worker=True) as search:
        assert search("taga1") == result
    server = subprocess.run(
        [sys.executable, "-m", "retrieval", "serve", "--worker"],
        cwd=project,
        input='{"query":"taga1"}\n{"query":"missing"}\n',
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert [json.loads(line) for line in server.stdout.splitlines()] == [result, []]
    (index / "items.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        FrozenSearch(root=project, worker=True)


def test_failed_cap_and_cache_resume(project, monkeypatch):
    with pytest.raises(ValueError, match="configured limit"):
        prepare(project, max_calls=0)
    assert any(read(f)["abort"] == "ValueError" for f in (project / "runs").glob("*/manifest.json"))
    a = prepare(project, max_calls=50)

    def no_call(*_):
        pytest.fail("unexpected network request")

    monkeypatch.setattr(enrichment, "_remote", no_call)
    b = prepare(project, max_calls=0)
    assert a != b
    for file in ("text.jsonl", "image.jsonl", "queries.jsonl", "items.json"):
        assert digest(a / file) == digest(b / file)


def test_catalog_and_dev_lock_required(project):
    old = (project / DEV).read_bytes()
    (project / DEV).write_bytes(old + b"\n")
    with pytest.raises(ValueError, match="changed"):
        inputs(project)
    (project / DEV).write_bytes(old)
    (project / PROTOCOL).write_text("different")
    with pytest.raises(ValueError, match="changed"):
        inputs(project)


def test_gpu_hash_and_revision_required(project, indexed):
    items = read(indexed / "items.json")
    queries, _, _ = load_dev(project, pages_from_db(project))
    path = indexed / "gpu/dense-text/manifest.json"
    original = path.read_bytes()
    manifest = read(path)
    manifest["model"]["hf_revision"] = "changed"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="hf_revision"):
        neural_rankings(indexed, items, queries)
    path.write_bytes(original)
    (indexed / "gpu/dense-image/shards/document/shard_00000/shard_meta.json").write_text(
        '{"end_row":9,"status":"complete","modality":"image","shard_index":0,"start_row":0,"count":9}'
    )
    with pytest.raises(ValueError, match="slice"):
        neural_rankings(indexed, items, queries)


def test_missing_or_changed_corpus_rejected(project):
    pages = pages_from_db(project)
    record = next(iter(pages.values()))
    record["family_id"] = "b"
    with pytest.raises(ValueError, match="lineage"):
        load_dev(project, pages)
    (project / record["image"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="mismatch"):
        pages_from_db(project)


def test_context_precedes_questions(project):
    old = project / "benchmark"
    old.rename(project / "offline")
    folder = context(project, max_calls=32)
    assert read(folder / "coverage.json")["nonempty"] == 14
    (project / "offline").rename(old)
    prepared = prepare(project, max_calls=0)
    assert read(prepared / "index.json")["versions"] == {"context": "test-revision"}


def test_freeze_rechecks_ranking_and_metrics_without_publication(project, indexed):
    evaluation = evaluate(indexed, project)
    ranking = indexed / "gpu/late-image/rankings.jsonl"
    original = ranking.read_bytes()
    ranking.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="rankings.jsonl"):
        freeze(evaluation, project)
    ranking.write_bytes(original)
    (evaluation / "paired.tsv").write_text("modified")
    with pytest.raises(ValueError, match="paired.tsv"):
        freeze(evaluation, project)
    assert not (project / "retrieval/FROZEN.yaml").exists()
    assert not (project / "retrieval/dev_results.tsv").exists()


def test_explicit_german_translation_and_english_no_call(project, monkeypatch):
    from retrieval.records import LOCK, encode, write_rows

    dev = project / DEV
    old = digest(dev)
    questions = list(rows(dev))
    questions[0].update(question_language="de", question="Welche Kennzeichnung?")
    dev.unlink()
    write_rows(dev, questions)
    lock = project / LOCK
    lock.write_text(lock.read_text().replace(old, digest(dev)))
    called = []
    original = enrichment._remote

    def translate(root, job):
        if job.task == "translation":
            called.append(job.key)
            assert job.payload == {"question": "Welche Kennzeichnung?"}
            return "translation-revision", encode({"outputs": ["What label?"]})
        return original(root, job)

    monkeypatch.setattr(enrichment, "_remote", translate)
    index = prepare(project, max_calls=32)
    assert called == ["q1"]
    assert read(index / "translations.json") == {"q1": "What label?"}
    assert read(index / "index.json")["versions"]["translation"] == "translation-revision"


def test_split_image_uses_original_occurrence():
    from retrieval.partial import _source_path

    canonical, source = "e" * 64, "a" * 64
    page = {
        "page_id": f"{canonical}_p0001",
        "source_sha256": source,
        "source_page_num": "7",
        "image_relpath": f"data/images/{source}_p0007.webp",
    }
    _source_path(page)
    for wrong in [
        f"data/images/{canonical}_p0001.webp",
        "../other.webp",
        f"data/images/{source}_p0001.webp",
    ]:
        with pytest.raises(ValueError, match="Invalid placement image name"):
            _source_path({**page, "image_relpath": wrong})
