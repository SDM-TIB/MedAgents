"""Synthetic checks of the independent P2 ranking control.

No real index, run, question or ranking is read. The existing P2 implementation appears only in this test
file, where it produces the reference records for fictional item rankings.
"""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

from infra import p2_ranking_check as check
from retrieval.adapter import split_hits
from retrieval.channels.fusion import collapse, rrf

NEURAL_FUSION = "rrf+dense_chunk+late_crop"
MIXED_FUSION = "rrf+bm25_page+dense_chunk"
TARGETS = {"q1": ["sha-02"], "q2": ["sha-03", "sha-11"], "q3": [], "q4": ["sha-07"]}
REVISION = {"dense": "rev-dense", "late": "rev-late"}


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def dump_rows(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(row, separators=(",", ":"), ensure_ascii=False) for row in rows)
    path.write_text("".join(line + "\n" for line in encoded), encoding="utf-8")


def model(family: str) -> dict:
    fields = {"model_key": f"{family}-model", "hf_repo_id": f"org/{family}", "similarity_fn": "dot"}
    return {**fields, "hf_revision": REVISION[family]}


def reference(method: str, qid: str, ranking) -> dict:
    """A responses.jsonl row in the layout of the primary evaluation."""
    places = {hit.image_sha256: rank for rank, hit in enumerate(ranking, start=1)}
    ranks = [places.get(image) for image in TARGETS[qid]]
    return {
        "method": method,
        "question_id": qid,
        "family_id": "family",
        "metrics": {"all": {"gold": len(ranks), "ranks": ranks}} if ranks else {},
        "hits": [
            {"page_id": hit.page_id, "image_sha256": hit.image_sha256, "score": hit.score}
            for hit in ranking[:10]
        ],
        "n_ranked": len(ranking),
    }


def seal(run: Path) -> None:
    """Bind the current result files in the run manifest, as a finished evaluation does."""
    manifest = {
        "phase": "evaluate",
        "abort": None,
        "run_id": run.name,
        "commit": "fiction",
        "parameters": {"index": "search-prepare-fiction"},
        "inputs_sha256": {
            "index": digest(run.parents[1] / "build" / "search-prepare-fiction" / "index.json"),
            "source": {"files": {check.DEV_KEY: digest(run.parents[1] / "benchmark" / "dev.jsonl")}},
        },
        "outputs_sha256": {name: digest(run / name) for name in ("gpu.json", "responses.jsonl")},
    }
    (run / "manifest.json").unlink(missing_ok=True)
    dump(run / "manifest.json", manifest)


@pytest.fixture
def world(tmp_path):
    """Fourteen pages on thirteen images, coarse scores with many ties, four questions."""
    random = Random(7)
    index = tmp_path / "build" / "search-prepare-fiction"
    run = tmp_path / "runs" / "search-evaluate-fiction"
    dev = tmp_path / "benchmark" / "dev.jsonl"
    items = {}
    for number in range(1, 15):
        page, image = f"p{number:02d}", f"sha-{min(number, 13):02d}"  # p13 and p14 share one image.
        units = ("page", "chunk", "chunk", "context", "context", "caption", "image", "crop")
        for position, unit in enumerate(units):
            items[f"{unit}:{page}:{position}"] = {"unit": unit, "page_id": page, "image_sha256": image}
    dump(index / "items.json", items)
    dump_rows(
        dev,
        [{"question_id": q, "evidence": [{"image_sha256": t} for t in ts]} for q, ts in TARGETS.items()],
    )
    files = {name: f"sha-of-{name}" for name in ("queries.jsonl", "text.jsonl", "image.jsonl")}
    source = {"files": {check.DEV_KEY: digest(dev)}}
    dump(
        index / "index.json",
        {
            "run_id": index.name,
            "files": {**files, "items.json": digest(index / "items.json")},
            "source": source,
        },
    )
    rankings = {}
    gpu = {}
    for name, (family, modality) in check.SOURCES.items():
        ids = sorted(key for key, item in items.items() if item["unit"] in check.UNITS[modality])
        rows = []
        for qid in TARGETS:
            scores = {key: round(random.uniform(1, 2), 1) for key in ids}
            if family == "late":
                scores[random.choice(ids)] = -1e9
            order = sorted(ids, key=lambda key: (-scores[key], key))
            hits = [{"rank": rank, "id": key, "score": scores[key]} for rank, key in enumerate(order, 1)]
            rows.append(
                {"query_id": qid, **model(family), "modality": modality, "total_candidates": len(ids)}
                | {"top_k": len(ids), "hits": hits}
            )
            for method, scored in split_hits(hits, set(ids), family, modality, items).items():
                rankings.setdefault(method, {})[qid] = collapse(scored, items)
        folder = index / "gpu" / name
        dump_rows(folder / "rankings.jsonl", rows)
        manifest = {
            "status": "completed",
            "aborts": [],
            "model": {**model(family), "family": family},
            "parameters": {"top_k": 0},
            "inputs": {"modality": modality, "corpus_count": len(ids), "query_count": len(TARGETS)}
            | {"corpus_sha256": files[f"{modality}.jsonl"], "query_sha256": files["queries.jsonl"]},
            "artifacts": {"rankings_jsonl_sha256": digest(folder / "rankings.jsonl")},
        }
        dump(folder / "manifest.json", manifest)
        gpu[name] = {"rankings": digest(folder / "rankings.jsonl"), "revision": REVISION[family]}
        gpu[name]["manifest"] = digest(folder / "manifest.json")
    rows = [reference(method, qid, []) for method in (*check.BM25, MIXED_FUSION) for qid in TARGETS]
    rows += [reference(m, qid, rankings[m][qid]) for m in check.NEURAL for qid in TARGETS]
    parts = check.components(NEURAL_FUSION)
    rows += [reference(NEURAL_FUSION, q, rrf([rankings[part][q] for part in parts])) for q in TARGETS]
    dump(run / "gpu.json", gpu)
    dump_rows(run / "responses.jsonl", rows)
    seal(run)
    return index, run, dev


def edit_responses(run: Path, change) -> None:
    rows = [json.loads(line) for line in (run / "responses.jsonl").read_text().splitlines()]
    dump_rows(run / "responses.jsonl", [row for row in map(change, rows) if row is not None])
    seal(run)


def test_collapse_keeps_best_score_smallest_page_and_orders_ties_by_hash():
    scored = [(0.7, "p3", "bb"), (0.7, "p2", "bb"), (0.7, "p1", "aa"), (0.4, "p0", "aa"), (0.9, "p5", "cc")]
    ranking, page_ties = check.collapse(scored + [(0.2, "p0", "cc"), (0.2, "p9", "dd"), (0.2, "p8", "dd")])
    assert ranking == [(-0.9, "cc", "p5"), (-0.7, "aa", "p1"), (-0.7, "bb", "p2"), (-0.2, "dd", "p8")]
    assert page_ties == 2
    assert check.image_ties(ranking) == (1, 1)
    assert check.collapse([(0.5, "p2", "aa"), (0.5, "p1", "aa"), (0.6, "p7", "aa")]) == (
        [(-0.6, "aa", "p7")],
        0,
    )


def test_fusion_votes_once_per_channel_and_keeps_the_page_of_the_best_rank():
    first = [(-3.0, "x", "px"), (-2.0, "y", "p-late"), (-1.0, "w", "p2")]
    second = [(-9.0, "y", "p-best"), (-8.0, "z", "pz"), (-7.0, "w", "p1")]
    fused = check.fuse([first, second])
    assert [(image, page) for _, image, page in fused] == [
        ("y", "p-best"),
        ("w", "p1"),
        ("x", "px"),
        ("z", "pz"),
    ]
    assert fused[0][0] == -(1 / 62 + 1 / 61) and fused[1][0] == -(2 / 63) and fused[2][0] == -(1 / 61)


def test_partition_drops_only_the_late_sentinel_and_rejects_invalid_rankings():
    items = {"a": ("image", "p1", "s1"), "b": ("crop", "p1", "s1"), "c": ("crop", "p2", "s2")}
    hits = [{"rank": 1, "id": "b", "score": 2.0}, {"rank": 2, "id": "a", "score": 2.0}]
    hits.append({"rank": 3, "id": "c", "score": -1e9})
    record = {**model("late"), "modality": "image", "total_candidates": 3, "top_k": 3, "hits": hits}
    late = {"name": "late-image", "family": "late", "modality": "image", "ids": set(items)}
    late["model"] = model("late")
    assert check.partition(record, late, items) == {
        "late_image": [(2.0, "p1", "s1")],
        "late_crop": [(2.0, "p1", "s1")],
    }
    dense = {**late, "name": "dense-image", "family": "dense"}
    assert check.partition(record, dense, items)["dense_crop"] == [(2.0, "p1", "s1"), (-1e9, "p2", "s2")]
    for broken in (
        hits[:2],
        [hits[0], {**hits[1], "score": 2.5}, hits[2]],
        [hits[0], {**hits[1], "id": "b"}, hits[2]],
        [hits[0], {**hits[1], "rank": 3}, hits[2]],
        [hits[0], {**hits[1], "score": float("nan")}, hits[2]],
    ):
        with pytest.raises(check.Rejected):
            check.partition({**record, "hits": broken}, late, items)
    with pytest.raises(check.Rejected, match="hf_revision"):
        check.partition({**record, "hf_revision": "other"}, late, items)


def test_complete_run_agrees_with_the_primary_implementation(world, tmp_path, capsys):
    index, run, dev = world
    out = tmp_path / "rebuilt.jsonl"
    assert check.main([str(index), "--run", str(run), "--dev", str(dev), "--out", str(out), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "agreement" and not report["gaps"] and not report["deviations"]
    assert report["skipped_fusions"] == {MIXED_FUSION: ["bm25_page"]}
    channels = {row["method"]: row for row in report["channels"]}
    assert list(channels) == [*check.NEURAL, NEURAL_FUSION]
    assert all(row["compared"] == row["identical"] == row["target_ranks"] == 4 for row in channels.values())
    assert channels["dense_chunk"]["page_ties"] > 0 and channels["dense_chunk"]["image_ties_top"] > 0
    assert channels["dense_image"]["ranked_max"] == 13 and channels["late_caption"]["ranked_min"] >= 12
    rebuilt = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rebuilt) == 13 * 4 and all(len(row["hits"]) == min(10, row["n_ranked"]) for row in rebuilt)
    assert check.main([str(index), "--run", str(run)]) == 0
    assert "Target ranks stay unchecked" in capsys.readouterr().out


def test_changed_top_ten_and_target_ranks_are_reported(world, capsys):
    index, run, dev = world

    def change(row):
        if row["method"] == "late_crop" and row["question_id"] == "q2":
            row["hits"][3]["score"] += 1e-9
            row["metrics"]["all"]["ranks"][0] += 1
        if row["method"] == NEURAL_FUSION and row["question_id"] == "q1":
            row["hits"][0], row["hits"][1] = row["hits"][1], row["hits"][0]
        if row["method"] == "dense_page" and row["question_id"] == "q4":
            row["n_ranked"] -= 1
        return row

    edit_responses(run, change)
    assert check.main([str(index), "--run", str(run), "--dev", str(dev)]) == 1
    text = capsys.readouterr().out
    assert "late_crop q2: top ten differs first at rank 4 in score" in text
    assert "late_crop q2: target ranks reported" in text
    assert f"{NEURAL_FUSION} q1: top ten differs first at rank 1" in text
    assert "dense_page q4: n_ranked reported 12, got 13" in text


def test_run_must_be_bound_to_the_index_and_to_the_measured_rankings(world):
    index, run, dev = world
    responses = run / "responses.jsonl"
    original = responses.read_text()
    responses.write_text(original.replace("sha-02", "sha-99"))
    with pytest.raises(check.Rejected, match="responses.jsonl is missing or was changed"):
        check.check(index, run, dev)
    responses.write_text(original)
    gpu = json.loads((run / "gpu.json").read_text())
    dump(run / "gpu.json", {**gpu, "late-text": {**gpu["late-text"], "rankings": "0" * 64}})
    seal(run)
    with pytest.raises(check.Rejected, match="other late-text rankings"):
        check.check(index, run, dev)
    dump(run / "gpu.json", gpu)
    seal(run)
    rankings = index / "gpu" / "dense-text" / "rankings.jsonl"
    rankings.write_text(rankings.read_text().replace("1.5", "1.6", 1))
    with pytest.raises(check.Rejected, match="dense-text: rankings.jsonl differs from its manifest"):
        check.check(index, run, dev)
    with pytest.raises(check.Rejected):
        check.check(index, run.parent / "search-evaluate-other", dev)


def test_pending_sources_and_missing_records_are_gaps(world, capsys):
    index, run, dev = world
    edit_responses(
        run, lambda row: None if (row["method"], row["question_id"]) == ("dense_crop", "q3") else row
    )
    assert check.main([str(index), "--run", str(run), "--dev", str(dev)]) == 3
    assert "responses.jsonl: no record of dense_crop for question q3" in capsys.readouterr().out
    (index / "gpu" / "late-image" / "manifest.json").unlink()
    report = check.check(index, None, dev)
    assert report["verdict"] == "incomplete" and report["counts"]["sources_ready"] == 3
    assert report["gaps"] == ["late-image: pending, manifest.json or rankings.jsonl is missing"]
    assert {row["method"]: row["questions"] for row in report["channels"]}["late_crop"] == 0
    report = check.check(index, run, dev)
    assert "responses.jsonl: 4 records of late_image could not be rebuilt" in report["gaps"]
    assert f"responses.jsonl: 4 records of {NEURAL_FUSION} could not be rebuilt" in report["gaps"]


def test_reconstruction_without_a_run_and_protected_paths(world, tmp_path):
    index, run, dev = world
    report = check.check(index, None, dev)
    assert report["verdict"] == "reconstructed" and report["counts"]["answerable"] == 3
    other = dev.with_name("test.jsonl")
    other.write_bytes(dev.read_bytes())
    with pytest.raises(check.Rejected, match="Only the locked development file"):
        check.check(index, None, other)
    for target in (
        index / "rebuilt.jsonl",
        index / "gpu" / "dense-text" / "new.jsonl",
        run / "rebuilt.jsonl",
    ):
        with pytest.raises(check.Rejected, match="into an index or a run"):
            check.check(index, run, dev, target)
        assert not target.exists()
    existing = tmp_path / "existing.jsonl"
    existing.write_text("keep")
    with pytest.raises(check.Rejected, match="exists already"):
        check.check(index, run, dev, existing)
    assert existing.read_text() == "keep"


def test_mixed_fusion_uses_recomputed_lexical_votes(world):
    """Empty and nonempty lexical lists both participate in a mixed replay."""
    from infra.p2_full_check import lexical_lists
    from retrieval.channels.fusion import Hit

    index, run, dev = world
    meta, items = check.load_items(index)
    source = check.load_source(index, "dense-text", meta, items)
    docs = [
        {"id": k, "text": "common focal" if page == "p01" else "common"}
        for k, (unit, page, _) in items.items()
        if unit == "page"
    ]
    dump_rows(index / "text.jsonl", docs)
    queries = {k: "focal" if k == "q1" else "absent" for k in TARGETS}
    part = lexical_lists(index, ["bm25_page"], json.loads((index / "items.json").read_text()), queries)
    assert len(part["bm25_page"]["q1"]) == 1 and not part["bm25_page"]["q2"]

    def recompute(row):
        if row["method"] != MIXED_FUSION:
            return row
        qid = row["question_id"]
        raw = check.line_at(source["path"], source["offsets"][qid])
        scored = check.partition(raw, source, items)["dense_chunk"]
        dense = [Hit(page, sha, -neg) for neg, sha, page in check.collapse(scored)[0]]
        text = [Hit(page, sha, -neg) for neg, sha, page in part["bm25_page"][qid]]
        return reference(MIXED_FUSION, qid, rrf([text, dense]))

    edit_responses(run, recompute)
    report = check.check(index, run, dev, lexical=part)
    assert not report["skipped_fusions"] and report["verdict"] == "agreement"
    part["bm25_page"]["q1"] = []
    assert check.check(index, run, dev, lexical=part)["verdict"] == "deviations"
    del part["bm25_page"]["q1"]
    with pytest.raises(check.Rejected, match="queries differ"):
        check.check(index, run, dev, lexical=part)
