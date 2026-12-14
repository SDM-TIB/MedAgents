"""Corpus-side controls and overlap with incomplete P1 production, using synthetic data only."""

import csv
import json
import sqlite3
from contextlib import closing

import pytest

from retrieval import FrozenSearch, enrichment, partial
from retrieval.adapter import lexical_indices, lexical_rankings
from retrieval.corpus import chunks, pages_from_db
from retrieval.enrichment import jobs
from retrieval.pipeline import context, evaluate, freeze, prepare
from retrieval.records import CATALOG, DB, LOCK, digest, encode, read, rows, write
from retrieval.translation import MAX_CHARS, MAX_PASSAGES, groups, translated_units, validate_passages


def english(text):
    return (
        text.replace("KennungA", "taga")
        .replace("KennungB", "tagb")
        .replace("Kapitel", "Chapter")
        .replace("Merkmal", "Feature")
        .replace("Grenzwert", "Threshold")
    )


@pytest.fixture
def bilingual(project, monkeypatch):
    docs = project / "corpus/documents.tsv"
    old = digest(docs)
    with closing(sqlite3.connect(project / DB)) as db:
        db.execute("UPDATE documents SET lang=CASE family_id WHEN 'a' THEN 'de' ELSE 'mixed' END")
        for pid, figures in db.execute("SELECT page_id,figures FROM page_ocr").fetchall():
            figures = json.loads(figures)
            if not figures:
                continue
            number = int(pid[-4:])
            tag = f"Kennung{pid[0].upper()}{1 if number == 8 else number}"
            figures[0]["caption"] = tag
            body = (
                f"{tag}\n  \nKeep this English passage.\n\n"
                '<table class="grid"><tr><th colspan="2">Merkmal</th></tr>'
                "<tr><td>Grenzwert ≤ 12,5%</td><td>20</td></tr></table>\n\n"
                "![Figure 1](build/figures/synthetic.png)"
            )
            db.execute(
                "UPDATE page_ocr SET content_md=?,figures=?,section_path=? WHERE page_id=?",
                (body, encode(figures), encode(["Kapitel", "Section"]), pid),
            )
        db.commit()
        with docs.open("w", encoding="utf-8", newline="") as stream:
            result = db.execute("SELECT * FROM documents")
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow([d[0] for d in result.description])
            writer.writerows(result)
    lock = project / LOCK
    lock.write_text(lock.read_text().replace(old, digest(docs)))
    seen = []

    def fake(_, job):
        assert "PRIVATE" not in encode(job.payload)
        assert job.task in ("context", "corpus_en")
        seen.append(job)
        if job.task == "context":
            outputs = ["Synthetic prefix."] * job.count
        else:
            assert job.provider == "openrouter" and job.payload["language"] in {"de", "mixed"}
            passages = job.payload["passages"]
            assert len(passages) == len(set(passages))
            # The repeated caption text appears once in the page request.
            assert sum(p.startswith("Kennung") for p in passages) == 1
            assert not any("<td" in p or "synthetic.png" in p for p in passages)
            outputs = {f"p{i:03}": english(t) for i, t in enumerate(passages)}
        return "synthetic-revision", encode({"outputs": outputs})

    monkeypatch.setattr(enrichment, "_remote", fake)
    return seen


def test_dedicated_projection_wins_english_benchmark_without_query_calls(project, bilingual, indexed):
    info = read(indexed / "index.json")
    assert set(info["versions"]) == {"context", "corpus_en"}
    assert read(indexed / "translations.json") == {}
    assert {job.task for job in bilingual} == {"context", "corpus_en"}
    raw = {row["id"]: row["text"] for row in rows(indexed / "text.jsonl")}
    projected = {row["id"]: row["text"] for row in rows(indexed / "text_en.jsonl")}
    assert projected == {key: english(text) for key, text in raw.items() if not key.startswith("context:")}
    assert not any("taga1" in value for value in raw.values())
    assert all("text_en.jsonl" not in cmd for cmd in read(indexed / "gpu_jobs.json").values())
    stats = info["counts"]["corpus_translation"]
    assert all(c["changed"] > 0 and c["de"] and c["mixed"] for c in stats.values())
    items = read(indexed / "items.json")
    ranking = lexical_rankings(lexical_indices(indexed, items), items, "taga1", "taga1")
    for unit in ("page", "chunk", "caption"):
        assert not ranking["bm25_" + unit]
        assert ranking["bm25_en_" + unit][0].page_id.startswith("aaa")
    evaluation = evaluate(indexed, project)
    with (evaluation / "scores.tsv").open() as stream:
        counts = {r["method"]: r for r in csv.DictReader(stream, delimiter="	")}
    assert counts["bm25_en_page"]["fallback_unit_fraction"] == "0"
    assert counts["dense_context"]["fallback_fragment_fraction"] == "0"
    assert not counts["bm25_page"]["fallback_unit_fraction"]
    frozen = freeze(evaluation, project)
    assert frozen["selected"].startswith("bm25_en_")
    assert not frozen["translation_identity"] and not frozen["identity_controls"]
    (indexed / "text.jsonl").unlink()
    with FrozenSearch(root=project, worker=True) as engine:
        assert engine("taga1")[0]["page_id"].startswith("aaa")
    (indexed / "text_en.jsonl").write_text("wrong")
    with pytest.raises(ValueError, match="changed"):
        FrozenSearch(root=project, worker=True)


def test_pure_english_units_are_byte_identical(project):
    index = prepare(project, max_calls=32)
    assert list(rows(index / "text_en.jsonl")) == [
        r for r in rows(index / "text.jsonl") if not r["id"].startswith("context:")
    ]
    assert not any(
        c["changed"] for c in read(index / "index.json")["counts"]["corpus_translation"].values()
    )


@pytest.mark.parametrize(
    "body",
    [
        "  # Kapitel\n\nMerkmal    \n\t \n     Grenzwert  \n## Kapitel\n\nMerkmal",
        "Merkmal " * 409 + "\n\n" + "unchanged" * 452,
        "<table><tr><td>Merkmal<table><td>Kapitel</td></table></td></tr></table>Grenzwert",
        "Merkmal<table><td>Kapitel\n\nGrenzwert",
        "Kapitel\r\n\r\n| Merkmal | 5 |\r\n| --- | --- |\r\n| Grenzwert | 10 |",
        "<table>" + "".join(f"<td>Merkmal {i}</td>" for i in range(200)) + "</table>",
    ],
)
def test_identical_structural_boundaries(body):
    page = {"content_md": body, "chunks": chunks(body), "section_path": [], "lang": "mixed", "figures": []}
    plan = list(groups(page))
    assert all(
        len(p["passages"]) <= MAX_PASSAGES and sum(map(len, p["passages"])) <= MAX_CHARS for p in plan
    )
    outputs = {s: english(s) for p in plan for s in p["passages"]}
    order = ["page:p:0", *(f"chunk:p:{i}" for i in range(len(page["chunks"])))]
    items = {key: {"page_id": "p", "unit": key.split(":")[0]} for key in order}
    originals = [
        {"id": key, "text": text} for key, text in zip(order, [body, *page["chunks"]], strict=True)
    ]
    rewritten = translated_units({"p": page}, items, originals, {"p": outputs})
    assert rewritten == [{"id": r["id"], "text": english(r["text"].strip())} for r in originals]


@pytest.mark.parametrize("result", ["changed 5%", "value ≤ 12,5%<tr>", "value ≤ 12,5%\nextra"])
def test_damage_rejected_before_cache(result):
    with pytest.raises(ValueError, match="Translation"):
        validate_passages({"passages": ["Grenzwert ≤ 12,5%"]}, [result])


def _replica(project, monkeypatch):
    original = pages_from_db(project)
    write(
        project / partial.MANIFEST,
        {"outputs": {"build/" + name: {"sha256": digest(project / name)} for name in CATALOG}},
    )
    ocr = project / "build/page_ocr"
    ocr.mkdir()

    def deliver(page, *, pending=False):
        sha = page["image_sha256"]
        path = ocr / (sha + ".json")
        if not path.exists():
            data = {
                k: page[k] for k in ("image_sha256", "content_md", "section_path", "layout_json", "figures")
            }
            write(path, {**data, "run_id": "synthetic-editor"})
        marker = project / "runs/synthetic-editor" / sha / "derived.json"
        if not pending and not marker.exists():
            marker.parent.mkdir(parents=True)
            write(marker, {"sha256": digest(path)})

    def inspect(root, page):
        assert root == project
        sha = page["image_sha256"]
        data = read(ocr / (sha + ".json"))
        return data, {
            "derived_sha256": read(root / "runs/synthetic-editor" / sha / "derived.json")["sha256"]
        }

    monkeypatch.setattr(partial, "_inspect", inspect)
    return list(original.values()), deliver


def test_partial_context_has_exact_final_bytes_and_never_opens_benchmark(project, bilingual, monkeypatch):
    pages, deliver = _replica(project, monkeypatch)
    all_jobs = list(jobs(pages_from_db(project), {}, {}))
    (project / "benchmark").rename(project / "absent")
    (project / DB).rename(project / "absent-db")
    deliver(pages[0])
    deliver(pages[1])
    deliver(pages[2], pending=True)
    first = context(project, available=True, max_calls=10)
    coverage = read(first / "coverage.json")
    assert coverage["pages"] == 3 and coverage["ready_contexts"] == 1
    assert coverage["translated_pages"] == 3
    assert [j.key for j in bilingual if j.task == "context"] == [pages[0]["page_id"]]
    assert {j.request_id() for j in bilingual} <= {j.request_id() for j in all_jobs}
    for page in pages:
        deliver(page)
    complete = context(project, available=True, max_calls=32)
    assert len(bilingual) == len({j.request_id() for j in all_jobs})
    (project / "absent-db").rename(project / DB)
    generator = enrichment._remote
    monkeypatch.setattr(enrichment, "_remote", lambda *_: pytest.fail("unexpected cache miss"))
    checked = context(project, max_calls=0)
    assert (complete / "coverage.json").read_bytes() == (checked / "coverage.json").read_bytes()
    assert (
        read(complete / "plan.json")["request_set_sha256"]
        == read(checked / "plan.json")["request_set_sha256"]
    )
    (project / "absent").rename(project / "benchmark")
    result = prepare(project, max_calls=0)
    assert read(result / "index.json")["versions"] == read(checked / "coverage.json")["versions"]
    assert all(r["cached"] for r in rows(project / "runs" / result.name / "preprocessing.jsonl"))
    # Independent deterministic generation on the final publication must yield identical exports.
    (project / "build/search-cache").rename(project / "build/search-test-warm")
    monkeypatch.setattr(enrichment, "_remote", generator)
    cold = prepare(project, max_calls=32)
    assert not any(r["cached"] for r in rows(project / "runs" / cold.name / "preprocessing.jsonl"))
    for name in (
        "text.jsonl",
        "text_en.jsonl",
        "image.jsonl",
        "items.json",
        "queries.jsonl",
        "translations.json",
    ):
        assert (cold / name).read_bytes() == (result / name).read_bytes()


def test_partial_rejects_unverified_artifacts_before_calls(project, bilingual, monkeypatch):
    pages, deliver = _replica(project, monkeypatch)
    deliver(pages[0])
    path = next((project / "build/page_ocr").glob("*.json"))
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="snapshot"):
        context(project, available=True, max_calls=32)
    assert not bilingual


def test_corpus_revision_and_cached_per_fragment_fallback(project, bilingual, monkeypatch):
    original = enrichment._remote
    invalid = []

    def fail_once(root, job):
        if job.task == "corpus_en" and not invalid:
            invalid.append(job.request_id())
            outputs = {f"p{i:03}": english(t) for i, t in enumerate(job.payload["passages"])}
            bad = next(k for k, t in outputs.items() if t.startswith("taga"))
            outputs[bad] = "added 999"
            return "synthetic-revision", encode({"outputs": outputs})
        return original(root, job)

    monkeypatch.setattr(enrichment, "_remote", fail_once)
    first = prepare(project, max_calls=32, workers=1)
    assert (project / "build/search-cache" / (invalid[0] + ".json")).is_file()
    index = prepare(project, max_calls=0)
    assert (first / "text_en.jsonl").read_bytes() == (index / "text_en.jsonl").read_bytes()
    assert "added 999" not in (index / "text_en.jsonl").read_text()
    assert "KennungA1" in (index / "text_en.jsonl").read_text()
    assert "Threshold" in (index / "text_en.jsonl").read_text()
    info = read(index / "index.json")
    assert info["versions"]["corpus_en"] == "synthetic-revision"
    rates = info["counts"]["fallback_by_arm"]
    for kind in ("page", "chunk", "caption"):
        detail = rates["bm25_en_" + kind]
        assert detail["fallback_units"] == 2
        assert detail["unit_fraction"] == 2 / detail["units"]
        assert detail["fallback_fragments"] == 2
    cache = list(rows(project / "runs" / index.name / "preprocessing.jsonl"))
    assert all(r["cached"] for r in cache)
    assert sum(len(r["fallbacks"]) for r in cache) == 1
    changed = list(jobs(pages_from_db(project), {}, {}, 1234, "rev1"))
    changed2 = list(jobs(pages_from_db(project), {}, {}, 1234, "rev2"))
    assert all(a.request_id() != b.request_id() for a, b in zip(changed, changed2, strict=True))


def test_projection_restores_source_whitespace_around_markup():
    # A heading marker at the end of one chunk can lose its trailing space when chunked.
    body = """German # <table><td>Keep in English</td></table>

   English"""
    page = {"content_md": body, "chunks": chunks(body), "section_path": [], "lang": "mixed", "figures": []}
    mapping = {s: s for p in groups(page) for s in p["passages"]}
    order = ["page:p:0", *(f"chunk:p:{i}" for i in range(len(page["chunks"])))]
    items = {key: {"page_id": "p", "unit": key.split(":")[0]} for key in order}
    originals = [
        {"id": key, "text": text} for key, text in zip(order, [body, *page["chunks"]], strict=True)
    ]
    assert translated_units({"p": page}, items, originals, {"p": mapping}) == originals


def test_private_preprocessing_requires_revision(project):
    with pytest.raises(ValueError, match="revision"):
        context(project, local_port=8000)
