"""Private index preparation, development-only comparison and one-shot publication."""

import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .adapter import (
    MODALITIES,
    MODELS,
    check_worker,
    gpu_jobs,
    lexical_indices,
    lexical_rankings,
    neural_rankings,
)
from .channels.bm25 import K1, B
from .channels.fusion import RRF_K
from .corpus import CHUNK_SIZE, load_dev, make_units, pages_from_db
from .enrichment import CACHE_VERSION, CONTEXT_MODEL, CONTEXT_RELEASE, TRANSLATOR, enrich, jobs
from .metrics import LEXICAL, REPLICATES, SINGLES, decide, evaluate_rankings, tsv
from .partial import available_pages, partial_inputs, verify_snapshot
from .records import (
    ROOT,
    checked_dir,
    corpus_inputs,
    digest,
    encode,
    inputs,
    read,
    require,
    rows,
    run,
    stamp,
    verify,
    write,
    write_rows,
)
from .translation import UNITS, compare_units, fallback_report, translated_units

PARAMETERS = {
    "k1": K1,
    "b": B,
    "rrf_k": RRF_K,
    "bootstrap": REPLICATES,
    "chunk_size": CHUNK_SIZE,
    "methods": list(SINGLES),
    "models": {k: v.hf_revision for k, v in MODELS.items()},
}


def _preprocessing_parameters(max_calls, workers, local_port, local_revision):
    if local_port is not None:
        require(type(local_port) is int and 1 <= local_port <= 65535, "Invalid loopback port")
        require(
            isinstance(local_revision, str) and local_revision.strip(), "Declare the local model revision"
        )
    require(local_port is not None or not local_revision, "Local model revision without a local endpoint")
    return {
        "preprocessing_version": CACHE_VERSION,
        "max_calls": max_calls,
        "workers": workers,
        "context": CONTEXT_MODEL,
        "corpus_translation": CONTEXT_MODEL,
        "corpus_model_revision": local_revision or CONTEXT_RELEASE,
        "translator": TRANSLATOR if local_port is None else CONTEXT_MODEL,
        "local_port": local_port,
        "local_revision": local_revision,
        **PARAMETERS,
    }


def context(root=ROOT, *, max_calls=0, workers=4, local_port=None, local_revision=None, available=False):
    """Generate corpus-only prefixes and translations without opening a benchmark file."""
    params = _preprocessing_parameters(max_calls, workers, local_port, local_revision)
    params["available"] = available
    source = partial_inputs(root) if available else corpus_inputs(root)
    with run(root, "context", params, source) as folder:
        if available:
            pages, verified = available_pages(root)
            write(folder / "ocr_snapshot.json", verified)
        else:
            pages = pages_from_db(root)
        requests = list(jobs(pages, {}, {}, local_port, local_revision))
        flags = {}
        contexts, _, versions, corpus = enrich(root, folder, requests, max_calls, workers, flags=flags)
        effects, details = fallback_report(pages, contexts, corpus, flags)
        write(folder / "fallbacks.json", details)
        if available:
            verify_snapshot(root, source, verified)
        else:
            require(corpus_inputs(root) == source, "Corpus or P2 code changed during context generation")
        write(
            folder / "coverage.json",
            {
                "pages": len(pages),
                "fallback_by_arm": effects,
                "nonempty": sum(bool(p["chunks"]) for p in pages.values()),
                "ready_contexts": len(contexts),
                "translated_pages": len(corpus),
                "corpus_translation_sha256": stamp(corpus),
                "prefixes": sum(len(c) for c in contexts.values()),
                "versions": versions,
                "contexts_sha256": stamp(contexts),
            },
        )
    return folder


def prepare(root=ROOT, *, max_calls=0, workers=4, local_port=None, local_revision=None):
    params = _preprocessing_parameters(max_calls, workers, local_port, local_revision)
    source = inputs(root)
    with run(root, "prepare", params, source) as folder:
        pages = pages_from_db(root)
        queries, gold, languages = load_dev(root, pages)
        requests = list(jobs(pages, queries, languages, local_port, local_revision))
        flags = {}
        contexts, translations, versions, corpus = enrich(
            root, folder, requests, max_calls, workers, flags=flags
        )
        effects, details = fallback_report(pages, contexts, corpus, flags)
        write(folder / "fallbacks.json", details)
        items, texts, images = make_units(pages, contexts)
        projected = translated_units(pages, items, texts, corpus)
        changes = compare_units(pages, items, texts, projected)
        require(inputs(root) == source, "P1 inputs or P2 code changed during preparation")
        index = root / "build" / folder.name
        index.mkdir(mode=0o700, exist_ok=False)
        write(index / "items.json", items)
        write_rows(index / "text.jsonl", texts)
        write_rows(index / "text_en.jsonl", projected)
        write_rows(index / "image.jsonl", images)
        write_rows(index / "queries.jsonl", ({"id": qid, "text": query} for qid, query in queries.items()))
        write(index / "translations.json", translations)
        write(index / "gpu_jobs.json", gpu_jobs(index.relative_to(root)))
        info = {
            "schema": "cardiocite-p2-index-v1",
            "run_id": folder.name,
            "source": source,
            "versions": versions,
            "parameters": params,
            "files": {p.name: digest(p) for p in sorted(index.iterdir())},
            "counts": {
                "documents": len({p["doc_id"] for p in pages.values()}),
                "pages": len(pages),
                "fallback_by_arm": effects,
                "distinct_images": len({p["image_sha256"] for p in pages.values()}),
                "empty_text": sum(not p["content_md"].strip() for p in pages.values()),
                "units": Counter(x["unit"] for x in items.values()),
                "corpus_translation": changes,
                "queries": len(queries),
                "gaps": sum(not g.all for g in gold.values()),
                "languages": Counter(languages.values()),
            },
        }
        write(index / "index.json", info)
        write(folder / "index.json", info)
    return index


def _check_run(folder, phase):
    manifest = read(folder / "manifest.json")
    require(
        manifest["phase"] == phase and manifest["run_id"] == folder.name and manifest["abort"] is None,
        "Invalid or incomplete P2 run",
    )
    for name, sha in manifest["outputs_sha256"].items():
        require(Path(name).name == name, "Invalid artifact name")
        verify(folder / name, sha)
    return manifest


def _load(root, index, source):
    meta = read(index / "index.json")
    require(meta["source"] == source and meta["run_id"] == index.name, "Stale P2 input snapshot")
    folder = checked_dir(root, root / "runs" / index.name, "runs")
    record = _check_run(folder, "prepare")
    verify(index / "index.json", record["outputs_sha256"]["index.json"])
    for name, sha in meta["files"].items():
        require(Path(name).name == name, "Invalid index member")
        verify(index / name, sha)
    items = read(index / "items.json")
    for row in rows(index / "image.jsonl"):
        verify(root / row["image"], items[row["id"]]["asset_sha256"])
    pages = pages_from_db(root)
    queries, gold, languages = load_dev(root, pages)
    require(
        list(rows(index / "queries.jsonl")) == [{"id": q, "text": t} for q, t in queries.items()],
        "Query export mismatch",
    )
    changes = compare_units(pages, items, rows(index / "text.jsonl"), rows(index / "text_en.jsonl"))
    require(changes == meta["counts"]["corpus_translation"], "Translation coverage changed")
    translations = read(index / "translations.json")
    require(set(translations) == {q for q in queries if languages[q] == "de"}, "Translation mismatch")
    return meta, items, queries, gold, translations


def _controls(meta, translations):
    return {
        f"bm25_en_{unit}"
        for unit in UNITS
        if not translations and meta["counts"]["corpus_translation"][unit]["changed"] == 0
    }


def _report(aggregates, controls, effects=None):
    for row in aggregates:
        method = row["method"]
        if effects is not None:
            arm = effects.get(method, {})
            row.update(
                fallback_units=arm.get("fallback_units"),
                indexed_units=arm.get("units"),
                fallback_unit_fraction=arm.get("unit_fraction"),
                fallback_fragments=arm.get("fallback_fragments"),
                fragment_occurrences=arm.get("fragments"),
                fallback_fragment_fraction=arm.get("fragment_fraction"),
            )
        row["identity_control_for"] = method.replace("bm25_en_", "bm25_") if method in controls else ""
    return tsv(aggregates)


def evaluate(index: Path, root=ROOT):
    source = inputs(root)
    index = checked_dir(root, index, "build")
    hashes = {"source": source, "index": digest(index / "index.json")}
    with run(root, "evaluate", {"index": index.name, **PARAMETERS}, hashes) as folder:
        meta, items, queries, gold, translations = _load(root, index, source)
        rankings, gpu = neural_rankings(index, items, queries)
        write(folder / "gpu.json", gpu)
        controls = _controls(meta, translations)
        indices = lexical_indices(index, items)
        rankings.update({method: {} for method in LEXICAL})
        for qid, query in queries.items():
            results = lexical_rankings(indices, items, query, translations.get(qid, query))
            for control in controls:
                require(
                    results[control] == results[control.replace("bm25_en_", "bm25_")],
                    "Unchanged corpus control failed",
                )
            for method, hits in results.items():
                rankings[method][qid] = hits
        with (folder / "responses.jsonl").open("x", encoding="utf-8") as out:
            decision, aggregates, contrasts = evaluate_rankings(
                rankings, gold, lambda record: out.write(encode(record) + "\n")
            )
        write(folder / "decision.json", decision)
        write(folder / "coverage.json", meta["counts"])
        with (folder / "paired.tsv").open("x", encoding="utf-8") as out:
            out.write(_report(contrasts, controls))
        with (folder / "scores.tsv").open("x", encoding="utf-8") as out:
            out.write(_report(aggregates, controls, meta["counts"]["fallback_by_arm"]))
        require(inputs(root) == source, "Inputs changed during evaluation")
    return folder


def _publish(target, frozen, table):
    """The lock is linked last. Existing files are never replaced."""
    lock, results = target / "FROZEN.yaml", target / "dev_results.tsv"
    if lock.exists() or results.exists():
        raise FileExistsError("P2 release already exists")
    with TemporaryDirectory(dir=target) as folder:
        staged = Path(folder)
        write(staged / lock.name, frozen)  # JSON is a YAML 1.2 subset.
        (staged / results.name).write_text(table, encoding="utf-8")
        os.link(staged / results.name, results)
        try:
            os.link(staged / lock.name, lock)
        except BaseException:
            if results.samefile(staged / results.name):
                results.unlink()
            raise


def freeze(evaluation: Path, root=ROOT):
    evaluation = checked_dir(root, evaluation, "runs")
    source = inputs(root)
    hashes = {"source": source, "evaluation": digest(evaluation / "manifest.json")}
    with run(root, "freeze", {"evaluation": evaluation.name, **PARAMETERS}, hashes) as folder:
        manifest = _check_run(evaluation, "evaluate")
        require(manifest["inputs_sha256"]["source"] == source, "Evaluation inputs changed")
        index = checked_dir(root, root / "build" / manifest["parameters"]["index"], "build")
        verify(index / "index.json", manifest["inputs_sha256"]["index"])
        meta, items, queries, gold, translations = _load(root, index, source)
        gpu = {
            family + "-" + modality: check_worker(index, family, modality, items, queries)
            for family in MODELS
            for modality in MODALITIES
        }
        require(gpu == read(evaluation / "gpu.json"), "GPU artifacts changed after evaluation")
        controls = _controls(meta, translations)
        scores = {}
        for record in rows(evaluation / "responses.jsonl"):
            qid = record["question_id"]
            observed = scores.setdefault(record["method"], {})
            require(qid not in observed and record["family_id"] == gold[qid].family, "Unpaired record")
            observed[qid] = record["metrics"]
        decision, aggregates, contrasts = decide(scores, gold)
        require(
            _report(contrasts, controls) == (evaluation / "paired.tsv").read_text(encoding="utf-8"),
            "Paired contrast replay mismatch",
        )
        report = _report(aggregates, controls, meta["counts"]["fallback_by_arm"])
        require(decision == read(evaluation / "decision.json"), "Decision replay mismatch")
        require(report == (evaluation / "scores.tsv").read_text(encoding="utf-8"), "Metric replay mismatch")
        frozen = {
            "schema": "cardiocite-p2-freeze-v1",
            "phase": "dev",
            "run_id": evaluation.name,
            "freeze_run": folder.name,
            "evaluation_manifest_sha256": hashes["evaluation"],
            "index": str(index.relative_to(root)),
            "index_sha256": manifest["inputs_sha256"]["index"],
            "inputs_sha256": source,
            "dev_results_sha256": digest(evaluation / "scores.tsv"),
            "paired_sha256": digest(evaluation / "paired.tsv"),
            "parameters": PARAMETERS,
            "gpu": gpu,
            "versions": meta["versions"],
            "selected": decision["selected"],
            "channels": decision["channels"],
            "translation_identity": len(controls) == len(UNITS),
            "identity_controls": sorted(controls),
            "counts": meta["counts"],
        }
        frozen["integrity_sha256"] = stamp(frozen)
        write(folder / "frozen.json", frozen)
        _publish(root / "retrieval", frozen, report)
    return frozen
