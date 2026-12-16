"""Private temporary P2 replica with two synthetic families. No real model or input."""

import csv
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

from step2.s1_search_models.embedding_worker import get_model_spec, worker
from step2.s2_text_search import contextual_prefix as enrichment
from step2.shared import records
from step2.shared.records import (
    CATALOG,
    DB,
    DEV,
    LOCK,
    LOCK_KEY,
    PROTOCOL,
    ROOT,
    SIDECAR,
    digest,
    encode,
    read,
    write_rows,
)


def synthetic_revision(monkeypatch, commit="c" * 40):
    """Provide the fictional source revision for the P2 writer, even in an extracted ZIP."""

    def revision(command, *, cwd, text):
        assert command == ["git", "rev-parse", "HEAD"] and cwd == ROOT and text
        return commit + "\n"

    # Scope the substitute to this writer and fixture. Other subprocess calls stay real.
    monkeypatch.setattr(records, "subprocess", SimpleNamespace(check_output=revision))


def _insert(db, table, **row):
    columns = ",".join(row)
    marks = ",".join("?" * len(row))
    db.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", tuple(row.values()))


def _populate(root):
    evidence = {}
    with closing(sqlite3.connect(root / DB)) as db:
        db.executescript((ROOT / "step1/s5_corpus_structure/schema.sql").read_text())
        for family in ("a", "b"):
            doc = family * 64
            _insert(
                db,
                "families",
                family_id=family,
                label=family,
                basis="mock",
                doc_count=1,
                page_count=8,
                rationale="synthetic",
            )
            _insert(
                db,
                "documents",
                doc_id=doc,
                family_id=family,
                type="other",
                doc_role="main",
                lang="en",
                page_count=8,
                source_sha256=doc,
                source_page_start=1,
                source_page_end=8,
                is_split=0,
                pdf_relpath=f"data/{doc}.pdf",
            )
            for number in range(1, 9):
                pid = f"{doc}_p{number:04d}"
                marker = f"tag{family}{1 if number == 8 else number}"
                image_path = f"data/images/{pid}.webp"
                (root / image_path).write_bytes(marker.encode())
                sha = digest(root / image_path)
                _insert(
                    db,
                    "pages",
                    page_id=pid,
                    doc_id=doc,
                    page_num=number,
                    image_sha256=sha,
                    rendered_sha256=sha,
                    width_px=100,
                    height_px=100,
                    image_relpath=image_path,
                    source_sha256=doc,
                    source_page_num=number,
                    source_page_id=pid,
                )
                crop = f"build/figures/{pid}.png"
                (root / crop).write_bytes(("crop" + marker).encode())
                fig = {"file": crop, "caption": marker + " diagram", "box": [10, 10, 40, 40]}
                content = marker + "\n\n<table><tr><td>12,5%</td></tr></table>"
                _insert(
                    db,
                    "page_ocr",
                    page_id=pid,
                    content_md=content if number != 7 else "",
                    figures=encode([fig]) if number != 7 else "[]",
                    section_path='["Chapter"]',
                )
                evidence[family, number] = {
                    "page_id": pid,
                    "image_sha256": sha,
                    "image": image_path,
                    "box": [12, 12, 30, 30] if family == "b" else [60, 60, 90, 90],
                }
        db.commit()
        for filename in CATALOG:
            table = Path(filename).stem
            with (root / filename).open("w", encoding="utf-8", newline="") as out:
                data = db.execute(f"SELECT * FROM {table}")
                writer = csv.writer(out, delimiter="\t")
                writer.writerow([d[0] for d in data.description])
                writer.writerows(data)
    questions = []
    for qid, family, source in [
        ("q1", "a", [1, 8]),
        ("q2", "b", [1]),
        ("q3", "a", [1, 3]),
        ("gap", "b", []),
    ]:
        question = " ".join(dict.fromkeys(f"tag{family}{1 if i == 8 else i}" for i in source)) or "missing"
        questions.append(
            {
                "question_id": qid,
                "question": question,
                "family_id": family if source else None,
                "reference": "PRIVATE",
                "answerable": bool(source),
                "criteria": ["PRIVATE"],
                "audience": "expert",
                "evidence": [evidence[family, i] for i in source],
                "hops": 2 if qid == "q3" else 1,
            }
        )
    write_rows(root / DEV, questions)
    # The locked holdout intentionally does not exist in this workspace.
    locked = "".join(f"{digest(root / file)}  {LOCK_KEY[file]}\n" for file in (DEV, *CATALOG))
    (root / LOCK).write_text(locked + "a" * 64 + "  benchmark/test.jsonl\n")
    (root / PROTOCOL).write_text("Synthetic protocol.")
    (root / SIDECAR).write_text(f"{digest(root / PROTOCOL)}  {PROTOCOL}\n")


@pytest.fixture
def project(monkeypatch):
    synthetic_revision(monkeypatch)
    staging = ROOT / "build"
    staging.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="search-test-", dir=staging) as tmp:
        root = Path(tmp)
        for directory in (
            "step1/s6_question_set",
            "step1/s1_split_dedup",
            "step1/s2_document_families",
            "protocols",
            "build/corpus",
            "data/images",
            "build/figures",
            "step2/s4_combined_search",
        ):
            (root / directory).mkdir(parents=True)
        _populate(root)

        def synthetic_context(_, job):
            assert job.task == "context"
            assert "PRIVATE" not in encode(job.body()) and "question" not in job.payload
            return "test-revision", encode({"outputs": ["Synthetic scope."] * job.count})

        monkeypatch.setattr(enrichment, "_remote", synthetic_context)
        monkeypatch.setattr(enrichment, "_check_router_revision", lambda: None)
        yield root


class _ConstantVectors:
    """Trivial basis vectors for exercising the worker artifact contract without inference."""

    def __init__(self, model, **_):
        self.spec = get_model_spec(model)
        self.inference_dtype = "bfloat16"
        self.device_info = SimpleNamespace(
            device="cuda:0",
            device_index=0,
            gpu_name="synthetic",
            compute_capability="mock",
            vram_total_bytes=0,
            cuda_version="mock",
            bf16_supported=True,
        )

    def vectors(self, values, batch_size, **_):
        matrix = np.zeros((len(values), self.spec.embedding_dim), dtype=np.float32)
        matrix[:, 0] = 1.0
        data = matrix if self.spec.family == "dense" else [v[None, :] for v in matrix]
        return data, batch_size, 0

    encode_queries = vectors
    encode_image_documents = vectors
    encode_text_documents = vectors

    def close(self):
        pass


@pytest.fixture
def indexed(project, monkeypatch):
    from step2.s4_combined_search.run_comparison import prepare

    index = prepare(project, max_calls=32)
    for name in (
        "seed_everything",
        "reset_cuda_peak_stats",
        "cleanup_cuda_memory",
        "collect_runtime_versions",
    ):
        monkeypatch.setattr(worker, name, lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        worker,
        "read_cuda_peak_stats",
        lambda _: {"peak_vram_allocated_bytes": 0, "peak_vram_reserved_bytes": 0},
    )
    for name, command in read(index / "gpu_jobs.json").items():
        args = worker._build_parser().parse_args(command[3:])
        assert project / args.output_dir == index / "gpu" / name
        worker.run_embedding_job(
            model_key=args.model,
            corpus_jsonl=project / args.corpus,
            output_dir=project / args.output_dir,
            query_jsonl=project / args.queries,
            modality=args.modality,
            image_root=project,
            attn_implementation=args.attn,
            query_batch_size=args.query_batch_size,
            top_k=args.top_k,
            seed=args.seed,
            backend_factory=_ConstantVectors,
            use_cuda_scoring=False,
            shard_size=9,
        )
    return index
