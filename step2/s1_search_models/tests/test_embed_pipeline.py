"""Offline tests for the CUDA worker, text and image channels using deterministic test doubles."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image

from step2.s1_search_models.embedding_worker.backends import EmbeddingBackend, _load_rgb_images
from step2.s1_search_models.embedding_worker.cuda_utils import (
    CudaDeviceInfo,
    CudaRequiredError,
    require_cuda,
    run_with_oom_backoff,
)
from step2.s1_search_models.embedding_worker.io_schema import (
    detect_corpus_modality,
    load_image_jsonl,
    load_text_jsonl,
    read_rankings_jsonl,
    resolve_relative_image_path,
)
from step2.s1_search_models.embedding_worker.models import (
    NEMOTRON_MODEL_KEY,
    PPLX_LATE_MODEL_KEY,
    get_model_spec,
)
from step2.s1_search_models.embedding_worker.scoring import (
    EMPTY_DOCUMENT_SCORE,
    _pack_chunk_ranges,
    rank_scores_row,
    score_dense_numpy,
    score_indices,
    score_maxsim_numpy,
)
from step2.s1_search_models.embedding_worker.storage import (
    IntegrityError,
    load_embedding_index,
    pack_ragged_token_list,
)
from step2.s1_search_models.embedding_worker.worker import main as worker_main
from step2.s1_search_models.embedding_worker.worker import run_embedding_job, verify_run_dir
from step2.s2_text_search.text_embedding_channel import (
    TextEmbeddingChannel,
    run_text_embedding_channel,
)
from step2.s2_text_search.text_embedding_channel import load_rankings as load_text_rankings
from step2.s3_figure_search.image_embedding_channel import (
    ImageEmbeddingChannel,
    run_image_embedding_channel,
)
from step2.s3_figure_search.image_embedding_channel import load_rankings as load_image_rankings

REPO_ROOT = Path(__file__).resolve().parents[3]


def _det_unit_vector(seed_str: str, dim: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(seed_str.encode("utf-8")).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec


def _det_token_matrix(seed_str: str, num_tokens: int, dim: int) -> np.ndarray:
    if num_tokens == 0:
        return np.zeros((0, dim), dtype=np.float32)
    seed = int.from_bytes(hashlib.sha256(seed_str.encode("utf-8")).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((num_tokens, dim)).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / norms


class _FakeCudaBackend(EmbeddingBackend):
    """Deterministic encoder for end-to-end tests without a GPU."""

    def __init__(
        self,
        model_key: str,
        *,
        device: str = "cuda:0",
        dtype: str | None = None,
        attn_implementation: str = "auto",
        empty_doc_marker: str = "__EMPTY_PUNCT_ONLY__",
        **_: Any,
    ) -> None:
        if not device.startswith("cuda"):
            raise CudaRequiredError(f"Mock backend requires a CUDA device, got {device}")
        self.spec = get_model_spec(model_key)
        self.device_info = CudaDeviceInfo(
            device="cuda:0",
            device_index=0,
            gpu_name="Mock NVIDIA L40S 48GB",
            compute_capability="8.9",
            vram_total_bytes=48 * 1024**3,
            cuda_version="12.8",
            torch_version="2.15.0",
            bf16_supported=True,
        )
        self.inference_dtype = dtype or self.spec.default_inference_dtype
        self.attn_implementation = (
            "flash_attention_2" if attn_implementation == "auto" else attn_implementation
        )
        self.empty_doc_marker = empty_doc_marker
        self.encode_calls: list[tuple[str, int]] = []
        self.closed = False

    def encode_queries(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[np.ndarray | list[np.ndarray], int, int]:
        self.encode_calls.append(("query", len(texts)))
        if self.spec.family == "dense":
            arr = np.stack([_det_unit_vector(f"q:{t}", self.spec.embedding_dim) for t in texts], axis=0)
            return arr, batch_size, 0
        mats = [_det_token_matrix(f"q:{t}", 4 + (len(t) % 5), self.spec.embedding_dim) for t in texts]
        return mats, batch_size, 0

    def encode_text_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[np.ndarray | list[np.ndarray], int, int]:
        self.encode_calls.append(("text_doc", len(texts)))
        if self.spec.family == "dense":
            # Identical underlying text must give the highest score.
            arr = np.stack(
                [
                    _det_unit_vector(
                        f"q:{t}" if t.startswith("MATCH:") else f"d:{t}", self.spec.embedding_dim
                    )
                    for t in texts
                ],
                axis=0,
            )
            return arr, batch_size, 0
        mats: list[np.ndarray] = []
        for t in texts:
            if t == self.empty_doc_marker:
                mats.append(_det_token_matrix("empty", 0, self.spec.embedding_dim))
            elif t.startswith("MATCH:"):
                mats.append(_det_token_matrix(f"q:{t}", 4 + (len(t) % 5), self.spec.embedding_dim))
            else:
                mats.append(_det_token_matrix(f"d:{t}", 6 + (len(t) % 7), self.spec.embedding_dim))
        return mats, batch_size, 0

    def encode_image_documents(
        self,
        image_paths: Sequence[Path],
        *,
        batch_size: int,
        allow_oom_backoff: bool = True,
    ) -> tuple[np.ndarray | list[np.ndarray], int, int]:
        self.encode_calls.append(("image_doc", len(image_paths)))
        # Use Pillow to open real RGB, RGBA and WebP files.
        imgs = _load_rgb_images(image_paths)
        try:
            keys = [
                f"img:{p.name}:{im.size[0]}x{im.size[1]}:{hashlib.sha256(p.read_bytes()).hexdigest()[:12]}"
                for p, im in zip(image_paths, imgs)
            ]
        finally:
            for im in imgs:
                im.close()
        if self.spec.family == "dense":
            arr = np.stack([_det_unit_vector(k, self.spec.embedding_dim) for k in keys], axis=0)
            return arr, batch_size, 0
        mats = [_det_token_matrix(k, 10 + (idx % 6), self.spec.embedding_dim) for idx, k in enumerate(keys)]
        return mats, batch_size, 0

    def close(self) -> None:
        self.closed = True


class TestModelRegistryAndCudaEnforcement(unittest.TestCase):
    def test_pinned_model_registry_specs(self) -> None:
        nemotron = get_model_spec("nemotron-3.5-embed-8b")
        self.assertEqual(nemotron.hf_repo_id, "nvidia/Nemotron-3.5-Embed-8B-BF16")
        self.assertEqual(len(nemotron.hf_revision), 40)
        self.assertEqual(nemotron.embedding_dim, 4096)
        self.assertEqual(nemotron.similarity_fn, "cosine")
        self.assertEqual(nemotron.query_prompt, "query: ")
        self.assertEqual(nemotron.document_prompt, "passage: ")
        self.assertEqual(nemotron.license_name, "OpenMDW-1.1")
        self.assertEqual(nemotron.default_image_longest_edge, 1120)
        self.assertEqual(nemotron.max_image_longest_edge, 1540)

        pplx = get_model_spec("pplx-embed-v2-late-9b")
        self.assertEqual(pplx.hf_repo_id, "perplexity-ai/pplx-embed-v2-late-9b")
        self.assertEqual(len(pplx.hf_revision), 40)
        self.assertEqual(pplx.embedding_dim, 128)
        self.assertEqual(pplx.similarity_fn, "maxsim")
        self.assertEqual(pplx.mode, "symmetric_9b_9b")
        self.assertEqual(pplx.query_prompt, "[Q] ")
        self.assertEqual(pplx.document_prompt, "[D] ")
        self.assertEqual(pplx.license_name, "MIT")
        self.assertFalse(pplx.supports_mixed_image_text)

        self.assertEqual(get_model_spec("nvidia/Nemotron-3.5-Embed-8B-BF16").key, NEMOTRON_MODEL_KEY)
        self.assertEqual(get_model_spec("perplexity-ai/pplx-embed-v2-late-9b").key, PPLX_LATE_MODEL_KEY)
        with self.assertRaises(ValueError):
            get_model_spec("closed-api-model")

    def test_cuda_mandatory_rejects_cpu_and_missing_cuda(self) -> None:
        for bad_device in ("cpu", "mps", "", "cuda:-1", "cuda:abc"):
            with self.assertRaises(CudaRequiredError):
                require_cuda(bad_device)

        # Exercise both failure modes even on a workstation with a working GPU.
        with patch.dict("sys.modules", {"torch": None}), self.assertRaises(CudaRequiredError):
            require_cuda("cuda:0")
        with patch("step2.s1_search_models.embedding_worker.cuda_utils._import_torch") as load:
            load.return_value.cuda.is_available.return_value = False
            with self.assertRaises(CudaRequiredError):
                require_cuda("cuda:0")
            load.return_value.cuda.is_available.assert_called_once_with()

        self.assertEqual(worker_main(["preflight", "--device", "cpu"]), 10)


class TestInputSchemaAndRelativeImagePaths(unittest.TestCase):
    def test_text_jsonl_validation_and_mixed_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "docs.jsonl"
            p.write_text(
                '{"id":"d1","text":"ESC Heart Failure LVEF <= 40%"}\n'
                '{"id":"d2","text":"Class I Level A recommendation"}\n',
                encoding="utf-8",
            )
            self.assertEqual(detect_corpus_modality(p), "text")
            recs = load_text_jsonl(p)
            self.assertEqual([r.id for r in recs], ["d1", "d2"])

            # Duplicate identifier
            p_dup = Path(tmp) / "dup.jsonl"
            p_dup.write_text('{"id":"d1","text":"a"}\n{"id":"d1","text":"b"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_text_jsonl(p_dup)

            # Mixed modalities
            p_mix = Path(tmp) / "mix.jsonl"
            p_mix.write_text('{"id":"d1","text":"a","image":"img.png"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                detect_corpus_modality(p_mix)
            with self.assertRaises(ValueError):
                load_text_jsonl(p_mix)

    def test_image_relative_path_security(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "workspace"
            img_dir = root / "imgs"
            img_dir.mkdir(parents=True)
            img_file = img_dir / "page1.png"
            Image.new("RGBA", (32, 32), (255, 0, 0, 128)).save(img_file)

            resolved = resolve_relative_image_path("imgs/page1.png", root)
            self.assertEqual(resolved, img_file.resolve())

            # Absolute path
            with self.assertRaises(ValueError):
                resolve_relative_image_path(str(img_file), root)

            # Parent directory traversal
            with self.assertRaises(ValueError):
                resolve_relative_image_path("../outside.png", root)

            # Missing file
            with self.assertRaises(FileNotFoundError):
                resolve_relative_image_path("imgs/missing.png", root)

            # Text and image on the same JSONL line
            jsonl = root / "images.jsonl"
            jsonl.write_text('{"id":"p1","image":"imgs/page1.png","text":"verboten"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_image_jsonl(jsonl, root)


class TestOomBackoff(unittest.TestCase):
    def test_oom_halves_batch_size_and_preserves_order(self) -> None:
        items = list(range(11))
        events: list[tuple[int, int]] = []

        def flaky_encode(batch: Sequence[int]) -> list[int]:
            if len(batch) > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return [x * 10 for x in batch]

        out, final_bs, retries = run_with_oom_backoff(
            items,
            8,
            flaky_encode,
            allow_backoff=True,
            on_oom=lambda old_bs, new_bs, _: events.append((old_bs, new_bs)),
        )
        self.assertEqual(out, [x * 10 for x in items])
        self.assertEqual(final_bs, 2)
        self.assertEqual(retries, 2)
        self.assertEqual(events, [(8, 4), (4, 2)])

    def test_oom_at_batch_size_1_raises_cleanly(self) -> None:
        def always_oom(_: Sequence[int]) -> list[int]:
            raise RuntimeError("CUDA out of memory")

        with self.assertRaises(RuntimeError):
            run_with_oom_backoff([1, 2], 1, always_oom, allow_backoff=True)


class TestScoringExactness(unittest.TestCase):
    def test_dense_cosine_exact_and_deterministic_ties(self) -> None:
        q = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        d = np.array(
            [
                [0.5, 0.5, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 0.5, 0.0],
            ],
            dtype=np.float32,
        )
        scores = score_dense_numpy(q, d, corpus_chunk_size=2)
        np.testing.assert_allclose(scores, np.array([[0.5, 1.0, 0.5]], dtype=np.float32), atol=1e-6)

        hits = rank_scores_row(scores[0], ["doc_b", "doc_top", "doc_a"], top_k=0)
        # doc_top scores 1.0. Alphabetical order resolves the tie between doc_a and doc_b.
        self.assertEqual([h.id for h in hits], ["doc_top", "doc_a", "doc_b"])
        self.assertEqual([h.rank for h in hits], [1, 2, 3])

    def test_maxsim_exact_parity_with_empty_doc_and_negatives(self) -> None:
        rng = np.random.default_rng(123)
        q0 = rng.standard_normal((5, 16)).astype(np.float32)
        q0 /= np.linalg.norm(q0, axis=1, keepdims=True)
        q1 = np.zeros((3, 16), dtype=np.float32)
        q1[:, 0] = 1.0  # Alle Query-Tokens zeigen in +e_0
        q_list = [q0, q1]

        d0 = rng.standard_normal((9, 16)).astype(np.float32)
        d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
        d1 = np.zeros((0, 16), dtype=np.float32)  # Leeres Dokument (MultiVectorMask)
        d2 = np.zeros((2, 16), dtype=np.float32)
        d2[:, 0] = -1.0  # All doc tokens point along -e_0 -> exactly -1.0 against q1!
        d_list = [d0, d1, d2]

        q_tok, q_off = pack_ragged_token_list(q_list, 16, "float32")
        d_tok, d_off = pack_ragged_token_list(d_list, 16, "float32")

        got = score_maxsim_numpy(q_tok, q_off, d_tok, d_off)

        # Exhaustive reference calculation
        expected = np.zeros((2, 3), dtype=np.float32)
        for i, qm in enumerate(q_list):
            for j, dm in enumerate(d_list):
                if dm.shape[0] == 0:
                    expected[i, j] = EMPTY_DOCUMENT_SCORE
                else:
                    expected[i, j] = float((qm @ dm.T).max(axis=1).sum())

        np.testing.assert_allclose(got, expected, atol=1e-5)
        self.assertEqual(got[0, 1], EMPTY_DOCUMENT_SCORE)
        self.assertAlmostEqual(float(got[1, 2]), -3.0, places=5)

    def test_pack_chunk_ranges_invariants(self) -> None:
        lengths = np.array([100, 1500, 200, 50, 900, 0, 300], dtype=np.int64)
        ranges = _pack_chunk_ranges(lengths, q_count=4, q_max_len=16, dim=128, element_budget=150_000)
        self.assertGreaterEqual(len(ranges), 2)
        covered: list[int] = []
        for s, e in ranges:
            self.assertLess(s, e)
            covered.extend(range(s, e))
        self.assertEqual(covered, list(range(len(lengths))))


class TestEndToEndShardedResumeAndChannels(unittest.TestCase):
    def test_nemotron_text_e2e_resume_corruption_and_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus_jsonl = tmp_path / "corpus_text.jsonl"
            query_jsonl = tmp_path / "queries.jsonl"
            out_dir = tmp_path / "embed-nemotron-text"

            docs = [
                {"id": "p01", "text": "ACE-I is recommended for HFrEF Class I Level A."},
                {"id": "p02", "text": "MATCH:target_query_1"},
                {"id": "p03", "text": "Dapagliflozin or empagliflozin in HFrEF."},
                {"id": "p04", "text": "MATCH:target_query_2"},
                {"id": "p05", "text": "ICD primary prevention LVEF <= 35%."},
            ]
            queries = [
                {"id": "q1", "text": "MATCH:target_query_1"},
                {"id": "q2", "text": "MATCH:target_query_2"},
            ]
            corpus_jsonl.write_text("\n".join(json.dumps(x) for x in docs) + "\n", encoding="utf-8")
            query_jsonl.write_text("\n".join(json.dumps(x) for x in queries) + "\n", encoding="utf-8")

            backends_created: list[_FakeCudaBackend] = []

            def factory(model_key: str, **kwargs: Any) -> _FakeCudaBackend:
                b = _FakeCudaBackend(model_key, **kwargs)
                backends_created.append(b)
                return b

            manifest = run_text_embedding_channel(
                model_key=NEMOTRON_MODEL_KEY,
                corpus_jsonl=corpus_jsonl,
                query_jsonl=query_jsonl,
                output_dir=out_dir,
                batch_size=2,
                shard_size=2,
                top_k=0,
                save_score_matrix=True,
                backend_factory=factory,
                use_cuda_scoring=False,
            )

            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["resume"]["corpus_shards_total"], 3)
            self.assertEqual(manifest["resume"]["corpus_shards_computed"], 3)
            self.assertEqual(manifest["resume"]["corpus_shards_resumed"], 0)
            self.assertNotIn("cost", json.dumps(manifest).lower())

            # Verify the full output directory.
            ver = verify_run_dir(out_dir)
            self.assertEqual(ver["status"], "ok")

            # Check exact rankings.
            rankings = load_text_rankings(out_dir / "rankings.jsonl")
            self.assertEqual(len(rankings), 2)
            self.assertEqual(rankings[0].query_id, "q1")
            self.assertEqual(rankings[0].hits[0].id, "p02")
            self.assertAlmostEqual(rankings[0].hits[0].score, 1.0, places=5)
            self.assertEqual(rankings[1].hits[0].id, "p04")
            self.assertEqual(len(rankings[0].hits), 5)

            # Live text retrieval must return the order stored in rankings.jsonl.
            with TextEmbeddingChannel(out_dir / "corpus", backend_factory=factory) as ch:
                pre_hits = ch.search_precomputed_query("q1", out_dir / "queries", top_k=5)
                self.assertEqual([h.id for h in pre_hits], [h.id for h in rankings[0].hits])
                for a, b in zip(pre_hits, rankings[0].hits):
                    self.assertAlmostEqual(a.score, b.score, places=5)

                live_hits = ch.search("MATCH:target_query_2", top_k=3, use_cuda_scoring=False)
                self.assertEqual(live_hits[0].id, "p04")
                self.assertAlmostEqual(live_hits[0].score, 1.0, places=5)

            # The image channel must reject the text index.
            with self.assertRaises(ValueError):
                ImageEmbeddingChannel(out_dir / "corpus")

            # A complete index must resume without any new encoding.
            manifest2 = run_embedding_job(
                model_key=NEMOTRON_MODEL_KEY,
                corpus_jsonl=corpus_jsonl,
                query_jsonl=query_jsonl,
                output_dir=out_dir,
                batch_size=2,
                shard_size=2,
                top_k=0,
                backend_factory=factory,
                use_cuda_scoring=False,
            )
            self.assertEqual(manifest2["resume"]["corpus_shards_resumed"], 3)
            self.assertEqual(manifest2["resume"]["corpus_shards_computed"], 0)
            self.assertEqual(backends_created[-1].encode_calls, [])

            # Simulate an interruption by replacing the second shard with an unfinished .tmp file.
            shard2 = out_dir / "shards" / "document" / "shard_00002"
            shutil.rmtree(shard2)
            shard2.mkdir(parents=True)
            (shard2 / ".embeddings.npy.stale.tmp").write_bytes(b"partial")

            manifest3 = run_embedding_job(
                model_key=NEMOTRON_MODEL_KEY,
                corpus_jsonl=corpus_jsonl,
                query_jsonl=query_jsonl,
                output_dir=out_dir,
                batch_size=2,
                shard_size=2,
                top_k=0,
                backend_factory=factory,
                use_cuda_scoring=False,
            )
            self.assertEqual(manifest3["resume"]["corpus_shards_resumed"], 2)
            self.assertEqual(manifest3["resume"]["corpus_shards_computed"], 1)

            # A damaged shard fails strict checks until recomputed explicitly.
            emb_shard0 = out_dir / "shards" / "document" / "shard_00000" / "embeddings.npy"
            raw = bytearray(emb_shard0.read_bytes())
            raw[-1] ^= 0xFF
            emb_shard0.write_bytes(bytes(raw))

            with self.assertRaises(IntegrityError):
                run_embedding_job(
                    model_key=NEMOTRON_MODEL_KEY,
                    corpus_jsonl=corpus_jsonl,
                    query_jsonl=query_jsonl,
                    output_dir=out_dir,
                    batch_size=2,
                    shard_size=2,
                    backend_factory=factory,
                    use_cuda_scoring=False,
                )

            manifest4 = run_embedding_job(
                model_key=NEMOTRON_MODEL_KEY,
                corpus_jsonl=corpus_jsonl,
                query_jsonl=query_jsonl,
                output_dir=out_dir,
                batch_size=2,
                shard_size=2,
                recompute_corrupted=True,
                backend_factory=factory,
                use_cuda_scoring=False,
            )
            self.assertEqual(manifest4["resume"]["corpus_shards_resumed"], 2)
            self.assertEqual(manifest4["resume"]["corpus_shards_computed"], 1)
            self.assertEqual(verify_run_dir(out_dir)["status"], "ok")

            # Only stored vectors can be scored on CPU. Inference still requires CUDA.
            self.assertEqual(worker_main(["verify", "--run-dir", str(out_dir)]), 0)
            cli_rankings_out = tmp_path / "cli_rankings.jsonl"
            self.assertEqual(
                worker_main(
                    [
                        "score",
                        "--corpus-index",
                        str(out_dir / "corpus"),
                        "--query-index",
                        str(out_dir / "queries"),
                        "--rankings-out",
                        str(cli_rankings_out),
                        "--allow-cpu-scoring",
                    ]
                ),
                0,
            )
            self.assertEqual(
                read_rankings_jsonl(cli_rankings_out),
                read_rankings_jsonl(out_dir / "rankings.jsonl"),
            )
            self.assertEqual(
                worker_main(
                    [
                        "run",
                        "--model",
                        NEMOTRON_MODEL_KEY,
                        "--corpus",
                        str(corpus_jsonl),
                        "--output-dir",
                        str(tmp_path / "cpu_denied"),
                        "--device",
                        "cpu",
                    ]
                ),
                10,
            )

    def test_pplx_late_9b_symmetric_image_and_empty_doc_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_root = tmp_path / "img_root"
            (img_root / "pages").mkdir(parents=True)
            for idx, mode in enumerate(("RGB", "RGBA", "L")):
                img = Image.new(
                    mode,
                    (48 + idx * 8, 64),
                    color=(10 + idx * 30,) * (3 if mode == "RGB" else 4) if mode != "L" else 120,
                )
                img.save(img_root / "pages" / f"p{idx}.webp", format="WEBP")

            img_jsonl = tmp_path / "pages_images.jsonl"
            img_jsonl.write_text(
                "\n".join(json.dumps({"id": f"page_{i}", "image": f"pages/p{i}.webp"}) for i in range(3))
                + "\n",
                encoding="utf-8",
            )
            q_jsonl = tmp_path / "queries.jsonl"
            q_jsonl.write_text(
                json.dumps({"id": "q_fig", "text": "Therapeutic algorithm HFrEF Class I"}) + "\n",
                encoding="utf-8",
            )

            out_img = tmp_path / "embed-pplx-images"

            def factory(model_key: str, **kwargs: Any) -> _FakeCudaBackend:
                return _FakeCudaBackend(model_key, **kwargs)

            manifest = run_image_embedding_channel(
                model_key=PPLX_LATE_MODEL_KEY,
                corpus_jsonl=img_jsonl,
                image_root=img_root,
                query_jsonl=q_jsonl,
                output_dir=out_img,
                storage_dtype="float16",
                batch_size=2,
                shard_size=2,
                top_k=0,
                backend_factory=factory,
                use_cuda_scoring=False,
            )
            self.assertEqual(manifest["model"]["mode"], "symmetric_9b_9b")
            self.assertEqual(manifest["model"]["similarity_fn"], "maxsim")
            self.assertEqual(verify_run_dir(out_img)["status"], "ok")

            rankings = load_image_rankings(out_img / "rankings.jsonl")
            self.assertEqual(len(rankings), 1)
            self.assertEqual(rankings[0].modality, "image")
            self.assertEqual(len(rankings[0].hits), 3)

            with ImageEmbeddingChannel(out_img / "corpus", backend_factory=factory) as ch:
                pre_hits = ch.search_precomputed_query("q_fig", out_img / "queries", top_k=3)
                self.assertEqual([h.id for h in pre_hits], [h.id for h in rankings[0].hits])
                for a, b in zip(pre_hits, rankings[0].hits):
                    self.assertAlmostEqual(a.score, b.score, places=4)

            # The text channel must reject the image index.
            with self.assertRaises(ValueError):
                TextEmbeddingChannel(out_img / "corpus")

            # A modified image must stop resumption at the digest check.
            Image.new("RGB", (48, 64), (0, 255, 0)).save(img_root / "pages" / "p0.webp", format="WEBP")
            with self.assertRaises(IntegrityError):
                run_image_embedding_channel(
                    model_key=PPLX_LATE_MODEL_KEY,
                    corpus_jsonl=img_jsonl,
                    image_root=img_root,
                    query_jsonl=q_jsonl,
                    output_dir=out_img,
                    storage_dtype="float16",
                    batch_size=2,
                    shard_size=2,
                    backend_factory=factory,
                    use_cuda_scoring=False,
                )

            # Empty document after MultiVectorMask
            text_jsonl = tmp_path / "punct.jsonl"
            text_jsonl.write_text(
                json.dumps({"id": "d_ok", "text": "MATCH:q_punct"})
                + "\n"
                + json.dumps({"id": "d_empty", "text": "__EMPTY_PUNCT_ONLY__"})
                + "\n",
                encoding="utf-8",
            )
            q_punct = tmp_path / "q_punct.jsonl"
            q_punct.write_text(json.dumps({"id": "qp", "text": "MATCH:q_punct"}) + "\n", encoding="utf-8")
            out_txt = tmp_path / "embed-pplx-text"
            run_text_embedding_channel(
                model_key=PPLX_LATE_MODEL_KEY,
                corpus_jsonl=text_jsonl,
                query_jsonl=q_punct,
                output_dir=out_txt,
                storage_dtype="float16",
                batch_size=2,
                shard_size=2,
                backend_factory=factory,
                use_cuda_scoring=False,
            )
            r_txt = read_rankings_jsonl(out_txt / "rankings.jsonl")
            self.assertEqual(r_txt[0].hits[0].id, "d_ok")
            self.assertEqual(r_txt[0].hits[1].id, "d_empty")
            self.assertEqual(r_txt[0].hits[1].score, EMPTY_DOCUMENT_SCORE)

    def test_cross_model_scoring_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus = tmp_path / "c.jsonl"
            queries = tmp_path / "q.jsonl"
            corpus.write_text('{"id":"d1","text":"heart failure"}\n', encoding="utf-8")
            queries.write_text('{"id":"q1","text":"heart failure"}\n', encoding="utf-8")

            def factory(model_key: str, **kwargs: Any) -> _FakeCudaBackend:
                return _FakeCudaBackend(model_key, **kwargs)

            out_a = tmp_path / "a"
            out_b = tmp_path / "b"
            run_embedding_job(
                model_key=NEMOTRON_MODEL_KEY,
                corpus_jsonl=corpus,
                query_jsonl=queries,
                output_dir=out_a,
                backend_factory=factory,
                use_cuda_scoring=False,
            )
            run_embedding_job(
                model_key=PPLX_LATE_MODEL_KEY,
                corpus_jsonl=corpus,
                query_jsonl=queries,
                output_dir=out_b,
                backend_factory=factory,
                use_cuda_scoring=False,
            )
            idx_a = load_embedding_index(out_a / "corpus")
            idx_b = load_embedding_index(out_b / "queries")
            try:
                with self.assertRaises(ValueError):
                    score_indices(idx_b, idx_a, use_cuda=False)
            finally:
                idx_a.close()
                idx_b.close()


# Opt-in switch for the private check against the protected page images. Unset by
# default, so the public suite neither looks for nor touches ``data/``.
PRIVATE_IMAGES_ENV = "CARDIOCITE_PRIVATE_IMAGE_SAMPLE"


class TestReadOnlyRealCorpusImagesAndWorkerSetup(unittest.TestCase):
    def _run_image_sample(self, image_root: Path, relative_images: Sequence[str], work_dir: Path) -> None:
        """Run the image channel on WebP files below ``image_root`` and check them read-only."""
        sources = [image_root / rel for rel in relative_images]
        before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]

        img_jsonl = work_dir / "sample.jsonl"
        img_jsonl.write_text(
            "".join(json.dumps({"id": Path(rel).stem, "image": rel}) + "\n" for rel in relative_images),
            encoding="utf-8",
        )
        q_jsonl = work_dir / "q.jsonl"
        q_jsonl.write_text('{"id":"q_sample","text":"ESC guideline HFrEF"}\n', encoding="utf-8")

        def factory(model_key: str, **kwargs: Any) -> _FakeCudaBackend:
            return _FakeCudaBackend(model_key, **kwargs)

        out_dir = work_dir / "embed-sample"
        manifest = run_image_embedding_channel(
            model_key=PPLX_LATE_MODEL_KEY,
            corpus_jsonl=img_jsonl,
            image_root=image_root,
            query_jsonl=q_jsonl,
            output_dir=out_dir,
            batch_size=1,
            shard_size=1,
            backend_factory=factory,
            use_cuda_scoring=False,
        )
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(verify_run_dir(out_dir)["status"], "ok")
        self.assertEqual(before, [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources])

    def test_readonly_sample_from_synthetic_images_symlink(self) -> None:
        """Use fictional WebP pages behind a symlink that mimics the private data layout."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store_images = tmp_path / "store" / "images"
            store_images.mkdir(parents=True)
            for name, color in (
                ("synthetic_p0001.webp", (200, 30, 30)),
                ("synthetic_p0002.webp", (30, 30, 200)),
            ):
                Image.new("RGB", (48, 64), color).save(store_images / name, format="WEBP", lossless=True)

            image_root = tmp_path / "workspace"
            image_root.mkdir()
            (image_root / "data").symlink_to(tmp_path / "store", target_is_directory=True)

            work_dir = tmp_path / "work"
            work_dir.mkdir()
            self._run_image_sample(
                image_root,
                ["data/images/synthetic_p0001.webp", "data/images/synthetic_p0002.webp"],
                work_dir,
            )

    @unittest.skipUnless(
        os.environ.get(PRIVATE_IMAGES_ENV) == "1",
        f"opt in with {PRIVATE_IMAGES_ENV}=1 on a host with the protected data/images",
    )
    def test_readonly_sample_from_real_data_images_symlink(self) -> None:
        """Require two real page images when the private check is requested."""
        data_images = REPO_ROOT / "data" / "images"
        self.assertTrue(data_images.is_dir(), f"{PRIVATE_IMAGES_ENV}=1 but data/images is missing")
        webps = sorted(data_images.glob("*.webp"))[:2]
        self.assertEqual(len(webps), 2, "The private check requires two WebP files")

        with tempfile.TemporaryDirectory() as tmp:
            self._run_image_sample(REPO_ROOT, [f"data/images/{p.name}" for p in webps], Path(tmp))

    def test_setup_and_requirements_lock_pinned(self) -> None:
        gpu_dir = REPO_ROOT / "step2" / "s1_search_models" / "embedding_worker"
        lock_text = (gpu_dir / "requirements.lock.txt").read_text(encoding="utf-8")
        self.assertIn("transformers==5.20.0", lock_text)
        self.assertIn("sentence-transformers[image]==6.1.0", lock_text)
        self.assertIn("huggingface-hub==1.33.0", lock_text)
        for line in lock_text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            self.assertIn("==", s, f"Unpinned package in requirements.lock.txt {s}")

        setup = gpu_dir / "setup_worker.sh"
        self.assertTrue(os.access(setup, os.X_OK), "setup_worker.sh must be executable")
        sh_text = setup.read_text(encoding="utf-8")
        for required in ("nvidia-smi", "PYTORCH_CUDA_ALLOC_CONF", "preflight"):
            self.assertIn(required, sh_text)
        for forbidden in ("vastai", "rclone", "aws s3 cp", "huggingface-cli upload"):
            self.assertNotIn(forbidden, sh_text.lower())

        res = subprocess.run(["bash", "-n", str(setup)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
