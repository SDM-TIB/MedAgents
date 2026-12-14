"""Exaktes Ähnlichkeits-Scoring (Dense Kosinus/Dot und Multi-Vector MaxSim) und Ranking-Export.

Entspricht der exakten Formulierung von ``sentence-transformers==6.1.0``:
- Dense (Nemotron-3.5-Embed-8B): L2-normiertes Skalarprodukt in float32.
- Late Interaction (pplx-embed-v2-late-9b):
  ``MaxSim(Q, D) = sum_{i=1..|Q|} max_{j=1..|D|} (q_i · d_j)``
  mit Akkumulation in ``float32`` (verhindert grobe BF16-Quantisierung bei Summen)
  und leerem Dokument-Sentinel ``-1e9`` (falls ``|D| == 0`` nach MultiVectorMask).

Tie-Breaking ist streng deterministisch: absteigend nach Score, bei Gleichstand aufsteigend nach ``id``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .io_schema import Modality, QueryRanking, SearchHit
from .storage import LoadedEmbeddingIndex

EMPTY_DOCUMENT_SCORE = -1e9
DEFAULT_MAXSIM_ELEMENT_BUDGET = 64_000_000  # ~256 MB float32-Zwischentensor pro Dokument-Chunk


def rank_scores_row(
    scores: np.ndarray,
    doc_ids: Sequence[str],
    *,
    top_k: int = 0,
) -> tuple[SearchHit, ...]:
    """Sortiert eine 1D-Score-Zeile deterministisch nach ``(-score, id)``.

    Args:
        scores: 1D-Array der Länge ``len(doc_ids)``.
        doc_ids: Korpus-IDs in derselben Reihenfolge.
        top_k: ``0`` exportiert alle Kandidaten; ``> 0`` begrenzt auf exakte Top-K.
    """
    if scores.ndim != 1 or scores.shape[0] != len(doc_ids):
        raise ValueError(f"Score-Form {scores.shape} passt nicht zu {len(doc_ids)} doc_ids.")
    if top_k < 0:
        raise ValueError(f"top_k muss >= 0 sein, erhalten: {top_k}")
    n = len(doc_ids)
    if n == 0:
        return ()
    limit = n if (top_k == 0 or top_k >= n) else top_k

    scores_f64 = np.asarray(scores, dtype=np.float64)
    # lexsort sortiert nach letztem Schlüssel zuerst: erst -score, dann doc_id aufsteigend
    order = np.lexsort((np.asarray(doc_ids, dtype=object), -scores_f64))
    selected = order[:limit]
    return tuple(
        SearchHit(rank=rank_idx + 1, id=doc_ids[int(doc_idx)], score=float(scores_f64[int(doc_idx)]))
        for rank_idx, doc_idx in enumerate(selected)
    )


def score_dense_numpy(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray,
    *,
    corpus_chunk_size: int = 4096,
) -> np.ndarray:
    """Exakte float32-Kosinus-/Dot-Ähnlichkeitsmatrix ``(Q, D)`` in NumPy (für vorab gespeicherte Vektoren)."""
    q = np.asarray(query_embeddings, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    d = corpus_embeddings
    if d.ndim != 2 or q.shape[1] != d.shape[1]:
        raise ValueError(f"Dimensionen inkompatibel: query={q.shape}, corpus={d.shape}")

    n_q = q.shape[0]
    n_d = d.shape[0]
    out = np.empty((n_q, n_d), dtype=np.float32)
    for start in range(0, n_d, corpus_chunk_size):
        end = min(start + corpus_chunk_size, n_d)
        d_chunk = np.asarray(d[start:end], dtype=np.float32)
        out[:, start:end] = q @ d_chunk.T
    return out


def score_dense_cuda(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray,
    *,
    device: str = "cuda:0",
    corpus_chunk_size: int = 8192,
) -> np.ndarray:
    """Exakte float32-Kosinus-/Dot-Ähnlichkeitsmatrix ``(Q, D)`` auf CUDA in speicherbegrenzten Chunks."""
    import torch  # type: ignore[import-not-found]

    q_np = np.asarray(query_embeddings, dtype=np.float32)
    if q_np.ndim == 1:
        q_np = q_np[None, :]
    if corpus_embeddings.ndim != 2 or q_np.shape[1] != corpus_embeddings.shape[1]:
        raise ValueError(
            f"Dimensionen inkompatibel: query={q_np.shape}, corpus={corpus_embeddings.shape}"
        )

    n_q = q_np.shape[0]
    n_d = corpus_embeddings.shape[0]
    out = np.empty((n_q, n_d), dtype=np.float32)
    with torch.inference_mode():
        q_t = torch.from_numpy(np.ascontiguousarray(q_np)).to(device=device, dtype=torch.float32)
        for start in range(0, n_d, corpus_chunk_size):
            end = min(start + corpus_chunk_size, n_d)
            d_chunk = np.ascontiguousarray(corpus_embeddings[start:end], dtype=np.float32)
            d_t = torch.from_numpy(d_chunk).to(device=device, dtype=torch.float32)
            scores_t = torch.matmul(q_t, d_t.T)
            out[:, start:end] = scores_t.cpu().numpy()
            del d_t, scores_t
        del q_t
    return out


def _pack_chunk_ranges(
    doc_lengths: np.ndarray,
    q_count: int,
    q_max_len: int,
    dim: int,
    element_budget: int,
) -> list[tuple[int, int]]:
    """Packt Dokumente gierig in Chunks unterhalb von ``element_budget`` (mind. 1 Dok./Chunk)."""
    n_docs = int(doc_lengths.shape[0])
    if n_docs == 0:
        return []
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < n_docs:
        max_len = int(doc_lengths[start])
        end = start + 1
        while end < n_docs:
            cand_max = max(max_len, int(doc_lengths[end]))
            cand_count = end - start + 1
            # Speicher für gepaddeten Dokument-Chunk + 4D-Score-Matrix (Q, C, L_q, L_d)
            est_elements = cand_count * cand_max * (dim + q_count * q_max_len)
            if est_elements > element_budget:
                break
            max_len = cand_max
            end += 1
        ranges.append((start, end))
        start = end
    return ranges


def score_maxsim_numpy(
    query_tokens: np.ndarray,
    query_offsets: np.ndarray,
    doc_tokens: np.ndarray,
    doc_offsets: np.ndarray,
) -> np.ndarray:
    """Exakte float32-MaxSim-Ähnlichkeitsmatrix ``(Q, D)`` in NumPy für gepackte Ragged-Indizes.

    Referenz-Implementierung für vorab gespeicherte Token-Vektoren und Unit-Tests.
    """
    n_q = int(query_offsets.shape[0]) - 1
    n_d = int(doc_offsets.shape[0]) - 1
    out = np.empty((n_q, n_d), dtype=np.float32)

    q_mats = [
        np.asarray(query_tokens[int(query_offsets[i]) : int(query_offsets[i + 1])], dtype=np.float32)
        for i in range(n_q)
    ]

    for j in range(n_d):
        d_start = int(doc_offsets[j])
        d_end = int(doc_offsets[j + 1])
        if d_end <= d_start:
            out[:, j] = EMPTY_DOCUMENT_SCORE
            continue
        d_mat = np.asarray(doc_tokens[d_start:d_end], dtype=np.float32)  # (L_d, H)
        d_mat_t = d_mat.T  # (H, L_d)
        for i, q_mat in enumerate(q_mats):
            if q_mat.shape[0] == 0:
                out[i, j] = 0.0
            else:
                sim = q_mat @ d_mat_t  # (L_q, L_d) float32
                out[i, j] = float(sim.max(axis=1).sum(dtype=np.float64))
    return out


def score_maxsim_cuda(
    query_tokens: np.ndarray,
    query_offsets: np.ndarray,
    doc_tokens: np.ndarray,
    doc_offsets: np.ndarray,
    *,
    device: str = "cuda:0",
    element_budget: int = DEFAULT_MAXSIM_ELEMENT_BUDGET,
    query_chunk_size: int = 32,
) -> np.ndarray:
    """Exakte float32-MaxSim-Ähnlichkeitsmatrix ``(Q, D)`` auf CUDA mit Chunking auf Query- und Dokumentseite.

    Entspricht exakt ``sentence_transformers.util.similarity.maxsim``:
    - Maskierte Dokument-Padding-Tokens werden auf ``finfo(float32).min`` gesetzt (nie 0-Maske).
    - Pro Query-Token wird das Maximum über alle gültigen Dokument-Tokens gebildet und in ``float32`` summiert.
    - Dokumente mit 0 gültigen Tokens erhalten ``EMPTY_DOCUMENT_SCORE`` (``-1e9``).
    """
    import torch  # type: ignore[import-not-found]

    n_q = int(query_offsets.shape[0]) - 1
    n_d = int(doc_offsets.shape[0]) - 1
    dim = int(doc_tokens.shape[1]) if doc_tokens.ndim == 2 else int(query_tokens.shape[1])
    out = np.empty((n_q, n_d), dtype=np.float32)
    if n_q == 0 or n_d == 0:
        return out

    q_lengths = np.diff(query_offsets)
    d_lengths = np.diff(doc_offsets)
    neg_inf_val = float(torch.finfo(torch.float32).min)

    with torch.inference_mode():
        for q_start in range(0, n_q, query_chunk_size):
            q_end = min(q_start + query_chunk_size, n_q)
            q_batch_n = q_end - q_start
            q_max_len = int(q_lengths[q_start:q_end].max()) if q_batch_n > 0 else 0

            if q_max_len == 0:
                out[q_start:q_end, :] = 0.0
                empty_docs = d_lengths == 0
                if empty_docs.any():
                    out[q_start:q_end, empty_docs] = EMPTY_DOCUMENT_SCORE
                continue

            q_pad = np.zeros((q_batch_n, q_max_len, dim), dtype=np.float32)
            q_mask = np.zeros((q_batch_n, q_max_len), dtype=np.float32)
            for local_i, global_i in enumerate(range(q_start, q_end)):
                s = int(query_offsets[global_i])
                e = int(query_offsets[global_i + 1])
                l_q = e - s
                if l_q > 0:
                    q_pad[local_i, :l_q] = query_tokens[s:e]
                    q_mask[local_i, :l_q] = 1.0

            q_t = torch.from_numpy(q_pad).to(device=device, dtype=torch.float32)
            q_mask_t = torch.from_numpy(q_mask).to(device=device, dtype=torch.float32)

            doc_ranges = _pack_chunk_ranges(
                d_lengths,
                q_count=q_batch_n,
                q_max_len=q_max_len,
                dim=dim,
                element_budget=element_budget,
            )

            for d_start, d_end in doc_ranges:
                d_batch_n = d_end - d_start
                d_max_len = int(d_lengths[d_start:d_end].max())
                if d_max_len == 0:
                    out[q_start:q_end, d_start:d_end] = EMPTY_DOCUMENT_SCORE
                    continue

                d_pad = np.zeros((d_batch_n, d_max_len, dim), dtype=np.float32)
                d_mask = np.zeros((d_batch_n, d_max_len), dtype=np.bool_)
                for local_j, global_j in enumerate(range(d_start, d_end)):
                    s = int(doc_offsets[global_j])
                    e = int(doc_offsets[global_j + 1])
                    l_d = e - s
                    if l_d > 0:
                        d_pad[local_j, :l_d] = doc_tokens[s:e]
                        d_mask[local_j, :l_d] = True

                d_t = torch.from_numpy(d_pad).to(device=device, dtype=torch.float32)
                d_mask_t = torch.from_numpy(d_mask).to(device=device)

                # (q_batch, d_batch, q_max_len, d_max_len)
                sim = torch.einsum("qsh,dth->qdst", q_t, d_t)
                sim.masked_fill_(~d_mask_t.unsqueeze(0).unsqueeze(2), neg_inf_val)
                max_per_q_tok = sim.max(dim=-1).values.float()  # (q_batch, d_batch, q_max_len)
                max_per_q_tok = max_per_q_tok * q_mask_t.unsqueeze(1)
                chunk_scores = max_per_q_tok.sum(dim=-1)  # (q_batch, d_batch)

                empty_chunk = ~d_mask_t.any(dim=-1)  # (d_batch,)
                if empty_chunk.any():
                    chunk_scores[:, empty_chunk] = EMPTY_DOCUMENT_SCORE

                out[q_start:q_end, d_start:d_end] = chunk_scores.cpu().numpy()
                del d_t, d_mask_t, sim, max_per_q_tok, chunk_scores

            del q_t, q_mask_t
    return out


def score_indices(
    query_index: LoadedEmbeddingIndex,
    corpus_index: LoadedEmbeddingIndex,
    *,
    use_cuda: bool = True,
    device: str = "cuda:0",
    maxsim_element_budget: int = DEFAULT_MAXSIM_ELEMENT_BUDGET,
) -> np.ndarray:
    """Berechnet die vollständige exakte Ähnlichkeitsmatrix ``(Q, D)`` zwischen zwei Indizes."""
    if query_index.family != corpus_index.family:
        raise ValueError(
            f"Familien-Mismatch: queries={query_index.family}, corpus={corpus_index.family}"
        )
    if query_index.hf_repo_id != corpus_index.hf_repo_id or query_index.hf_revision != corpus_index.hf_revision:
        raise ValueError(
            "Query- und Korpus-Index wurden mit unterschiedlichen Modellen/Revisionen erstellt: "
            f"queries={query_index.hf_repo_id}@{query_index.hf_revision} vs. "
            f"corpus={corpus_index.hf_repo_id}@{corpus_index.hf_revision}. "
            "Für pplx-embed-v2-late-9b ist symmetrischer 9B/9B-Betrieb vorgeschrieben."
        )

    if corpus_index.family == "dense":
        assert query_index.embeddings is not None and corpus_index.embeddings is not None
        if use_cuda:
            return score_dense_cuda(query_index.embeddings, corpus_index.embeddings, device=device)
        return score_dense_numpy(query_index.embeddings, corpus_index.embeddings)

    assert (
        query_index.tokens is not None
        and query_index.offsets is not None
        and corpus_index.tokens is not None
        and corpus_index.offsets is not None
    )
    if use_cuda:
        return score_maxsim_cuda(
            query_index.tokens,
            query_index.offsets,
            corpus_index.tokens,
            corpus_index.offsets,
            device=device,
            element_budget=maxsim_element_budget,
        )
    return score_maxsim_numpy(
        query_index.tokens,
        query_index.offsets,
        corpus_index.tokens,
        corpus_index.offsets,
    )


def build_query_rankings(
    scores_matrix: np.ndarray,
    query_ids: Sequence[str],
    corpus_index: LoadedEmbeddingIndex,
    *,
    top_k: int = 0,
) -> list[QueryRanking]:
    """Erstellt deterministische ``QueryRanking``-Objekte für alle Queries."""
    if scores_matrix.shape != (len(query_ids), len(corpus_index.ids)):
        raise ValueError(
            f"Score-Matrix-Form {scores_matrix.shape} passt nicht zu "
            f"({len(query_ids)}, {len(corpus_index.ids)})."
        )
    modality: Modality = "image" if corpus_index.modality == "image" else "text"
    effective_top_k = len(corpus_index.ids) if (top_k == 0 or top_k >= len(corpus_index.ids)) else top_k

    rankings: list[QueryRanking] = []
    for q_idx, q_id in enumerate(query_ids):
        hits = rank_scores_row(scores_matrix[q_idx], corpus_index.ids, top_k=top_k)
        rankings.append(
            QueryRanking(
                query_id=q_id,
                model_key=corpus_index.model_key,
                hf_repo_id=corpus_index.hf_repo_id,
                hf_revision=corpus_index.hf_revision,
                modality=modality,
                similarity_fn=corpus_index.similarity_fn,
                total_candidates=len(corpus_index.ids),
                top_k=effective_top_k,
                hits=hits,
            )
        )
    return rankings


def score_single_query_live(
    query_vec: np.ndarray,
    corpus_index: LoadedEmbeddingIndex,
    *,
    top_k: int = 10,
    use_cuda: bool = False,
    device: str = "cuda:0",
    maxsim_element_budget: int = DEFAULT_MAXSIM_ELEMENT_BUDGET,
) -> tuple[SearchHit, ...]:
    """Führt exaktes Live-Retrieval für genau eine kodierte Query gegen einen geladenen Index aus."""
    if corpus_index.family == "dense":
        assert corpus_index.embeddings is not None
        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        if q.ndim != 2 or q.shape[0] != 1:
            raise ValueError(f"Dense-Query muss Form (D,) oder (1, D) haben, erhalten: {q.shape}")
        mat = (
            score_dense_cuda(q, corpus_index.embeddings, device=device)
            if use_cuda
            else score_dense_numpy(q, corpus_index.embeddings)
        )
        return rank_scores_row(mat[0], corpus_index.ids, top_k=top_k)

    assert corpus_index.tokens is not None and corpus_index.offsets is not None
    q_tok = np.asarray(query_vec, dtype=np.float32)
    if q_tok.ndim != 2 or q_tok.shape[1] != int(corpus_index.meta["embedding_dim"]):
        raise ValueError(
            f"Multi-Vector-Query muss Form (L_q, {corpus_index.meta['embedding_dim']}) haben, erhalten: {q_tok.shape}"
        )
    q_off = np.array([0, q_tok.shape[0]], dtype=np.int64)
    mat = (
        score_maxsim_cuda(
            q_tok,
            q_off,
            corpus_index.tokens,
            corpus_index.offsets,
            device=device,
            element_budget=maxsim_element_budget,
        )
        if use_cuda
        else score_maxsim_numpy(q_tok, q_off, corpus_index.tokens, corpus_index.offsets)
    )
    return rank_scores_row(mat[0], corpus_index.ids, top_k=top_k)
