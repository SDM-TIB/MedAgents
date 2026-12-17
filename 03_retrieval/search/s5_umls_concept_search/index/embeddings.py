"""S2 · Slides 16–19 · UMLS index · BioELX normalized vectors, exhaustive inner products. No language-model reranking."""

from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

DIM = 1024
TOP = 32
BATCH = 1536
BLOCK = 131072
QB = 768


def tokenizer(src):
    tok = Tokenizer.from_file(str(Path(src) / "tokenizer.json"))
    tok.enable_truncation(25)
    tok.enable_padding(pad_id=1, pad_token="<pad>", length=25)
    return tok


def pack(tok, names):
    enc = tok.encode_batch_fast(names)
    ids = np.asarray([x.ids for x in enc], dtype=np.int32)
    if ids.shape != (len(names), 25) or not (ids[:, 0] == 0).all() or not (ids == 2).any(1).all():
        raise ValueError("Invalid BioELX tokens")
    return ids, [bool(x.overflowing) for x in enc]


def load_model(src, device):
    from transformers import AutoModel

    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    return (
        AutoModel.from_pretrained(src, local_files_only=True, dtype=dtype, attn_implementation="sdpa")
        .to(device)
        .eval()
    )


@torch.inference_mode()
def embed(model, ids, batch=BATCH, progress=None):
    """Short strings share a batch, output rows maintain input order."""
    device = model.device
    em = torch.empty((len(ids), DIM), device=device, dtype=torch.float16)
    lengths = np.count_nonzero(ids != 1, axis=1).astype(np.int32)
    order = np.argsort(lengths, kind="stable")
    for s in range(0, len(ids), batch):
        positions = order[s : s + batch]
        n = int(lengths[positions[-1]])
        x = torch.from_numpy(np.ascontiguousarray(ids[positions, :n])).to(device=device, dtype=torch.long)
        x_out = model(input_ids=x, attention_mask=(x != 1).long()).last_hidden_state[:, 0]
        em[torch.from_numpy(positions).to(device)] = torch.nn.functional.normalize(
            x_out.float(), dim=-1
        ).half()
        if progress and ((s // batch + 1) % 256 == 0 or s + batch >= len(ids)):
            torch.cuda.synchronize()
            progress(n=min(s + batch, len(ids)), batch_tokens=n, total=len(ids))
    for j in range(0, len(ids), BLOCK):
        norms = em[j : j + BLOCK].float().norm(dim=-1)
        if not ((norms > 0.999) & (norms < 1.001)).all().item():
            raise FloatingPointError("Non-unit embedding")
    return em


@torch.inference_mode()
def search(queries, kb, k=TOP, progress=None):
    """Return top k aliases over all rows. Reorder exact score ties by id within the retained set."""
    if len(kb) < k or k < 1:
        raise ValueError("insufficient KB")
    gpu = queries.is_cuda
    if gpu:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_tf32 = False
    n = len(queries)
    ids = np.empty((n, k), dtype="<i4")
    scores = np.empty((n, k), dtype="<f4")
    for s in range(0, n, QB):
        q = queries[s : s + QB]
        best = indexes = None
        for start in range(0, len(kb), BLOCK):
            v = kb[start : start + BLOCK]
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(np.array(v, copy=True)).to(q.device)
            if gpu:
                z = torch.mm(q, v.T, out_dtype=torch.float32)
            else:
                z = q.float() @ v.float().T
            values, ix = torch.topk(z, min(k, z.shape[1]), dim=1, sorted=False)
            del z
            ix += start
            if best is not None:
                values = torch.cat((best, values), dim=1)
                ix = torch.cat((indexes, ix), dim=1)
                values, which = torch.topk(values, k, dim=1, sorted=False)
                ix = ix.gather(1, which)
            best, indexes = values, ix
        i = indexes.cpu().numpy()
        v = best.cpu().numpy()
        if not np.isfinite(v).all() or np.max(np.abs(v)) > 1.002:
            raise ValueError("Invalid inner product")
        order = np.lexsort((i, -v), axis=1)
        ids[s : s + len(q)] = np.take_along_axis(i, order, axis=1)
        scores[s : s + len(q)] = np.take_along_axis(v, order, axis=1)
        if progress and ((s // QB + 1) % 8 == 0 or s + QB >= n):
            progress(n=min(s + QB, n), total=n)
    return ids, scores
