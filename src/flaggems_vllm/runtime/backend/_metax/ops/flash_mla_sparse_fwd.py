# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

from functools import lru_cache, wraps

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flashmla_sparse import flash_mla_sparse_fwd as _generic

_HEADS = 8
_QK = 576
_VALUE = 512
_TOPK = 2048
_KEYS_PER_SPLIT = 32
_KEYS_PER_TILE = 64
_FEATURE_TILE = 128
_TILED_ROWS = (32, 64)


@triton.jit
def _split_partial(
    q,
    kv,
    indices,
    topk_length,
    partial,
    stats,
    kv_rows,
    SCALE: tl.constexpr,
    HEADS: tl.constexpr,
    QK: tl.constexpr,
    VALUE: tl.constexpr,
    TOPK: tl.constexpr,
    KEYS: tl.constexpr,
    HAVE_LENGTH: tl.constexpr,
):
    row = tl.program_id(1)
    split = tl.program_id(0)
    heads = tl.arange(0, 16)
    cols = tl.arange(0, 256)
    rope = tl.arange(0, 64)
    token = split * KEYS + tl.arange(0, KEYS)
    length = tl.load(topk_length + row) if HAVE_LENGTH else TOPK
    slot = tl.load(indices + row * TOPK + token, token < length, other=-1)
    valid = (slot >= 0) & (slot < kv_rows)
    slot = tl.where(valid, slot, 0).to(tl.int64)

    key = kv + slot[None, :] * QK
    k0 = tl.load(key + cols[:, None], valid[None, :], other=0)
    k1 = tl.load(key + 256 + cols[:, None], valid[None, :], other=0)
    kr = tl.load(key + VALUE + rope[:, None], valid[None, :], other=0)
    query = q + (row * HEADS + heads[:, None]) * QK
    q0 = tl.load(query + cols[None, :], heads[:, None] < HEADS, other=0)
    q1 = tl.load(query + 256 + cols[None, :], heads[:, None] < HEADS, other=0)
    qr = tl.load(query + VALUE + rope[None, :], heads[:, None] < HEADS, other=0)

    score = tl.dot(q0, k0)
    score = tl.dot(q1, k1, score)
    score = tl.where(valid[None, :], tl.dot(qr, kr, score) * SCALE, -float("inf"))
    maximum = tl.max(score, 1)
    anchor = tl.where(maximum == -float("inf"), 0.0, maximum)
    exp = tl.exp(score - anchor[:, None])
    denominator = tl.sum(exp, 1)

    base = (row * (TOPK // KEYS) + split) * HEADS + heads
    tl.store(stats + 2 * base, maximum, heads < HEADS)
    tl.store(stats + 2 * base + 1, denominator, heads < HEADS)
    output = partial + base[:, None] * VALUE + cols[None, :]
    weights = exp.to(tl.bfloat16)
    tl.store(output, tl.dot(weights, k0.trans()), heads[:, None] < HEADS)
    tl.store(output + 256, tl.dot(weights, k1.trans()), heads[:, None] < HEADS)


@triton.jit
def _tiled_partial(
    q,
    kv,
    indices,
    topk_length,
    partial,
    stats,
    kv_rows,
    SCALE: tl.constexpr,
    HEADS: tl.constexpr,
    QK: tl.constexpr,
    VALUE: tl.constexpr,
    TOPK: tl.constexpr,
    KEYS: tl.constexpr,
    HAVE_LENGTH: tl.constexpr,
    FEATURE: tl.constexpr,
):
    row = tl.program_id(1)
    split = tl.program_id(0)
    heads = tl.arange(0, 16)
    token = split * KEYS + tl.arange(0, KEYS)
    length = tl.load(topk_length + row) if HAVE_LENGTH else TOPK
    slot = tl.load(indices + row * TOPK + token, token < length, other=-1)
    valid = (slot >= 0) & (slot < kv_rows)
    base = (row * (TOPK // KEYS) + split) * HEADS + heads

    if tl.sum(valid.to(tl.int32), 0) > 0:
        safe_slot = tl.where(valid, slot, 0).to(tl.int64)
        features = tl.arange(0, FEATURE)
        query = q + (row * HEADS + heads) * QK
        keys = kv + safe_slot * QK
        score = tl.zeros((16, KEYS), dtype=tl.float32)

        # Reuse shared memory across feature tiles to stay within the C550 limit.
        for chunk in range(tl.cdiv(QK, FEATURE)):
            col = chunk * FEATURE + features
            query_tile = tl.load(
                query[:, None] + col[None, :],
                (heads[:, None] < HEADS) & (col[None, :] < QK),
                other=0,
            )
            key_tile = tl.load(
                keys[None, :] + col[:, None],
                valid[None, :] & (col[:, None] < QK),
                other=0,
            )
            score = tl.dot(query_tile, key_tile, score)

        score = tl.where(valid[None, :], score * SCALE, -float("inf"))
        maximum = tl.max(score, 1)
        anchor = tl.where(maximum == -float("inf"), 0.0, maximum)
        exp = tl.exp(score - anchor[:, None])
        denominator = tl.sum(exp, 1)
        tl.store(stats + 2 * base, maximum, heads < HEADS)
        tl.store(stats + 2 * base + 1, denominator, heads < HEADS)

        weights = exp.to(tl.bfloat16)
        for chunk in range(VALUE // FEATURE):
            col = chunk * FEATURE + features
            values = tl.load(keys[:, None] + col[None, :], valid[:, None], other=0)
            output = partial + base[:, None] * VALUE + col[None, :]
            tl.store(output, tl.dot(weights, values), heads[:, None] < HEADS)
    else:
        # The merge skips the uninitialized partial values for this split.
        tl.store(stats + 2 * base, -float("inf"), heads < HEADS)
        tl.store(stats + 2 * base + 1, 0.0, heads < HEADS)


@triton.jit
def _split_merge(
    partial,
    stats,
    attn_sink,
    out,
    max_logits,
    lse,
    HEADS: tl.constexpr,
    VALUE: tl.constexpr,
    PARTS: tl.constexpr,
    HAVE_SINK: tl.constexpr,
    WIDTH: tl.constexpr,
    SKIP_EMPTY: tl.constexpr,
    PREFILL_ROUNDING: tl.constexpr = False,
):
    row = tl.program_id(2)
    head = tl.program_id(1)
    cols = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    split = tl.arange(0, PARTS)
    base = (row * (PARTS) + split) * HEADS + head
    maxima = tl.load(stats + 2 * base)
    denominators = tl.load(stats + 2 * base + 1)
    maximum = tl.max(maxima, 0)
    active = maximum != -float("inf")
    anchor = tl.where(active, maximum, 0.0)
    coeff = tl.exp(maxima - anchor)
    denominator = tl.sum(coeff * denominators, 0)
    pointers = partial + base[:, None] * VALUE + cols[None, :]
    if SKIP_EMPTY:
        values = tl.load(pointers, denominators[:, None] != 0, other=0)
    else:
        values = tl.load(pointers)
    numerator = tl.sum(values * coeff[:, None], 0)

    if HAVE_SINK:
        sink = tl.load(attn_sink + head)
        # A +inf sink consumes all attention. Handle it before the anchor math.
        safe_sink = tl.where(sink == float("inf"), 0.0, sink)
        merged_anchor = tl.maximum(anchor, safe_sink)
        key_factor = tl.exp(anchor - merged_anchor)
        normalizer = denominator * key_factor + tl.exp(safe_sink - merged_anchor)
        if PREFILL_ROUNDING:
            # Use the prefill normalization order when its exponentials fit in FP32.
            norm = tl.exp(maximum + tl.log(denominator)) + tl.exp(safe_sink)
            factor = tl.where(
                (norm > 0.0) & (norm < float("inf")),
                tl.exp(maximum) / norm,
                key_factor / normalizer,
            )
            normalized = numerator * factor
        else:
            normalized = numerator * key_factor / normalizer
        result = tl.where(active & (sink != float("inf")), normalized, 0.0)
    else:
        result = tl.where(active, numerator / denominator, 0.0)

    index = row * HEADS + head
    tl.store(out + index * VALUE + cols, result)
    if tl.program_id(0) == 0:
        tl.store(max_logits + index, maximum)
        tl.store(
            lse + index, tl.where(active, maximum + tl.log(denominator), float("inf"))
        )


@lru_cache(maxsize=None)
def _is_c550(device):
    return "c550" in torch.cuda.get_device_name(device).lower()


@wraps(_generic)
def flash_mla_sparse_fwd(
    q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None
):
    """Run the C550 split-K paths for BF16 eight-head decode."""
    rows = q.shape[0] if q.ndim else 0
    tiled = rows in _TILED_ROWS
    if not (
        (0 < rows <= 7 or tiled)
        and q.shape == (rows, _HEADS, _QK)
        and kv.ndim == 3
        and kv.shape[1:] == (1, _QK)
        and indices.shape == (rows, 1, _TOPK)
        and q.dtype == kv.dtype == torch.bfloat16
        and indices.dtype == torch.int32
        and d_v == _VALUE
        and sm_scale == 0.0625
        and q.is_cuda
        and (
            attn_sink is None
            or (attn_sink.shape == (_HEADS,) and attn_sink.dtype == torch.float32)
        )
        and (
            topk_length is None
            or (topk_length.shape == (rows,) and topk_length.dtype == torch.int32)
        )
        and all(
            t is None or (t.is_contiguous() and t.device == q.device)
            for t in (q, kv, indices, attn_sink, topk_length)
        )
        and _is_c550(q.device)
    ):
        return _generic(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)

    keys = _KEYS_PER_TILE if tiled else _KEYS_PER_SPLIT
    merge_width = _FEATURE_TILE if tiled else 64
    splits = _TOPK // keys
    partial = torch.empty(
        (rows, splits, _HEADS, _VALUE), device=q.device, dtype=torch.float32
    )
    stats = torch.empty((rows, splits, _HEADS, 2), device=q.device, dtype=torch.float32)
    out = torch.empty((rows, _HEADS, _VALUE), device=q.device, dtype=q.dtype)
    max_logits = torch.empty((rows, _HEADS), device=q.device, dtype=torch.float32)
    lse = torch.empty_like(max_logits)
    partial_args = (
        q,
        kv,
        indices,
        topk_length,
        partial,
        stats,
        kv.shape[0],
        sm_scale,
        _HEADS,
        _QK,
        _VALUE,
        _TOPK,
        keys,
        topk_length is not None,
    )
    with torch.cuda.device(q.device):
        if tiled:
            _tiled_partial[(splits, rows)](
                *partial_args, _FEATURE_TILE, num_warps=4, num_stages=1
            )
        else:
            _split_partial[(splits, rows)](*partial_args, num_warps=2, num_stages=1)
        _split_merge[(_VALUE // merge_width, _HEADS, rows)](
            partial,
            stats,
            attn_sink,
            out,
            max_logits,
            lse,
            _HEADS,
            _VALUE,
            splits,
            attn_sink is not None,
            merge_width,
            tiled,
            num_warps=4,
            num_stages=1,
        )
    return out, max_logits, lse
