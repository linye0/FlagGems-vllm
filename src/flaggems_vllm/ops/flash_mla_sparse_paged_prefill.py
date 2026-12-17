# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime

_PAGE = 64
_MAX_CONTEXT = 66560
_MAX_SCRATCH_ELEMENTS = 8 * 1024**2


@triton.jit
def _translate_topk_slots(
    indices,
    table,
    requests,
    slots,
    lengths,
    num_reqs,
    table_width,
    num_pages,
    context_bound,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    request = tl.load(requests + row)
    ordinal = tl.arange(0, TOPK)
    token = tl.load(indices + row * TOPK + ordinal)
    logical_page = tl.maximum(token, 0) // PAGE
    logical = (token >= 0) & (logical_page < table_width)
    # Preserve the converter's valid-count prefix, including holes and duplicates.
    length = tl.sum(logical.to(tl.int32), 0)
    valid_request = (request >= 0) & (request < num_reqs)
    keep = logical & (ordinal < length) & (token < context_bound) & valid_request
    page = tl.load(
        table + request.to(tl.int64) * table_width + logical_page,
        mask=keep,
        other=-1,
    )
    keep &= (page >= 0) & (page < num_pages)
    slot = page * PAGE + token % PAGE
    tl.store(slots + row * TOPK + ordinal, tl.where(keep, slot, -1))
    tl.store(lengths + row, tl.where(valid_request, length, 0))


def flash_mla_sparse_paged_prefill(
    q,
    kv_cache,
    block_table,
    query_request_ids,
    topk_indices,
    sm_scale,
    attn_sink=None,
    *,
    context_bound,
    out=None,
    workspace=None,
):
    """Compute C550 BF16 HQ8 sparse MLA for a long prefill chunk.

    Inputs are contiguous and on the same device. Q is [rows, 8, 576] and
    the shared KV is [pages, 64, 576] or [pages, 64, 1, 576]. The int32
    block table maps each request's logical pages to physical pages.
    Int32 query_request_ids[rows] selects a request per query. Int32
    topk_indices[rows, 2048] contains ordered, causal logical token slots.
    sm_scale is the Python float 1/16 and context_bound is in (4096, 66560].

    Count the nonnegative indices in the block table's logical range
    and consume that prefix of the original list. Within the prefix,
    ignore holes, tokens outside context_bound and invalid physical
    pages. Duplicate slots contribute separately. Invalid requests and
    rows without keys produce zero output, -inf maximum and +inf LSE.

    Returns BF16 output [rows, 8, 512] and FP32 maximum and LSE [rows, 8]
    in natural scale. Optional FP32 attn_sink[8] changes output only.
    Pass slices for the prefill rows when decode shares the batch.

    Optional out holds the three returned tensors. Optional workspace
    holds int32 physical slots [capacity, 2048], int32 lengths [capacity]
    and a flat FP32 scratch buffer (at least 131584 elements per active
    row in a wave). The slots and lengths must cover all rows. Each wave
    uses at most 32 MiB of FP32 scratch. Buffers must not overlap each other
    or the inputs and can be reused on the same stream.
    """
    if runtime.device.vendor_name != "metax" or not q.is_cuda:
        raise NotImplementedError("MetaX C550 is required")

    from flaggems_vllm.runtime.backend._metax.ops.flash_mla_sparse_fwd import (
        _FEATURE_TILE,
        _HEADS,
        _KEYS_PER_TILE,
        _QK,
        _TOPK,
        _VALUE,
        _is_c550,
        _split_merge,
        _tiled_partial,
    )

    if not _is_c550(q.device):
        raise NotImplementedError("MetaX C550 is required")

    rows = q.shape[0] if q.ndim else 0
    if not (
        q.shape == (rows, _HEADS, _QK)
        and kv_cache.ndim in (3, 4)
        and kv_cache.shape[1:] in ((_PAGE, _QK), (_PAGE, 1, _QK))
        and 0 < kv_cache.shape[0] <= (2**31 - 1) // _PAGE
        and block_table.ndim == 2
        and min(block_table.shape) > 0
        and query_request_ids.shape == (rows,)
        and topk_indices.shape == (rows, _TOPK)
        and isinstance(context_bound, int)
        and 2 * _TOPK < context_bound <= _MAX_CONTEXT
        and isinstance(sm_scale, float)
        and sm_scale == 0.0625
        and (attn_sink is None or attn_sink.shape == (_HEADS,))
    ):
        raise ValueError(
            "Unsupported paged sparse MLA prefill shapes, context or scale"
        )

    def matches(tensor, dtype):
        return (
            tensor.dtype == dtype
            and tensor.is_contiguous()
            and tensor.device == q.device
        )

    if not (
        all(matches(tensor, torch.bfloat16) for tensor in (q, kv_cache))
        and all(
            matches(tensor, torch.int32)
            for tensor in (block_table, query_request_ids, topk_indices)
        )
        and (attn_sink is None or matches(attn_sink, torch.float32))
    ):
        raise ValueError(
            "Expected contiguous prefill inputs with matching devices and dtypes"
        )

    output_shape = (rows, _HEADS, _VALUE)
    stats_shape = (rows, _HEADS)
    if out is None:
        output = torch.empty(output_shape, dtype=q.dtype, device=q.device)
        maximum = torch.empty(stats_shape, dtype=torch.float32, device=q.device)
        lse = torch.empty_like(maximum)
    else:
        output, maximum, lse = out
        if not (
            output.shape == output_shape
            and matches(output, q.dtype)
            and all(
                t.shape == stats_shape and matches(t, torch.float32)
                for t in (maximum, lse)
            )
        ):
            raise ValueError("Invalid paged sparse MLA prefill outputs")

    if rows == 0:
        return output, maximum, lse

    parts = _TOPK // _KEYS_PER_TILE
    partial_per_row = parts * _HEADS * _VALUE
    stats_per_row = parts * _HEADS * 2
    scratch_per_row = partial_per_row + stats_per_row
    max_wave = min(rows, _MAX_SCRATCH_ELEMENTS // scratch_per_row)
    if workspace is None:
        slots = torch.empty((rows, _TOPK), dtype=torch.int32, device=q.device)
        lengths = torch.empty((rows,), dtype=torch.int32, device=q.device)
        scratch = torch.empty(
            max_wave * scratch_per_row,
            dtype=torch.float32,
            device=q.device,
        )
    else:
        slots, lengths, scratch = workspace
        if not (
            slots.ndim == 2
            and slots.shape[0] >= rows
            and slots.shape[1] == _TOPK
            and lengths.ndim == 1
            and lengths.numel() >= rows
            and scratch.ndim == 1
            and scratch.numel() >= scratch_per_row
            and matches(slots, torch.int32)
            and matches(lengths, torch.int32)
            and matches(scratch, torch.float32)
        ):
            raise ValueError("Invalid paged sparse MLA prefill workspace")

    wave = min(max_wave, scratch.numel() // scratch_per_row)
    partial_end = wave * partial_per_row
    partial = scratch[:partial_end]
    tile_stats = scratch[partial_end : wave * scratch_per_row]
    with torch.cuda.device(q.device):
        _translate_topk_slots[(rows,)](
            topk_indices,
            block_table,
            query_request_ids,
            slots,
            lengths,
            *block_table.shape,
            kv_cache.shape[0],
            context_bound,
            _TOPK,
            _PAGE,
            num_warps=4,
            num_stages=1,
        )
        for start in range(0, rows, wave):
            end = min(start + wave, rows)
            active = slice(start, end)
            _tiled_partial[(parts, end - start)](
                q[active],
                kv_cache,
                slots[active],
                lengths[active],
                partial,
                tile_stats,
                kv_cache.shape[0] * _PAGE,
                sm_scale,
                _HEADS,
                _QK,
                _VALUE,
                _TOPK,
                _KEYS_PER_TILE,
                True,
                _FEATURE_TILE,
                num_warps=4,
                num_stages=1,
            )
            _split_merge[(_VALUE // _FEATURE_TILE, _HEADS, end - start)](
                partial,
                tile_stats,
                attn_sink,
                output[active],
                maximum[active],
                lse[active],
                _HEADS,
                _VALUE,
                parts,
                attn_sink is not None,
                _FEATURE_TILE,
                True,
                PREFILL_ROUNDING=True,
                num_warps=4,
                num_stages=1,
            )
    return output, maximum, lse
