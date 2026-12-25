# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

"""Shared logical-to-physical slot translation for paged sparse MLA."""

import triton
import triton.language as tl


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
