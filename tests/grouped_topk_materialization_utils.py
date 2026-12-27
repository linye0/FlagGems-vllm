# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent materialization + native FGV selection reference (tests only)."""
from inspect import getmodule

import torch
import triton
import triton.language as tl

from flaggems_vllm import grouped_topk
from flaggems_vllm.utils import tl_extra_shim
from tests.accuracy_utils import gems_assert_equal

_exp2 = tl_extra_shim.exp2


@triton.jit
def _materialize_sigmoid(
    X, Y, E: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(X + row * STRIDE + col, col < E, 0).to(tl.float32)
    probability = 1.0 / (1.0 + _exp2(-value * 1.4426950408889634))
    tl.store(Y + row * E + col, probability.to(Y.dtype.element_ty), col < E)


def _materialized_probabilities(scores):
    processed = torch.empty(scores.shape, dtype=scores.dtype, device=scores.device)
    _materialize_sigmoid[(scores.shape[0],)](
        scores,
        processed,
        scores.shape[1],
        scores.stride(0),
        triton.next_power_of_2(scores.shape[1]),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return processed


def reference(scores, bias, is_padding=None):
    values, indices = grouped_topk(
        _materialized_probabilities(scores),
        1,
        1,
        16,
        True,
        1.0,
        bias.to(scores.dtype),
        0,
    )
    if is_padding is not None:
        values.masked_fill_(is_padding[:, None], 0)
        indices.masked_fill_(is_padding[:, None], -1)
    return values, indices


def reference_top8(scores, bias, is_padding=None):
    # The legacy materialized route ranks groups before selecting experts.
    # Invoke these stages explicitly because the public default dispatch
    # uses a different single-group path for 256 experts.
    processed = _materialized_probabilities(scores)
    rows, experts = scores.shape
    topk = 8
    group_scores = torch.empty((rows, 1), dtype=torch.float32, device=scores.device)
    values = torch.empty((rows, topk), dtype=torch.float32, device=scores.device)
    indices = torch.empty((rows, topk), dtype=torch.int32, device=scores.device)
    has_padding = is_padding is not None
    # Use the reference stages belonging to the selected provider.
    provider = getmodule(grouped_topk)
    provider.topk_with_k2_triton[(rows,)](
        processed,
        bias,
        group_scores,
        experts,
        1,
        processed.stride(0),
        processed.stride(1),
        group_scores.stride(0),
        BLOCK_SIZE=experts,
        INPUT_DTYPE=tl.float32,
        padding_ptr=is_padding,
        HAS_PADDING=has_padding,
        MASKED_SIGMOID=False,
    )
    provider.group_idx_and_topk_triton[(rows,)](
        processed,
        group_scores,
        values,
        indices,
        bias,
        rows,
        1,
        1,
        topk,
        experts,
        experts,
        2.827,
        processed.stride(0),
        processed.stride(1),
        group_scores.stride(0),
        values.stride(0),
        N_GROUP=1,
        TOPK_GROUP=1,
        TOPK=topk,
        BLOCK_GROUP=1,
        BLOCK_EXPERT=experts,
        INPUT_DTYPE=tl.float32,
        renormalize=1,
        padding_ptr=is_padding,
        HAS_PADDING=has_padding,
        MASKED_SIGMOID=False,
        TOPK_BLOCK=topk,
    )
    return values, indices


def candidate(scores, bias, is_padding=None, *, topk=16, scale=1.0):
    return grouped_topk(
        scores,
        1,
        1,
        topk,
        True,
        scale,
        bias,
        1,
        is_padding=is_padding,
        sigmoid_mode="fp32_then_input",
    )


def candidate_top8(scores, bias, is_padding=None):
    return candidate(scores, bias, is_padding, topk=8, scale=2.827)


def assert_exact(actual, expected):
    gems_assert_equal(actual[1], expected[1])
    gems_assert_equal(actual[0].view(torch.int32), expected[0].view(torch.int32))
