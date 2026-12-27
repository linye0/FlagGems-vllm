# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The materialized sigmoid contract differs from the default tanh route."""
import pytest
import torch

from flaggems_vllm import grouped_topk, runtime

from . import accuracy_utils as utils
from .grouped_topk_materialization_utils import (
    assert_exact,
    candidate,
    candidate_top8,
    reference,
    reference_top8,
)

pytestmark = pytest.mark.skipif(
    runtime.device.vendor_name != "metax",
    reason="MetaX-qualified explicit mode",
)


@pytest.mark.parametrize("m", [1, 3, 12, 64, 513, 4096])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "pattern", ["random", "ties", "boundary", "nan", "infinity", "few_finite"]
)
@pytest.mark.grouped_topk
def test_materialized_sigmoid_exact(m, dtype, pattern):
    torch.manual_seed(7341 + m)
    scores = torch.randn(m, 896, device="cuda", dtype=dtype)
    bias = torch.randn(896, device="cuda", dtype=dtype) * 0.1
    if pattern == "ties":
        scores.zero_()
        bias.zero_()
    elif pattern == "boundary":
        scores.copy_((torch.arange(896, device="cuda") % 32).expand(m, -1).to(dtype))
        bias.zero_()
    elif pattern == "nan":
        scores[:, 0] = float("nan")
    elif pattern == "infinity":
        bias[0] = float("inf")
    elif pattern == "few_finite":
        bias.fill_(-float("inf"))
        bias[:15] = 0
    assert_exact(candidate(scores, bias), reference(scores, bias))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("m", [7, 64])
@pytest.mark.grouped_topk
def test_materialized_sigmoid_mixed_stride_graph(m, dtype):
    scores = torch.randn(m, 912, device="cuda", dtype=dtype)[:, :896]
    bias = torch.randn(896, device="cuda", dtype=torch.float32)
    candidate(scores, bias)
    candidate(scores, bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = candidate(scores, bias)
    for _ in range(3):
        scores.normal_()
        bias.normal_(0, 0.1)
        graph.replay()
        assert_exact(output, reference(scores, bias))


@pytest.mark.parametrize("m,e", [(0, 896), (4097, 896), (8, 256)])
@pytest.mark.grouped_topk
def test_materialized_sigmoid_rejects_unqualified_shape(m, e):
    scores = torch.zeros(m, e, device="cuda")
    bias = torch.zeros(e, device="cuda")
    with pytest.raises(NotImplementedError):
        candidate(scores, bias)


@pytest.mark.grouped_topk
def test_materialized_sigmoid_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown sigmoid"):
        grouped_topk(
            torch.zeros(1, 896, device="cuda"),
            1,
            1,
            16,
            True,
            1.0,
            torch.zeros(896, device="cuda"),
            1,
            sigmoid_mode="unknown",
        )


@pytest.mark.grouped_topk
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_materialized_padding_graph(dtype):
    scores = torch.randn(7, 912, device="cuda", dtype=dtype)[:, :896]
    bias = torch.randn(896, device="cuda", dtype=torch.float32)
    mask = torch.zeros(7, device="cuda", dtype=torch.bool)
    candidate(scores, bias, mask)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = candidate(scores, bias, mask)
    for flags in (
        [False] * 7,
        [True, False, True, False, False, True, True],
        [True] * 7,
    ):
        mask.copy_(torch.tensor(flags, device=mask.device))
        scores.normal_()
        vals, ids = reference(scores, bias)
        scores.masked_fill_(mask[:, None], float("nan"))
        graph.replay()
        assert_exact(
            out,
            (vals.masked_fill(mask[:, None], 0), ids.masked_fill(mask[:, None], -1)),
        )


@pytest.mark.grouped_topk
def test_materialized_padding_validation():
    scores = torch.zeros(3, 896, device="cuda")
    bias = torch.zeros(896, device="cuda")
    for mask in (
        torch.zeros(3, device="cuda"),
        torch.zeros(6, dtype=torch.bool, device="cuda")[::2],
    ):
        with pytest.raises(ValueError, match="contiguous bool"):
            candidate(scores, bias, mask)


def _assert_top8_matches(scores, bias, actual, padding=None):
    values, indices = actual
    ref_values, ref_indices = reference_top8(scores, bias, padding)
    torch.testing.assert_close(indices, ref_indices, rtol=0, atol=0)
    torch.testing.assert_close(values, ref_values, rtol=1e-6, atol=1e-7, equal_nan=True)


@pytest.mark.grouped_topk
@pytest.mark.parametrize("rows", [1, 17, 69, 1024, 2048, 4096])
def test_materialized_top8_random(rows, caplog):
    torch.manual_seed(3771 + rows)
    scores = torch.randn(rows, 256, device="cuda", dtype=torch.float32)
    bias = torch.randn(256, device="cuda", dtype=torch.float32) * 0.03
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(grouped_topk)):
        values, indices = candidate_top8(scores, bias)
    assert f"{utils.gems_log_prefix(grouped_topk)} GROUPED_TOPK" in caplog.messages
    _assert_top8_matches(scores, bias, (values, indices))
    torch.testing.assert_close(
        values.sum(dim=-1),
        torch.full((rows,), 2.827, dtype=torch.float32, device=scores.device),
        rtol=1e-6,
        atol=1e-7,
    )


@pytest.mark.grouped_topk
@pytest.mark.parametrize("pattern", ["ties", "nan", "infinity", "few_finite", "zero"])
def test_materialized_top8_edge_rows(pattern):
    scores = torch.zeros(7, 288, device="cuda", dtype=torch.float32)[:, :256]
    bias = torch.zeros(256, device=scores.device, dtype=torch.float32)
    if pattern == "nan":
        scores[0, :].fill_(float("nan"))
        scores[1, 0] = float("nan")
    elif pattern == "infinity":
        bias[0] = float("inf")
    elif pattern == "few_finite":
        bias.fill_(-float("inf"))
        bias[20:25] = 0
    elif pattern == "zero":
        scores.fill_(-float("inf"))
    values, indices = candidate_top8(scores, bias)
    _assert_top8_matches(scores, bias, (values, indices))
    if pattern in ("ties", "infinity", "zero"):
        ascending = torch.arange(8, device=scores.device, dtype=torch.int32)
        torch.testing.assert_close(indices, ascending.expand_as(indices))


@pytest.mark.grouped_topk
def test_materialized_top8_graph_and_padding():
    scores = torch.randn(17, 288, device="cuda", dtype=torch.float32)[:, :256]
    bias = torch.randn(256, device=scores.device, dtype=torch.float32)
    padding = torch.zeros(17, device=scores.device, dtype=torch.bool)
    rows = torch.arange(17, device=scores.device)
    candidate_top8(scores, bias, padding)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = candidate_top8(scores, bias, padding)
    for step in range(3):
        padding.copy_(rows % 3 == step)
        scores.normal_().masked_fill_(padding[:, None], float("nan"))
        bias.normal_(0, 0.03)
        graph.replay()
        _assert_top8_matches(scores, bias, output, padding)


@pytest.mark.grouped_topk
@pytest.mark.parametrize(
    "score_dtype,bias_dtype,topk,scale",
    [
        (torch.bfloat16, torch.float32, 8, 2.827),
        (torch.float32, torch.bfloat16, 8, 2.827),
        (torch.float32, torch.float32, 8, 1.0),
        (torch.float32, torch.float32, 16, 2.827),
    ],
)
def test_materialized_top8_rejects_unqualified_profile(
    score_dtype, bias_dtype, topk, scale
):
    scores = torch.zeros(2, 256, device="cuda", dtype=score_dtype)
    bias = torch.zeros(256, device="cuda", dtype=bias_dtype)
    with pytest.raises(NotImplementedError, match="E256/Top8/scale 2.827"):
        candidate(scores, bias, topk=topk, scale=scale)
