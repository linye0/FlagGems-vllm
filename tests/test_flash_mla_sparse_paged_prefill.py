# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

from inspect import getmodule

import pytest
import torch

import flaggems_vllm

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
    reason="MetaX C550 required",
)


def _inputs(width):
    device = flaggems_vllm.device
    if "c550" not in torch.cuda.get_device_name(device).lower():
        pytest.skip("MetaX C550 required")
    generator = torch.Generator(device).manual_seed(677)
    q = torch.randn(
        (7, 8, 576), device=device, dtype=torch.bfloat16, generator=generator
    )
    cache = torch.randn(
        (16, 64, 1, 576), device=device, dtype=q.dtype, generator=generator
    )
    # A wider table than the visible bound distinguishes its valid-count mask.
    table = torch.randint(
        0,
        16,
        (2, width // 64 + 1),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    table[0, 1] = -1
    table[1, 4] = 16
    requests = torch.tensor([0, 1, -1, 0, 1, 2, 1], device=device, dtype=torch.int32)
    indices = torch.randint(
        0, width, (7, 2048), device=device, dtype=torch.int32, generator=generator
    )
    indices[0, :10] = torch.tensor(
        [7, 7, -1, 66, 102, width, width + 64, 9, 10, 11], device=device
    )
    indices[0, 10:] = -1
    indices[1, 64:128] = -1
    indices[1, 128:150] = 256
    indices[3].fill_(-1)
    return q, cache, table, requests, indices


def _reference(q, kv, table, requests, indices, width, sink):
    q, kv = q.cpu().float(), kv.cpu().view(-1, 576).float()
    table, requests, indices = table.cpu(), requests.cpu(), indices.cpu()
    sink = None if sink is None else sink.cpu()
    y = torch.zeros(q.shape[0], 8, 512)
    maximum = torch.full(q.shape[:2], -torch.inf)
    lse = torch.full(q.shape[:2], torch.inf)
    for row, req in enumerate(requests.tolist()):
        if not 0 <= req < len(table):
            continue
        tokens = indices[row].long()
        official = (tokens >= 0) & (tokens // 64 < table.shape[1])
        prefix = torch.arange(tokens.numel()) < int(official.sum())
        tokens = tokens[official & prefix & (tokens < width)]
        pages = table[req, tokens // 64].long()
        addr = pages * 64 + tokens % 64
        addr = addr[(addr >= 0) & (addr < len(kv))]
        if addr.numel() == 0:
            continue
        keys = kv[addr]
        scores = q[row] @ keys.T / 16
        maximum[row] = scores.amax(dim=1)
        lse[row] = scores.logsumexp(dim=1)
        denominator = lse[row] if sink is None else torch.logaddexp(lse[row], sink)
        y[row] = (scores - denominator[:, None]).exp() @ keys[:, :512]
    return y.to(torch.bfloat16), maximum, lse


def _check(actual, expected):
    output, maximum, lse = (t.cpu() for t in actual)
    torch.testing.assert_close(output, expected[0], atol=0.01, rtol=0.01)
    torch.testing.assert_close(maximum, expected[1], atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(lse, expected[2], atol=1e-4, rtol=1e-5)


@pytest.mark.flash_mla_sparse_paged_prefill
@pytest.mark.parametrize("width,with_sink", [(4608, False), (66560, True)])
def test_flash_mla_sparse_paged_prefill(width, with_sink):
    q, cache, table, requests, indices = _inputs(width)
    sink = None
    if with_sink:
        sink = torch.tensor(
            [-torch.inf, 0.0, 2.0, torch.inf, 100.0, -100.0, 3.0, -3.0],
            dtype=torch.float32,
            device=q.device,
        )
    else:
        cache = cache.squeeze(2)

    op = flaggems_vllm.flash_mla_sparse_paged_prefill
    args = (q, cache, table, requests, indices)
    _check(op(*args, 0.0625, sink, context_bound=width), _reference(*args, width, sink))

    # The caller has already handled the mixed batch's two-row decode prefix.
    prefill_args = (q[2:], cache, table, requests[2:], indices[2:])
    output = torch.full((7, 8, 512), 4, dtype=torch.bfloat16, device=q.device)
    maximum = torch.full((7, 8), 4, dtype=torch.float32, device=q.device)
    lse = torch.full_like(maximum, 4)
    out = (output[2:], maximum[2:], lse[2:])
    workspace = (
        torch.empty((7, 2048), dtype=torch.int32, device=q.device),
        torch.empty((7,), dtype=torch.int32, device=q.device),
        torch.empty((2 * 131584,), dtype=torch.float32, device=q.device),
    )

    def run():
        return op(
            *prefill_args,
            0.0625,
            sink,
            context_bound=width,
            out=out,
            workspace=workspace,
        )

    actual = run()
    assert all(x is y for x, y in zip(actual, out))
    _check(actual, _reference(*prefill_args, width, sink))
    if with_sink:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run()
        q.neg_()
        table.copy_(table.roll(1, dims=1))
        indices[3, :257] = 131
        requests[2] = 1
        sink[0] = 4
        graph.replay()
        _check(actual, _reference(*prefill_args, width, sink))
    for tensor in (output, maximum, lse):
        torch.testing.assert_close(tensor[:2], torch.full_like(tensor[:2], 4))


@pytest.mark.flash_mla_sparse_paged_prefill
def test_flash_mla_sparse_paged_prefill_empty_and_invalid():
    q, cache, table, requests, indices = _inputs(4608)
    op = flaggems_vllm.flash_mla_sparse_paged_prefill
    empty = op(
        q[:0], cache, table, requests[:0], indices[:0], 0.0625, context_bound=4608
    )
    assert tuple(t.shape for t in empty) == ((0, 8, 512), (0, 8), (0, 8))
    with pytest.raises(ValueError, match="context"):
        op(q, cache, table, requests, indices, 0.0625, context_bound=4096)
    with pytest.raises(ValueError, match="context"):
        op(q, cache, table, requests, indices, 0.0625, context_bound=66561)

    with pytest.raises(ValueError, match="scale"):
        op(
            q,
            cache,
            table,
            requests,
            indices,
            torch.tensor(0.0625, device=q.device),
            context_bound=4608,
        )
    with pytest.raises(ValueError, match="dtypes"):
        op(q, cache, table, requests.long(), indices, 0.0625, context_bound=4608)
    with pytest.raises(ValueError, match="workspace"):
        invalid = (indices.clone(), requests.clone(), torch.empty(23, device=q.device))
        op(
            q,
            cache,
            table,
            requests,
            indices,
            0.0625,
            context_bound=4608,
            workspace=invalid,
        )


@pytest.mark.flash_mla_sparse_paged_prefill
def test_flash_mla_sparse_paged_prefill_caps_external_wave(monkeypatch):
    args = _inputs(4608)
    q, _, _, requests, indices = args
    prefill = getmodule(flaggems_vllm.flash_mla_sparse_paged_prefill)
    # The wrapper inherits the generic function's __module__ via @wraps.
    tiled = getmodule(flaggems_vllm.flash_mla_sparse_fwd.__code__)
    partial = tiled._tiled_partial
    launched_rows = []

    class RecordingPartial:
        def __getitem__(self, grid):
            launched_rows.append(grid[1])
            return partial[grid]

    # Lower the cap to two rows to reproduce an oversized workspace on a small input.
    scratch_per_row = 131584
    monkeypatch.setattr(prefill, "_MAX_SCRATCH_ELEMENTS", 2 * scratch_per_row)
    monkeypatch.setattr(tiled, "_tiled_partial", RecordingPartial())
    workspace = (
        torch.empty_like(indices),
        torch.empty_like(requests),
        torch.empty((4 * scratch_per_row,), dtype=torch.float32, device=q.device),
    )
    flaggems_vllm.flash_mla_sparse_paged_prefill(
        *args,
        0.0625,
        context_bound=4608,
        workspace=workspace,
    )
    assert launched_rows == [2, 2, 2, 1]
