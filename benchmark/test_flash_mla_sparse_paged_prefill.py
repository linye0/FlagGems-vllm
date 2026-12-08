# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.flash_mla_sparse_paged_prefill import _translate_topk_slots

from . import base


class PagedSparsePrefillBenchmark(base.Benchmark):
    def __init__(self, native):
        self.native = native
        super().__init__(
            "flash_mla_sparse_paged_prefill",
            self.native_prefill,
            [torch.bfloat16],
            gems_op=flaggems_vllm.flash_mla_sparse_paged_prefill,
        )

    def set_shapes(self, shape_file_path=None):
        self.shape_desc = "query rows, context bound, index pattern"
        self.shapes = [
            (512, 4608, "near"),
            (512, 4608, "spread"),
            (2048, 16384, "near"),
            (2048, 66560, "spread"),
        ]

    def record_shapes(self, *args, **kwargs):
        return args[0].shape[0], kwargs["context_bound"], self.index_pattern

    def get_input_iter(self, dtype):
        device = flaggems_vllm.device
        generator = torch.Generator(device).manual_seed(677)
        for rows, width, pattern in self.shapes:
            self.index_pattern = pattern
            pages = width // 64
            q = torch.randn(
                (rows, 8, 576), device=device, dtype=dtype, generator=generator
            )
            cache = torch.randn(
                (pages, 64, 576), device=device, dtype=dtype, generator=generator
            )
            table = torch.stack(
                [
                    torch.randperm(
                        pages, dtype=torch.int32, device=device, generator=generator
                    ),
                    torch.randperm(
                        pages, dtype=torch.int32, device=device, generator=generator
                    ),
                ]
            )
            requests = torch.arange(rows, dtype=torch.int32, device=device) % 2
            if pattern == "spread":
                indices = torch.randint(
                    0,
                    width,
                    (rows, 2048),
                    device=device,
                    dtype=torch.int32,
                    generator=generator,
                )
            else:
                starts = (torch.arange(rows, device=device, dtype=torch.int32) * 7) % (
                    width - 2048
                )
                indices = starts[:, None] + torch.arange(
                    2048, dtype=torch.int32, device=device
                )
            sink = torch.randn(8, device=device, generator=generator)
            workspace = (
                torch.empty_like(indices),
                torch.empty_like(requests),
                torch.empty(8 * 1024**2, dtype=torch.float32, device=device),
            )
            output = torch.empty((rows, 8, 512), dtype=dtype, device=device)
            maximum = torch.empty((rows, 8), dtype=torch.float32, device=device)
            out = output, maximum, torch.empty_like(maximum)
            self.padded_q = torch.zeros((rows, 64, 576), dtype=dtype, device=device)
            self.padded_sink = torch.full(
                (64,), -torch.inf, dtype=torch.float32, device=device
            )
            yield (
                q,
                cache,
                table,
                requests,
                indices,
                0.0625,
                sink,
                {"context_bound": width, "out": out, "workspace": workspace},
            )

    def native_prefill(
        self,
        q,
        cache,
        table,
        requests,
        indices,
        sm_scale,
        attn_sink,
        *,
        context_bound,
        out,
        workspace,
    ):
        rows = q.shape[0]
        slots, lengths, _ = workspace
        # Include the same logical-to-physical translation in the native baseline.
        _translate_topk_slots[(rows,)](
            indices,
            table,
            requests,
            slots,
            lengths,
            *table.shape,
            cache.shape[0],
            context_bound,
            2048,
            64,
            num_warps=4,
            num_stages=1,
        )
        self.padded_q[:, :8].copy_(q)
        self.padded_sink[:8].copy_(attn_sink)
        y, high, lse = self.native(
            self.padded_q,
            cache.view(-1, 1, 576),
            slots.view(rows, 1, 2048),
            sm_scale,
            attn_sink=self.padded_sink,
            topk_length=lengths,
        )
        out[0].copy_(y[:, :8])
        out[1].copy_(high[:, :8])
        out[2].copy_(lse[:, :8])
        return out


@pytest.mark.flash_mla_sparse_paged_prefill
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
    reason="MetaX C550 required",
)
@torch.inference_mode()
def test_flash_mla_sparse_paged_prefill_benchmark():
    device = flaggems_vllm.device
    if "c550" not in torch.cuda.get_device_name(device).lower():
        pytest.skip("MetaX C550 required")
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    PagedSparsePrefillBenchmark(native.flash_mla_sparse_fwd).run()
