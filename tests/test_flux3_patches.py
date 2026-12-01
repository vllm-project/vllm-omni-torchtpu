# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

import torch

from vllm_omni_torchtpu.patches import _register_flux3_hooks


def test_flux3_nvtx_and_rope_patches() -> None:
    _register_flux3_hooks()
    from vllm_omni.diffusion.models.flux3 import flux3_transformer

    with torch.cuda.nvtx.range("flux3/unit_test"):
        pos = torch.tensor([[0, 1, 5, 17]], dtype=torch.int64)
        cos_got, sin_got = flux3_transformer._rope(pos, dim=16, theta=10000)

    scale = torch.arange(0, 16, 2, dtype=torch.float64) / 16
    omega = 1.0 / (10000**scale)
    ref_out = torch.einsum("...n,d->...nd", pos.float(), omega)
    torch.testing.assert_close(
        cos_got, torch.cos(ref_out).float(), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        sin_got, torch.sin(ref_out).float(), rtol=1e-5, atol=1e-5
    )
    assert cos_got.dtype == torch.float32 and sin_got.dtype == torch.float32
