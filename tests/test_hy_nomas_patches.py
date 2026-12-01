# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

import torch

from vllm_omni_torchtpu.patches import (
    _hy_nomas_sdpa_range_forward,
    _register_hy_nomas_hooks,
    _TpuTileLayout,
)


def test_hy_nomas_range_attention_matches_cpu_flex_attention() -> None:
    _register_hy_nomas_hooks()
    from vllm_omni.diffusion.models.hy_nomas.attention import RangeAttention

    torch.manual_seed(7)
    attn = RangeAttention(softmax_scale=16**-0.5)
    q = torch.randn(2, 48, 4, 16, dtype=torch.float32)
    k = torch.randn(2, 64, 2, 16, dtype=torch.float32)
    v = torch.randn(2, 64, 2, 16, dtype=torch.float32)
    q_mask = torch.ones(2, 48, dtype=torch.bool)
    q_mask[0, 40:] = False
    k_mask = torch.ones(2, 64, dtype=torch.bool)
    k_mask[1, :8] = False
    ranges = [
        [(0, 24, 0, 32), (24, 40, 16, 64)],
        [(0, 48, 8, 56)],
    ]
    with torch.no_grad():
        ref = attn(q, k, v, ranges=ranges, query_mask=q_mask, key_mask=k_mask)
        got = _hy_nomas_sdpa_range_forward(
            attn, q, k, v, ranges=ranges, query_mask=q_mask, key_mask=k_mask
        )
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)

    # Also verify _TpuTileLayout local attention path produces finite outputs.
    th = torch.arange(48) // 12
    tw = (torch.arange(48) // 4) % 3
    layout = _TpuTileLayout(th.clamp(1, 2), th, tw.clamp(1, 1), tw)
    with torch.no_grad():
        tile_out = _hy_nomas_sdpa_range_forward(
            attn, q, q[:, :, :2], q[:, :, :2], block_mask=layout
        )
    assert tile_out.shape == q.shape and torch.isfinite(tile_out).all()
