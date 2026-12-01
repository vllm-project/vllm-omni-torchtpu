# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

import torch
from vllm_omni.diffusion.models.sana_wm import sana_wm_transformer as swt
from vllm_omni.diffusion.models.sana_wm import ucpe

from vllm_omni_torchtpu.patches import (
    _apply_real_pair_rope,
    _patch_sana_wm_tpu_ops,
)


def test_sana_wm_real_pair_rope_matches_complex_reference():
    torch.manual_seed(0)
    rope = swt.SanaWmWanRotaryPosEmbed(attention_head_dim=128)
    freqs = rope((2, 4, 6), torch.device("cpu"))  # (1, 1, 48, 64) complex128
    hidden = torch.randn(1, 48, 4, 128, dtype=torch.bfloat16).permute(0, 2, 3, 1)

    ref = swt.SanaWmSelfAttention._apply_rotary_emb(hidden, freqs)
    got = (
        _apply_real_pair_rope(hidden.permute(0, 1, 3, 2), freqs, inverse=False)
        .permute(0, 1, 3, 2)
        .type_as(hidden)
    )
    torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)

    freqs_2d = freqs.squeeze(0).squeeze(0)[:, :32]
    cam_x = torch.randn(1, 2, 48, 64, dtype=torch.float32)
    for inv in (False, True):
        ref_cam = ucpe._apply_complex_rope(cam_x, freqs_2d, inverse=inv)
        got_cam = _apply_real_pair_rope(cam_x, freqs_2d, inverse=inv).to(cam_x.dtype)
        torch.testing.assert_close(got_cam, ref_cam, atol=1e-5, rtol=1e-5)


def test_patch_sana_wm_tpu_ops_idempotent():
    _patch_sana_wm_tpu_ops()
    first = swt.SanaWmWanRotaryPosEmbed.forward
    _patch_sana_wm_tpu_ops()
    assert swt.SanaWmWanRotaryPosEmbed.forward is first


def test_sana_wm_ensure_vae_disables_spatial_tiling():
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.sana_wm import pipeline_sana_wm as psw

    _patch_sana_wm_tpu_ops()
    dummy = SimpleNamespace(
        vae=SimpleNamespace(use_tiling=True, to=lambda **kw: None),
        device=torch.device("cpu"),
    )
    psw.SanaWmPipeline._ensure_vae(
        dummy, device=torch.device("cpu"), dtype=torch.float32
    )
    assert dummy.vae.use_tiling is False
