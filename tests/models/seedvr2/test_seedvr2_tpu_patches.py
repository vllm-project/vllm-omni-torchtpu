# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

from vllm_omni.diffusion.utils import hf_utils

from vllm_omni_torchtpu.patches import (
    _patch_seedvr2_native_model_resolution,
    _patch_seedvr2_tpu_ops,
)


def test_seedvr2_native_resolution(tmp_path):
    _patch_seedvr2_native_model_resolution()
    assert (
        hf_utils.resolve_native_diffusion_model_class("ByteDance-Seed/SeedVR2-3B")
        == "SeedVR2Pipeline"
    )
    for fname in (
        "seedvr2_ema_3b_fp16.safetensors",
        "ema_vae_fp16.safetensors",
        "pos_emb.pt",
    ):
        (tmp_path / fname).write_bytes(b"0")
    assert (
        hf_utils.resolve_native_diffusion_model_class(str(tmp_path))
        == "SeedVR2Pipeline"
    )
    _patch_seedvr2_tpu_ops()

    pth_dir = tmp_path / "pth_snap"
    pth_dir.mkdir()
    for fname in ("seedvr2_ema_3b.pth", "ema_vae.pth", "pos_emb.pt"):
        (pth_dir / fname).write_bytes(b"0")
    assert (
        hf_utils.resolve_native_diffusion_model_class(str(pth_dir)) == "SeedVR2Pipeline"
    )
