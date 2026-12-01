# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

from vllm_omni.diffusion.models.kandinsky6 import pipeline_kandinsky6 as pk6

from vllm_omni_torchtpu.patches import _patch_kandinsky6_tpu_ops


def test_patch_kandinsky6_tpu_ops_idempotent():
    _patch_kandinsky6_tpu_ops()
    first = pk6._build_audio_vae
    _patch_kandinsky6_tpu_ops()
    assert pk6._build_audio_vae is first


def test_kandinsky6_vae_tpu_tiling():
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.kandinsky6 import modeling_kandinsky6_vae as k6v

    _patch_kandinsky6_tpu_ops()
    dummy = SimpleNamespace(distributed_executor=None)
    tile, stride = k6v.AutoencoderKLHunyuanVideo.get_enc_optimal_tiling(
        dummy, [1, 3, 33, 480, 864], device="cpu"
    )
    assert tile == (1, 17, 480, 864)
