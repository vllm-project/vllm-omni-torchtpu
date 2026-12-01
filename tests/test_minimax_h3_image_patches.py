# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

from vllm_omni_torchtpu.patches import _register_minimax_h3_image_hooks


def test_minimax_h3_image_rebinds_tpu_broadcast() -> None:
    _register_minimax_h3_image_hooks()
    from vllm_omni.diffusion.models.minimax_h3 import (
        image_vae,
        pipeline_minimax_h3,
        pipeline_minimax_h3_image,
    )

    assert (
        pipeline_minimax_h3_image._broadcast_tensor
        is pipeline_minimax_h3._broadcast_tensor
    )
    assert getattr(
        image_vae.MiniMaxH3ImageVAE.decode_latent, "_tpu_h3_img_patched", False
    )
    assert getattr(image_vae._run_tiles, "_tpu_h3_img_patched", False)
