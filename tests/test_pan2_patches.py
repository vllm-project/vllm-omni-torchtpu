# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch

from vllm_omni_torchtpu.patches import _pan2_cpu_staged_rope, _register_pan2_hooks


def test_pan2_guardrail_default_and_rope_parity() -> None:
    _register_pan2_hooks()
    from vllm_omni.diffusion.models.pan2 import pan2_transformer
    from vllm_omni.diffusion.utils import guardrail_utils

    cfg_default = SimpleNamespace(model_config={})
    assert guardrail_utils.is_guardrails_enabled(cfg_default) is False
    cfg_explicit = SimpleNamespace(model_config={"guardrails": True})
    assert guardrail_utils.is_guardrails_enabled(cfg_explicit) is True

    rope = pan2_transformer.PAN2RotaryPosEmbed(
        patch_size=2,
        patch_size_t=1,
        rope_dim=(16, 24, 24),
        theta=10000.0,
        temporal_scale=1.0,
    )
    x = torch.randn(1, 16, 3, 8, 10)
    cos_ref, sin_ref = rope(x)
    cos_got, sin_got = _pan2_cpu_staged_rope(
        rope, x, pan2_transformer.get_1d_rotary_pos_embed
    )
    torch.testing.assert_close(cos_got, cos_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(sin_got, sin_ref, rtol=1e-6, atol=1e-6)

    from vllm_omni.diffusion.distributed.autoencoders import (
        distributed_vae_executor,
    )

    assert getattr(
        distributed_vae_executor.DistributedVaeExecutor._compute_global_padding_shape,
        "_tpu_pan2_patched",
        False,
    )


def test_pan2_omni_base_replaces_cfg_parallel_with_ulysses() -> None:
    from vllm_omni_torchtpu.patches import _patch_pan2_omni_base

    captured = {}

    class _DummyOmniBase:
        def __init__(self, model: str, **kwargs):
            captured["model"] = model
            captured["kwargs"] = kwargs

    _patch_pan2_omni_base(SimpleNamespace(OmniBase=_DummyOmniBase))
    _DummyOmniBase("IFM/PAN2", ulysses_degree=2, cfg_parallel_size=2)
    assert captured["kwargs"] == {"ulysses_degree": 4}
