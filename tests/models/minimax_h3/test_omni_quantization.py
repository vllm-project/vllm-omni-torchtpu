# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU unit tests for TpuOmniFp8Config layer quantization policy."""

from __future__ import annotations

import torch
from vllm.model_executor.layers.linear import LinearBase
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
    _resolve_component_quant_config,
    _resolve_minimax_h3_text_encoder_quant_config,
)
from vllm_omni.quantization.factory import build_quant_config
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedLinearMethod,
)

from vllm_omni_torchtpu.quantization import (
    TpuOmniFp8Config,
    register_omni_tpu_quantization,
)


def test_tpu_omni_fp8_config_minimax_h3_blocks_2_to_46_policy() -> None:
    register_omni_tpu_quantization()
    ignored_boundary = [
        "blocks.0.*",
        "blocks.1.*",
        "blocks.47.*",
        "blocks.48.*",
        "blocks.49.*",
    ]
    cfg = build_quant_config(
        {
            "transformer": {
                "method": "fp8",
                "ignored_layers": ignored_boundary,
            },
            "default": None,
        }
    )
    dit_cfg = _resolve_component_quant_config(cfg, "transformer")
    assert isinstance(dit_cfg, TpuOmniFp8Config)
    assert not dit_cfg.is_checkpoint_fp8_serialized
    assert _resolve_minimax_h3_text_encoder_quant_config(cfg) is None

    dummy = LinearBase(128, 128, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1)
    for skipped_prefix in (
        "blocks.0.attn.qkv_proj",
        "blocks.1.mlp.fc1",
        "blocks.47.attn.qkv_proj",
        "blocks.48.mlp.fc2",
        "blocks.49.attn.out_proj",
        "blocks.5.adaln_proj.linear",
        "condition_proj",
        "token_refiner.blocks.0.attn.qkv_proj",
        "token_refiner.blocks.1.mlp.fc1",
        "time_embedder.proj_in",
        "video_patch_proj",
        "audio_patch_proj",
        "final_layer.adaln_proj.linear",
        "final_layer.video_proj",
        "text_encoder.model.layers.0.self_attn.qkv_proj",
    ):
        method = dit_cfg.get_quant_method(dummy, skipped_prefix)
        assert isinstance(method, VllmUnquantizedLinearMethod), skipped_prefix

    for quant_prefix in (
        "blocks.2.attn.qkv_proj",
        "blocks.2.attn.out_proj",
        "blocks.25.mlp.fc1",
        "blocks.46.mlp.fc2",
    ):
        method = dit_cfg.get_quant_method(dummy, quant_prefix)
        assert isinstance(method, VllmFp8LinearMethodTPU), quant_prefix
