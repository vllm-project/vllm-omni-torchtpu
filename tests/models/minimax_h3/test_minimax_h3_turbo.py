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
"""CPU tests for the load-time LightX2V Turbo LoRA fusion on MiniMax-H3."""

from __future__ import annotations

import os
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_omni_torchtpu import minimax_h3_turbo

_TURBO_FL2V = "minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors"


class _FakeFusion:
    def __init__(self) -> None:
        self.source = Path("/tmp/" + _TURBO_FL2V)
        self.fused: list[str] = []
        self.validated: set[str] | None = None

    def fuse(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        self.fused.append(name)
        return tensor + 1

    def validate_fully_applied(self, loaded: set[str]) -> None:
        self.validated = set(loaded)


def _fake_pipeline_module() -> types.ModuleType:
    module = types.ModuleType("fake_pipeline_minimax_h3")

    class MiniMaxH3Pipeline:
        _fasth3 = None
        _vdn = None

        def __init__(self) -> None:
            self.od_config = SimpleNamespace(lora_backend="distill", lora_path="x")
            self.received: dict[str, torch.Tensor] = {}

        def load_weights(self, weights):
            for name, tensor in weights:
                self.received[name] = tensor
            return set(self.received)

        @property
        def lora_is_fused(self) -> bool:
            return False

    module.MiniMaxH3Pipeline = MiniMaxH3Pipeline
    return module


def test_turbo_fusion_patch_fuses_only_target_stream(monkeypatch) -> None:
    module = _fake_pipeline_module()
    fusion = _FakeFusion()
    monkeypatch.setattr(
        minimax_h3_turbo,
        "resolve_tpu_turbo_fusion",
        lambda od_config, pipeline: ("transformer.", fusion),
    )
    assert minimax_h3_turbo.patch_minimax_h3_turbo_lora_fusion(module)
    # Idempotent.
    assert not minimax_h3_turbo.patch_minimax_h3_turbo_lora_fusion(module)

    pipe = module.MiniMaxH3Pipeline()
    assert pipe.lora_is_fused
    loaded = pipe.load_weights(
        [
            ("transformer.blocks.0.attn.qkv_proj.weight", torch.zeros(2)),
            ("transformer.blocks.0.mlp.fc1.weight", torch.zeros(2)),
            ("text_encoder.model.embed.weight", torch.zeros(2)),
        ]
    )
    assert fusion.fused == ["blocks.0.attn.qkv_proj.weight", "blocks.0.mlp.fc1.weight"]
    assert fusion.validated == {
        "blocks.0.attn.qkv_proj.weight",
        "blocks.0.mlp.fc1.weight",
    }
    assert torch.equal(
        pipe.received["transformer.blocks.0.mlp.fc1.weight"], torch.ones(2)
    )
    assert torch.equal(pipe.received["text_encoder.model.embed.weight"], torch.zeros(2))
    assert "text_encoder.model.embed.weight" in loaded


def test_turbo_fusion_patch_passthrough_without_adapter(monkeypatch) -> None:
    module = _fake_pipeline_module()
    monkeypatch.setattr(
        minimax_h3_turbo, "resolve_tpu_turbo_fusion", lambda od_config, pipeline: None
    )
    assert minimax_h3_turbo.patch_minimax_h3_turbo_lora_fusion(module)
    pipe = module.MiniMaxH3Pipeline()
    assert not pipe.lora_is_fused
    pipe.lora_is_fused = True
    assert pipe.lora_is_fused
    pipe.load_weights([("transformer.blocks.0.mlp.fc1.weight", torch.zeros(2))])
    assert torch.equal(
        pipe.received["transformer.blocks.0.mlp.fc1.weight"], torch.zeros(2)
    )


def test_resolve_turbo_fusion_ignores_peft_backend() -> None:
    od_config = SimpleNamespace(
        lora_backend="peft", lora_path="/nonexistent.safetensors"
    )
    assert (
        minimax_h3_turbo.resolve_tpu_turbo_fusion(od_config, SimpleNamespace()) is None
    )


def _cached_turbo_file() -> Path | None:
    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        return None
    snapshots = (
        Path(hf_home) / "hub" / "models--lightx2v--Minimax-h3-Turbo" / "snapshots"
    )
    if not snapshots.is_dir():
        return None
    for snap in sorted(snapshots.iterdir()):
        candidate = snap / _TURBO_FL2V
        if candidate.is_file():
            return candidate
    return None


def test_resolve_turbo_fusion_real_v12_artifact() -> None:
    """Map the published v1.2 FL2VA adapter onto H3's native parameters."""
    lora_file = _cached_turbo_file()
    if lora_file is None:
        pytest.skip("lightx2v/Minimax-h3-Turbo v1.2 adapter is not in HF_HOME")
    pytest.importorskip("vllm_omni.diffusion.models.minimax_h3.fasth3")
    od_config = SimpleNamespace(
        lora_backend="distill", lora_path=os.path.abspath(lora_file), lora_scale=1.0
    )
    pipeline = SimpleNamespace(
        partition="fl2va",
        transformer=SimpleNamespace(arch=SimpleNamespace(attention_head_dim=128)),
    )
    prefix, fusion = minimax_h3_turbo.resolve_tpu_turbo_fusion(od_config, pipeline)
    assert prefix == "transformer."
    patches = fusion._patches
    # 50 DiT blocks + 2 token-refiner blocks, each with a grouped QKV,
    # out_proj, fc1 and fc2 weight.
    assert len(patches) == 52 * 4
    qkv = patches["blocks.0.attn.qkv_proj.weight"]
    assert set(qkv.low_rank) == {"q", "k", "v"}
    a, b = qkv.low_rank["q"]
    assert a.shape == (128, 5376) and b.shape == (7168, 128)
    assert b.dtype == torch.float32
    fc1 = patches["token_refiner.blocks.1.mlp.fc1.weight"]
    assert fc1.layout == "plain"
    with pytest.raises(ValueError, match="loads only Ref2VA"):
        minimax_h3_turbo.resolve_tpu_turbo_fusion(
            od_config,
            SimpleNamespace(partition="ref2va", transformer=pipeline.transformer),
        )
