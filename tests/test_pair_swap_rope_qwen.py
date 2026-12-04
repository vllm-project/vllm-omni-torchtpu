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
"""CPU tests for the Qwen-Image-only pair-swap RoPE (TpuQwenRotaryEmbedding)."""

import importlib
import importlib.util
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm_omni.diffusion.layers.rope import RotaryEmbedding
from vllm_omni.diffusion.models.qwen_image import qwen_image_transformer
from vllm_omni.platforms.interface import OmniPlatform

from vllm_omni_torchtpu import patches
from vllm_omni_torchtpu import rope as omni_rope
from vllm_omni_torchtpu.platform import OmniTpuPlatform
from vllm_omni_torchtpu.rope import TpuQwenRotaryEmbedding


def _qwen_cos_sin(seq: int, half: int, dtype: torch.dtype):
    gen = torch.Generator().manual_seed(1)
    angles = torch.randn((seq, half), generator=gen) * 3.0
    freqs = torch.polar(torch.ones_like(angles), angles)
    return torch.real(freqs).to(dtype), torch.imag(freqs).to(dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_tpu_qwen_rope_cpu_falls_back_to_native(dtype):
    # Qwen-Image layout: 4-D q/k, 2-D (S, D/2) tables, interleaved.
    x = torch.randn(1, 64, 4, 128, generator=torch.Generator().manual_seed(0)).to(dtype)
    cos, sin = _qwen_cos_sin(64, 64, dtype)
    rope = TpuQwenRotaryEmbedding(is_neox_style=False)
    expected = RotaryEmbedding(is_neox_style=False).forward_native(x, cos, sin)

    # CPU tensors never take the pair-swap path: RotaryEmbedding.forward
    # dispatches to the bound CustomOp method.
    spy = MagicMock(wraps=rope.forward_native)
    rope._forward_method = spy
    out = rope(x, cos, sin)
    spy.assert_called_once_with(x, cos, sin)
    assert torch.equal(out, expected)

    # The pair-swap rotation TPU calls take is bit-exact at op level in bf16.
    direct = omni_rope.apply_rotary_pair_swap(x, cos, sin)
    if dtype == torch.bfloat16:
        assert torch.equal(direct, expected)
    else:
        torch.testing.assert_close(direct, expected, rtol=1e-5, atol=1e-5)


def test_compat_patch_rebinds_qwen_only_and_is_idempotent(monkeypatch):
    monkeypatch.delattr(OmniPlatform, "apply_diffusion_model_patches", raising=False)
    monkeypatch.setattr(qwen_image_transformer, "RotaryEmbedding", RotaryEmbedding)
    monkeypatch.setattr(
        qwen_image_transformer,
        patches._QWEN_PAIR_SWAP_ROPE_SENTINEL,
        False,
        raising=False,
    )
    flux_modules = [
        importlib.import_module(name)
        for name in (
            "vllm_omni.diffusion.models.flux2_klein.flux2_klein_transformer",
            "vllm_omni.diffusion.models.flux2.flux2_transformer",
        )
        if importlib.util.find_spec(name) is not None
    ]
    assert flux_modules
    base_forward = RotaryEmbedding.forward

    patches._patch_qwen_image_pair_swap_rope()
    assert qwen_image_transformer.RotaryEmbedding is TpuQwenRotaryEmbedding
    for mod in flux_modules:
        assert mod.RotaryEmbedding is RotaryEmbedding
    assert RotaryEmbedding.forward is base_forward

    # Second call is a no-op (sentinel).
    monkeypatch.setattr(qwen_image_transformer, "RotaryEmbedding", RotaryEmbedding)
    patches._patch_qwen_image_pair_swap_rope()
    assert qwen_image_transformer.RotaryEmbedding is RotaryEmbedding


def test_compat_patch_skipped_when_platform_hook_exists(monkeypatch):
    monkeypatch.setattr(
        OmniPlatform,
        "apply_diffusion_model_patches",
        classmethod(lambda cls, model, od_config: None),
        raising=False,
    )
    monkeypatch.setattr(qwen_image_transformer, "RotaryEmbedding", RotaryEmbedding)
    monkeypatch.setattr(
        qwen_image_transformer,
        patches._QWEN_PAIR_SWAP_ROPE_SENTINEL,
        False,
        raising=False,
    )
    patches._patch_qwen_image_pair_swap_rope()
    assert qwen_image_transformer.RotaryEmbedding is RotaryEmbedding


def test_qwen_cross_attention_builds_attn_before_rope():
    # The compat patch runs from block 0's Attention.__init__; it only reaches
    # block 0's rope if self.attn is assigned before self.rope.
    src = inspect.getsource(qwen_image_transformer.QwenImageCrossAttention.__init__)
    attn_pos = src.find("self.attn =")
    rope_pos = src.find("self.rope =")
    assert attn_pos != -1 and rope_pos != -1, "QwenImageCrossAttention changed"
    assert attn_pos < rope_pos, (
        "QwenImageCrossAttention now builds self.rope before self.attn; "
        "_patch_qwen_image_pair_swap_rope misses block 0."
    )


def _stub_qwen_transformer() -> torch.nn.Module:
    cls = qwen_image_transformer.QwenImageTransformer2DModel
    transformer = cls.__new__(cls)
    torch.nn.Module.__init__(transformer)
    blocks = torch.nn.ModuleList()
    for _ in range(2):
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.rope = RotaryEmbedding(is_neox_style=False)
        blocks.append(block)
    transformer.transformer_blocks = blocks
    return transformer


def test_platform_hook_rewrites_qwen_rope_only():
    od_config = SimpleNamespace(model_class_name="QwenImageEditPipeline")
    qwen = SimpleNamespace(transformer=_stub_qwen_transformer())
    OmniTpuPlatform.apply_diffusion_model_patches(qwen, od_config)
    ropes = [m.attn.rope for m in qwen.transformer.transformer_blocks]
    assert all(type(r) is TpuQwenRotaryEmbedding for r in ropes)
    assert all(r.interleaved and r.half_head_dim for r in ropes)

    other = torch.nn.Module()
    other.rope = RotaryEmbedding(is_neox_style=False)
    other_rope = other.rope
    flux = SimpleNamespace(transformer=other)
    OmniTpuPlatform.apply_diffusion_model_patches(flux, od_config)
    assert other.rope is other_rope
    OmniTpuPlatform.apply_diffusion_model_patches(SimpleNamespace(), od_config)


def test_pair_swap_compiles_with_empty_matrix_cache():
    # Dynamo sets torch.compiler.is_compiling() while tracing, so the traced
    # call takes _pair_swap_matrix's on-device branch; the empty host cache
    # must stay empty and no device copy may appear in the graph.
    from torch._dynamo.testing import CompileCounterWithBackend
    from torch._dynamo.utils import counters

    omni_rope._host_pair_swap_matrix.cache_clear()
    torch._dynamo.reset()
    counters.clear()
    cnt = CompileCounterWithBackend("aot_eager")
    fn = torch.compile(
        omni_rope.apply_rotary_pair_swap, backend=cnt, fullgraph=True, dynamic=False
    )
    x = torch.randn(1, 16, 2, 32).bfloat16()
    cos, sin = _qwen_cos_sin(16, 16, torch.bfloat16)
    try:
        out = fn(x, cos, sin)
        assert cnt.frame_count == 1
        assert len(cnt.graphs) == 1
        assert sum(counters["graph_break"].values()) == 0
        assert omni_rope._host_pair_swap_matrix.cache_info().currsize == 0
        for node in cnt.graphs[0].graph.nodes:
            if node.op == "call_method" and node.target == "to":
                assert not any(
                    isinstance(a, torch.device)
                    for a in (*node.args, *node.kwargs.values())
                )
                assert "device" not in node.kwargs
        expected = RotaryEmbedding(is_neox_style=False).forward_native(x, cos, sin)
        assert torch.equal(out, expected)
    finally:
        torch._dynamo.reset()
        omni_rope._host_pair_swap_matrix.cache_clear()
