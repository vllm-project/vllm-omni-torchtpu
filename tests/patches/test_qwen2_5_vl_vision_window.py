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
"""Unit tests for src/vllm_omni_torchtpu/patches/qwen2_5_vl_vision_window.py."""

from __future__ import annotations

import json

import pytest
import torch
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as mod
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5_VLVisionConfig,
)

from vllm_omni_torchtpu.patches import qwen2_5_vl_vision_window as patch_mod

# Capture upstream functions at collection, before any test installs patches.
_UPSTREAM_ATTN_FORWARD = mod.Qwen2_5_VLVisionAttention.forward
_UPSTREAM_WINDOW_INDEX = mod.get_vision_window_index

# Qwen2.5-VL vision tower (Qwen-Image-Edit text encoder): window 112 px,
# patch 14, spatial merge 2, 16 heads of head_dim 80.
_WINDOW = dict(spatial_merge_size=2, window_size=112, patch_size=14)
# A 1024x1024 edit image: the Qwen2-VL processor rounds each side to a
# multiple of 28, 1036 px, i.e. a 74x74 patch grid -> 81 windows of 64 tokens,
# 18 edge windows of 16 tokens and one corner window of 4 tokens.
_GRID_1024 = (1, 74, 74)
_ODD_GRIDS = [(1, 46, 62), (1, 64, 64), (1, 38, 90)]


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mod.Qwen2_5_VLVisionAttention, "forward", _UPSTREAM_ATTN_FORWARD
    )
    monkeypatch.setattr(mod, "get_vision_window_index", _UPSTREAM_WINDOW_INDEX)


def _vision_config(impl: str, **kwargs) -> Qwen2_5_VLVisionConfig:
    config = Qwen2_5_VLVisionConfig(**kwargs)
    config._attn_implementation = impl
    assert config._attn_implementation == impl
    return config


def test_grid_1024_window_lengths() -> None:
    # The pass-6 xprof of the Qwen-Image-Edit text encoder shows 5476 vision
    # tokens (bf16[5476,1280]) for the 1024x1024 benchmark image.
    assert _GRID_1024[1] * _GRID_1024[2] == 5476
    _, cu = _UPSTREAM_WINDOW_INDEX(torch.tensor([_GRID_1024]), **_WINDOW)
    lengths = (cu[1:] - cu[:-1]).tolist()
    assert len(lengths) == 100
    assert sorted(set(lengths)) == [4, 16, 64]
    assert (lengths.count(64), lengths.count(16), lengths.count(4)) == (81, 18, 1)


def test_patch_applied_and_idempotent(upstream: None) -> None:
    patch_mod._patch_qwen2_5_vl_vision_window_attention()
    forward = mod.Qwen2_5_VLVisionAttention.forward
    window_index = mod.get_vision_window_index
    patch_mod._patch_qwen2_5_vl_vision_window_attention()
    assert getattr(forward, patch_mod._QWEN2_5_VL_WINDOW_ATTN_PATCHED, False)
    assert forward is not _UPSTREAM_ATTN_FORWARD
    assert window_index is not _UPSTREAM_WINDOW_INDEX
    assert mod.Qwen2_5_VLVisionAttention.forward is forward
    assert mod.get_vision_window_index is window_index


@pytest.mark.parametrize(
    "grids", [[_GRID_1024], *[[g] for g in _ODD_GRIDS], [_GRID_1024, (1, 28, 44)]]
)
def test_window_index_matches_upstream_with_host_lengths(
    upstream: None, grids: list
) -> None:
    patch_mod._patch_qwen2_5_vl_vision_window_attention()
    grid_thw = torch.tensor(grids)
    ref_index, ref_cu = _UPSTREAM_WINDOW_INDEX(grid_thw, **_WINDOW)
    index, cu = mod.get_vision_window_index(grid_thw, **_WINDOW, kwargs={})
    assert torch.equal(index, ref_index) and index.dtype == ref_index.dtype
    assert torch.equal(cu, ref_cu) and cu.dtype == ref_cu.dtype == torch.int32
    assert cu.device == grid_thw.device
    lengths = getattr(cu, patch_mod._HOST_LENGTHS_ATTR)
    assert isinstance(lengths, tuple) and all(isinstance(n, int) for n in lengths)
    assert list(lengths) == (ref_cu[1:] - ref_cu[:-1]).tolist()
    assert min(lengths) > 0  # unique_consecutive removed empty windows


def test_precomputed_window_index_passes_through(upstream: None) -> None:
    patch_mod._patch_qwen2_5_vl_vision_window_attention()
    given_index, given_cu = torch.arange(4), torch.tensor([0, 4], dtype=torch.int32)
    kwargs = {"window_index": given_index, "cu_window_seqlens": given_cu}
    index, cu = mod.get_vision_window_index(
        torch.tensor([_GRID_1024]), **_WINDOW, kwargs=kwargs
    )
    assert index is given_index and cu is given_cu and kwargs == {}
    assert not hasattr(cu, patch_mod._HOST_LENGTHS_ATTR)


def test_window_groups() -> None:
    groups, inverse = patch_mod._window_groups((3, 3, 2), torch.device("cpu"))
    assert [(n, w, t) for n, w, t in groups] == [(3, 2, (0, 6)), (2, 1, (6, 8))]
    assert inverse is None

    lengths = (2, 1, 2, 1, 3)
    groups, inverse = patch_mod._window_groups(lengths, torch.device("cpu"))
    assert [(n, w) for n, w, _ in groups] == [(2, 2), (1, 2), (3, 1)]
    assert groups[0][2].tolist() == [0, 1, 3, 4]
    assert groups[1][2].tolist() == [2, 5]
    assert groups[2][2] == (6, 9)
    order = [0, 1, 3, 4, 2, 5, 6, 7, 8]
    assert [order[i] for i in inverse.tolist()] == list(range(9))


def _attention_inputs(
    seq_len: int,
    dtype: torch.dtype,
    hidden_size: int = 1280,
    head_dim: int = 80,
    seed: int = 0,
):
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(seq_len, hidden_size, generator=gen).to(dtype)
    theta = torch.randn(seq_len, head_dim // 2, generator=gen) * 3
    freqs = torch.cat([theta, theta], dim=-1)
    return hidden, (freqs.cos(), freqs.sin())


def _parity(
    impl: str,
    grids: list,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
    *,
    hidden_size: int = 320,
    num_heads: int = 4,
) -> dict:
    config = _vision_config(impl, hidden_size=hidden_size, num_heads=num_heads)
    torch.manual_seed(0)
    attn = mod.Qwen2_5_VLVisionAttention(config).eval().to(dtype)
    assert attn.head_dim == 80 and attn.num_heads == num_heads
    grid_thw = torch.tensor(grids)
    _, ref_cu = _UPSTREAM_WINDOW_INDEX(grid_thw, **_WINDOW)
    _, cu = mod.get_vision_window_index(grid_thw, **_WINDOW)
    hidden, rotary = _attention_inputs(
        int(ref_cu[-1]), dtype, hidden_size=hidden_size, head_dim=attn.head_dim
    )

    calls = []
    grouped = patch_mod._grouped_window_attention

    def spy(*args, **kwargs):
        calls.append(len(args[5]))
        return grouped(*args, **kwargs)

    monkeypatch.setattr(patch_mod, "_grouped_window_attention", spy)
    with torch.no_grad():
        ref = _UPSTREAM_ATTN_FORWARD(attn, hidden, ref_cu, position_embeddings=rotary)
        out = attn(hidden, cu, position_embeddings=rotary)
    assert calls == [len(getattr(cu, patch_mod._HOST_LENGTHS_ATTR))]
    ref, out = ref.double(), out.double()
    return {
        "max_abs_diff": (ref - out).abs().max().item(),
        "cosine": torch.nn.functional.cosine_similarity(
            ref.flatten(), out.flatten(), dim=0
        ).item(),
        "bit_identical": bool(torch.equal(ref, out)),
    }


@pytest.mark.parametrize("impl", ["sdpa", "eager"])
@pytest.mark.parametrize("grids", [[_GRID_1024], [_GRID_1024, *_ODD_GRIDS]])
def test_grouped_attention_parity(
    upstream: None, monkeypatch: pytest.MonkeyPatch, impl: str, grids: list
) -> None:
    patch_mod._patch_qwen2_5_vl_vision_window_attention()
    # Reduced width (4 heads * head_dim 80 = 320) keeps head_dim and window
    # grid geometry identical while keeping standalone CPU runtime short.
    fp32 = _parity(
        impl, grids, torch.float32, monkeypatch, hidden_size=320, num_heads=4
    )
    bf16 = _parity(
        impl, grids, torch.bfloat16, monkeypatch, hidden_size=320, num_heads=4
    )
    print(
        "PARITY "
        + json.dumps(
            {
                "impl": impl,
                "grids": grids,
                "hidden_size": 320,
                "num_heads": 4,
                "fp32": fp32,
                "bf16": bf16,
            }
        )
    )
    assert fp32["max_abs_diff"] <= 1e-3
    assert bf16["cosine"] >= 0.9999
    assert bf16["max_abs_diff"] <= 2e-2


def test_grouped_attention_parity_full_width_bf16_sdpa(
    upstream: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_mod._patch_qwen2_5_vl_vision_window_attention()
    bf16 = _parity(
        "sdpa",
        [_GRID_1024],
        torch.bfloat16,
        monkeypatch,
        hidden_size=1280,
        num_heads=16,
    )
    print(
        "PARITY "
        + json.dumps(
            {
                "impl": "sdpa",
                "grids": [_GRID_1024],
                "hidden_size": 1280,
                "num_heads": 16,
                "bf16": bf16,
            }
        )
    )
    assert bf16["cosine"] >= 0.9999
    assert bf16["max_abs_diff"] <= 2e-2


def test_without_host_lengths_runs_upstream(upstream: None) -> None:
    patch_mod._patch_qwen2_5_vl_vision_window_attention()
    config = _vision_config("sdpa", hidden_size=1280, num_heads=16)
    torch.manual_seed(0)
    attn = mod.Qwen2_5_VLVisionAttention(config).eval()
    cu = torch.tensor([0, 64, 80, 144], dtype=torch.int32)  # no host lengths
    hidden, rotary = _attention_inputs(144, torch.float32)
    with torch.no_grad():
        ref = _UPSTREAM_ATTN_FORWARD(attn, hidden, cu, position_embeddings=rotary)
        out = attn(hidden, cu, position_embeddings=rotary)
    assert torch.equal(ref, out)


def test_vision_tower_end_to_end(
    upstream: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Small tower with the real window geometry: block 0 windowed, block 1
    # full attention (falls back to upstream), odd edge windows.
    config = _vision_config(
        "sdpa",
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        out_hidden_size=32,
        fullatt_block_indexes=[1],
        temporal_patch_size=2,
        in_channels=3,
        **{k: v for k, v in _WINDOW.items()},
    )
    torch.manual_seed(0)
    model = mod.Qwen2_5_VisionTransformerPretrainedModel(config).eval()
    grid_thw = torch.tensor([(1, 46, 62), (1, 28, 44)])
    pixels = torch.randn(int((grid_thw.prod(-1)).sum()), 3 * 2 * 14 * 14)
    with torch.no_grad():
        ref = model(pixels, grid_thw=grid_thw)
        patch_mod._patch_qwen2_5_vl_vision_window_attention()
        calls = []
        grouped = patch_mod._grouped_window_attention

        def spy(*args, **kwargs):
            calls.append(len(args[5]))
            return grouped(*args, **kwargs)

        monkeypatch.setattr(patch_mod, "_grouped_window_attention", spy)
        out = model(pixels, grid_thw=grid_thw)
    assert len(calls) == 1  # only the windowed block takes the grouped path
    for name in ("last_hidden_state", "pooler_output"):
        a, b = getattr(ref, name), getattr(out, name)
        assert a.shape == b.shape
        assert (a - b).abs().max().item() <= 1e-5


def test_skips_on_signature_or_body_drift(
    upstream: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _drifted_signature(self, hidden_states, cu_seqlens):
        return hidden_states

    monkeypatch.setattr(mod.Qwen2_5_VLVisionAttention, "forward", _drifted_signature)
    patch_mod._patch_qwen2_5_vl_vision_window_attention()
    assert mod.Qwen2_5_VLVisionAttention.forward is _drifted_signature
    assert mod.get_vision_window_index is _UPSTREAM_WINDOW_INDEX

    def _drifted_body(
        self,
        hidden_states,
        cu_seqlens,
        position_embeddings=None,
        max_seqlen=None,
        **kwargs,
    ):
        return hidden_states

    monkeypatch.setattr(mod.Qwen2_5_VLVisionAttention, "forward", _drifted_body)
    patch_mod._patch_qwen2_5_vl_vision_window_attention()
    assert mod.Qwen2_5_VLVisionAttention.forward is _drifted_body
    assert mod.get_vision_window_index is _UPSTREAM_WINDOW_INDEX
