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
"""Unit and 8-device CPU exactness tests for opt-in Wan2.2 HLO glue cleanups."""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np
import pytest
import torch
from jax.sharding import Mesh, PartitionSpec
from torch import nn
from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
    WanTransformer3DModel,
)

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E
from vllm_omni_torchtpu.kernels.megakernels.wan import wan_lane_pad
from vllm_omni_torchtpu.kernels.megakernels.wan.ring_attention import (
    ring_fixed_m_operands_from_stats,
)
from vllm_omni_torchtpu.patches import wan_hlo_glue

_UPSTREAM_MODEL_FORWARD = WanTransformer3DModel.forward
_UPSTREAM_LOAD_WEIGHTS = WanTransformer3DModel.load_weights
_UPSTREAM_SHARD_WITH_AUTO_PAD = sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad


def _reset_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WanTransformer3DModel, "forward", _UPSTREAM_MODEL_FORWARD)
    monkeypatch.setattr(WanTransformer3DModel, "load_weights", _UPSTREAM_LOAD_WEIGHTS)
    monkeypatch.setattr(
        sp_hooks.SequenceParallelSplitHook,
        "_shard_with_auto_pad",
        _UPSTREAM_SHARD_WITH_AUTO_PAD,
    )


def test_wan_hlo_glue_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, raising=False)
    monkeypatch.delenv(wan_hlo_glue.WAN_E2_GAPS_OPT_ENV, raising=False)
    _reset_patches(monkeypatch)

    assert not wan_hlo_glue.wan_hlo_glue_enabled()
    assert not wan_hlo_glue._e2_gaps_opt_enabled()

    wan_hlo_glue.patch_wan_hlo_glue()
    assert WanTransformer3DModel.forward is _UPSTREAM_MODEL_FORWARD


def test_wan_hlo_glue_master_flag_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    assert wan_hlo_glue.wan_hlo_glue_enabled()

    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "0")
    assert not wan_hlo_glue.wan_hlo_glue_enabled()


def test_wan_lane_pad_contiguous_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    from vllm_omni_torchtpu.kernels.megakernels.wan import wan_lane_pad

    class _DummyCtx:
        sp_original_seq_len = None
        sp_padding_size = 0
        sp_ring_shard_padded = False

    monkeypatch.setenv(wan_lane_pad.WAN_LANE_PAD_ENV, "1")
    monkeypatch.setattr(wan_lane_pad, "_PATCHED", "_test_lp_patched")
    orig_shard = sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad
    try:
        sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad = (
            lambda self, x, dim, sg: x
        )
        wan_lane_pad.patch_wan_lane_pad()
        fn = sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad

        x = torch.randn(1, 300, 16)
        import vllm_omni.diffusion.distributed.parallel_state as ps
        import vllm_omni.diffusion.forward_context as fc

        monkeypatch.setattr(ps, "get_sequence_parallel_world_size", lambda: 2)
        monkeypatch.setattr(ps, "get_ring_parallel_world_size", lambda: 1)
        monkeypatch.setattr(ps, "get_ring_parallel_rank", lambda: 0)
        monkeypatch.setattr(ps, "get_ulysses_parallel_world_size", lambda: 2)
        monkeypatch.setattr(ps, "get_ulysses_parallel_rank", lambda: 0)
        monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)

        monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
        monkeypatch.setattr(fc, "get_forward_context", lambda: _DummyCtx())
        out = fn(None, x, 1, None)
        # chunk(2, dim=1) on shape (1, 512, 16) is non-contiguous unless copied.
        assert out.shape == (1, 256, 16)
        assert out.is_contiguous()
    finally:
        sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad = orig_shard


def _make_packed_stats_runner(mesh: Mesh, spec_st: PartitionSpec, head_dim: int):
    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=spec_st,
        out_specs=(
            PartitionSpec("ring", "uly", None, None),
            PartitionSpec("ring", "uly"),
        ),
        check_vma=False,
    )
    def _fn(st_s):
        mk, ok = ring_fixed_m_operands_from_stats(
            st_s[:, 0, 0],
            head_dim=head_dim,
            score_scale=1.0 / math.sqrt(head_dim) * LOG2_E,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=24,
        )
        return mk[None, None], ok[None, None]

    return _fn


@pytest.mark.parametrize("trigger_outlier", [False, True])
def test_ring_packed_stats_ar_matches_reference(
    monkeypatch: pytest.MonkeyPatch, trigger_outlier: bool
) -> None:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"Need >=4 JAX devices, found {len(devs)}")

    rng = np.random.default_rng(123 + int(trigger_outlier))
    ring_size, uly_size = 2, 2
    b, h, d = 1, 8, 32
    cols = d + 3
    stats = rng.normal(0.0, 2.0, (b, ring_size, uly_size, h, cols)).astype(np.float32)
    stats[..., d:] = np.abs(stats[..., d:]) + 0.5
    if trigger_outlier:
        # Rank (ring=1, uly=0) has an outlier V norm that trips v_max_bound.
        stats[:, 1, 0, 3, d + 2] = 500.0

    mesh = Mesh(np.array(devs[:4]).reshape(ring_size, uly_size), ("ring", "uly"))
    spec_st = PartitionSpec(None, "ring", "uly", None, None)

    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "0")
    mk_ref, ok_ref = _make_packed_stats_runner(mesh, spec_st, d)(jax.device_put(stats))

    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")
    pack_fn = _make_packed_stats_runner(mesh, spec_st, d)
    mk_pack, ok_pack = pack_fn(jax.device_put(stats))

    np.testing.assert_allclose(
        np.asarray(mk_pack), np.asarray(mk_ref), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(np.asarray(ok_pack), np.asarray(ok_ref))
    assert bool(np.all(np.asarray(ok_pack)) == (not trigger_outlier))


def test_sp_frame_sliced_patch_embed_parity_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SP frame-sliced Conv3d matches full Conv3d+lane_pad across all ranks."""
    from types import ModuleType

    from vllm_omni.diffusion import forward_context as fc_mod
    from vllm_omni.diffusion.hooks.base import HookRegistry
    from vllm_omni.diffusion.hooks.sequence_parallel import SequenceParallelInput

    _reset_patches(monkeypatch)
    monkeypatch.setenv(wan_hlo_glue.WAN_HLO_GLUE_ENV, "1")

    torch.manual_seed(7)
    # Use small Wan2.2-like geometry: F=7, H_out=8, W_out=8 -> 64 tok/frame, 448 total.
    # ring=2 -> 224/ring; uly=2 -> ring_lane_pad_spec(448, 2, 2) = (256, 32).
    x = torch.randn(1, 4, 7, 16, 16, dtype=torch.bfloat16)
    state = {"ring": 0, "uly": 0}
    ctx = fc_mod.ForwardContext()

    class _DummyWanModel(WanTransformer3DModel):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.patch_embedding = (
                nn.Conv3d(4, 16, kernel_size=(1, 2, 2), stride=(1, 2, 2), bias=True)
                .to(torch.bfloat16)
                .eval()
            )
            self._sp_shard_point = nn.Identity()

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            hidden_states = self.patch_embedding(hidden_states)
            hidden_states = hidden_states.flatten(2).transpose(1, 2)
            return self._sp_shard_point(hidden_states)

    model = _DummyWanModel()
    HookRegistry.get_or_create(model._sp_shard_point).register_hook(
        "sp_split",
        sp_hooks.SequenceParallelSplitHook(
            metadata={"input": SequenceParallelInput(split_dim=1, auto_pad=True)},
            config=SimpleNamespace(ulysses_degree=2, ring_degree=2),
        ),
    )

    ref_full = model.patch_embedding(x).flatten(2).transpose(1, 2)
    dummy_ps = ModuleType("vllm_omni.diffusion.distributed.parallel_state")
    dummy_ps.get_sequence_parallel_world_size = lambda: 4
    dummy_ps.get_ring_parallel_world_size = lambda: 2
    dummy_ps.get_ulysses_parallel_world_size = lambda: 2
    dummy_ps.get_ring_parallel_rank = lambda: state["ring"]
    dummy_ps.get_ulysses_parallel_rank = lambda: state["uly"]

    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc_mod, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(wan_lane_pad, "wan_lane_pad_enabled", lambda: True)
    wan_lane_pad.patch_wan_lane_pad()
    wan_hlo_glue._patch_sp_split_hook()
    wan_hlo_glue._maybe_wrap_patch_embedding(model)
    cpu_check = functools.partial(
        wan_hlo_glue._can_slice_patch_embed_frames, require_tpu=False
    )

    with (
        patch.dict(
            "sys.modules",
            {"vllm_omni.diffusion.distributed.parallel_state": dummy_ps},
        ),
        patch.object(wan_hlo_glue, "_can_slice_patch_embed_frames", cpu_check),
    ):
        for rr in (0, 1):
            for ur in (0, 1):
                state["ring"] = rr
                state["uly"] = ur
                ctx.sp_original_seq_len = None
                ctx.sp_padding_size = 0
                ctx.sp_ring_shard_padded = False

                rs = ref_full.chunk(2, dim=1)[rr]
                pad = torch.cat([rs, rs.new_zeros((1, 32, 16))], dim=1)
                expected = pad.chunk(2, dim=1)[ur].contiguous()

                tok_m = wan_hlo_glue._DEFER_MODEL.set(model)
                tok_p = wan_hlo_glue._PENDING_PATCH_EMBED.set(None)
                try:
                    actual = model(x)
                finally:
                    wan_hlo_glue._PENDING_PATCH_EMBED.reset(tok_p)
                    wan_hlo_glue._DEFER_MODEL.reset(tok_m)

                torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
                assert actual.is_contiguous()
                assert ctx.sp_original_seq_len == 448
                assert ctx.sp_padding_size == 64
                assert ctx.sp_ring_shard_padded is True

        # Fallback when SequenceParallelSplitHook is absent (returns full 5D Conv3d).
        model_no_sp = _DummyWanModel()
        ref_no_sp = model_no_sp.patch_embedding(x).flatten(2).transpose(1, 2)
        wan_hlo_glue._maybe_wrap_patch_embedding(model_no_sp)
        with patch.object(wan_hlo_glue, "_can_slice_patch_embed_frames", cpu_check):
            tok_m = wan_hlo_glue._DEFER_MODEL.set(model_no_sp)
            tok_p = wan_hlo_glue._PENDING_PATCH_EMBED.set(None)
            try:
                out_full = model_no_sp(x)
            finally:
                wan_hlo_glue._PENDING_PATCH_EMBED.reset(tok_p)
                wan_hlo_glue._DEFER_MODEL.reset(tok_m)
            torch.testing.assert_close(out_full, ref_no_sp, atol=0.0, rtol=0.0)

        # Verify vllm Conv3dLayer (used by WanTransformer3DModel.patch_embedding).
        from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.conv import Conv3dLayer

        with set_current_vllm_config(
            VllmConfig(device_config=DeviceConfig(device="cpu"))
        ):
            c3d = Conv3dLayer(
                4,
                16,
                kernel_size=(1, 2, 2),
                stride=(1, 2, 2),
                bias=True,
                params_dtype=torch.bfloat16,
            ).eval()
        with torch.no_grad():
            c3d.weight.copy_(model.patch_embedding.weight)
            c3d.bias.copy_(model.patch_embedding.bias)

        class _DummyConv3dLayerModel(WanTransformer3DModel):
            def __init__(self) -> None:
                nn.Module.__init__(self)
                self.patch_embedding = c3d
                self._sp_shard_point = nn.Identity()

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                hidden_states = self.patch_embedding(hidden_states)
                hidden_states = hidden_states.flatten(2).transpose(1, 2)
                return self._sp_shard_point(hidden_states)

        model_c3d = _DummyConv3dLayerModel()
        HookRegistry.get_or_create(model_c3d._sp_shard_point).register_hook(
            "sp_split",
            sp_hooks.SequenceParallelSplitHook(
                metadata={"input": SequenceParallelInput(split_dim=1, auto_pad=True)},
                config=SimpleNamespace(ulysses_degree=2, ring_degree=2),
            ),
        )
        wan_hlo_glue._maybe_wrap_patch_embedding(model_c3d)
        state["ring"] = 1
        state["uly"] = 0
        ctx.sp_original_seq_len = None
        ctx.sp_padding_size = 0
        ctx.sp_ring_shard_padded = False
        rs = ref_full.chunk(2, dim=1)[1]
        pad = torch.cat([rs, rs.new_zeros((1, 32, 16))], dim=1)
        expected_c3d = pad.chunk(2, dim=1)[0].contiguous()
        tok_m = wan_hlo_glue._DEFER_MODEL.set(model_c3d)
        tok_p = wan_hlo_glue._PENDING_PATCH_EMBED.set(None)
        try:
            actual_c3d = model_c3d(x)
        finally:
            wan_hlo_glue._PENDING_PATCH_EMBED.reset(tok_p)
            wan_hlo_glue._DEFER_MODEL.reset(tok_m)
        torch.testing.assert_close(actual_c3d, expected_c3d, atol=0.0, rtol=0.0)
        assert actual_c3d.storage_offset() == 0
        assert actual_c3d.is_contiguous()
        assert (
            actual_c3d.untyped_storage().size()
            == actual_c3d.numel() * actual_c3d.element_size()
        )
