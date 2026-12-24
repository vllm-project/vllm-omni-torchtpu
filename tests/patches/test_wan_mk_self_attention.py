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
"""CPU tests of the Wan self-attention megakernel hooks, with a fake op."""

import contextlib
from types import SimpleNamespace

import pytest
import torch
import vllm_omni.diffusion.distributed.parallel_state as ps
import vllm_omni.diffusion.forward_context as fc
from vllm_omni.diffusion.hooks import sequence_parallel as sp
from vllm_omni.diffusion.models.wan2_2 import wan2_2_transformer as wan

from vllm_omni_torchtpu.kernels.megakernels.wan import self_attention as kernels
from vllm_omni_torchtpu.patches import wan_mk_self_attention as mk


@contextlib.contextmanager
def _active(plan):
    token = mk._plan.set(plan)
    try:
        yield
    finally:
        mk._plan.reset(token)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(mk.WAN_MK_SELF_ATTN_ENV, raising=False)
    before = (
        wan.WanTransformer3DModel.forward,
        wan.WanTransformerBlock.forward,
        sp.SequenceParallelSplitHook._shard_with_auto_pad,
        sp.SequenceParallelGatherHook.post_forward,
    )
    mk.patch_wan_mk_self_attention()
    assert before == (
        wan.WanTransformer3DModel.forward,
        wan.WanTransformerBlock.forward,
        sp.SequenceParallelSplitHook._shard_with_auto_pad,
        sp.SequenceParallelGatherHook.post_forward,
    )


def test_patch_is_installed_once(monkeypatch):
    monkeypatch.setenv(mk.WAN_MK_SELF_ATTN_ENV, "1")
    for cls, name in (
        (wan.WanTransformer3DModel, "forward"),
        (wan.WanTransformerBlock, "forward"),
        (sp.SequenceParallelSplitHook, "_shard_with_auto_pad"),
        (sp.SequenceParallelGatherHook, "post_forward"),
    ):
        # Restores the original after the test.
        monkeypatch.setattr(cls, name, getattr(cls, name))
    mk.patch_wan_mk_self_attention()
    first = wan.WanTransformerBlock.forward
    mk.patch_wan_mk_self_attention()
    assert wan.WanTransformerBlock.forward is first


def _hooks():
    """Patched split and gather hooks over recording stand-ins."""

    class Split:
        def _shard_with_auto_pad(self, x, dim, shard_group):
            return "stock"

    class Gather:
        metadata = (SimpleNamespace(gather_dim=1),)

        def post_forward(self, module, output):
            return output

    mk._patch_split_hook(Split)
    mk._patch_gather_hook(Gather)
    return Split(), Gather()


@pytest.mark.parametrize("dim", [0, 1])
def test_split_pads_each_ring_shard_and_gather_removes_it(monkeypatch, dim):
    split, gather = _hooks()
    gather.metadata = (SimpleNamespace(gather_dim=dim),)
    tokens = torch.arange(1.0, 401.0).unsqueeze(1 - dim)
    plan = mk._Plan(outer_size=1, seq_len=400, pad=56)
    assert plan.kv_seq_len == 200
    shards = []
    with _active(plan):
        for rank in range(4):
            monkeypatch.setattr(ps, "get_ring_parallel_rank", lambda r=rank: r // 2)
            monkeypatch.setattr(ps, "get_ulysses_parallel_rank", lambda r=rank: r % 2)
            shards.append(split._shard_with_auto_pad(tokens, dim, None))
        assert [s.size(dim) for s in shards] == [128] * 4
        # The padding is at the end of the last Ulysses shard of each ring rank.
        zeros = [int((s == 0).sum()) for s in shards]
        assert zeros == [0, 56, 0, 56]
        out = gather.post_forward(None, torch.cat(shards, dim=dim))
    assert torch.equal(out, tokens)


@pytest.mark.parametrize("plan", [None, mk._Plan(outer_size=1, seq_len=512, pad=0)])
def test_hooks_are_stock_without_padding(plan):
    split, gather = _hooks()
    x = torch.ones(1, 512, 4)
    with _active(plan):
        assert split._shard_with_auto_pad(x, 1, None) == "stock"
        assert gather.post_forward(None, x) is x


def test_split_hook_does_not_inherit_markers():
    class Split:
        def _shard_with_auto_pad(self, x, dim, shard_group):
            return x

    Split._shard_with_auto_pad.accepts_placeholder = True
    mk._patch_split_hook(Split)
    assert not hasattr(Split._shard_with_auto_pad, "accepts_placeholder")


def test_split_rejects_another_sequence():
    split, _ = _hooks()
    with (
        _active(mk._Plan(outer_size=1, seq_len=400, pad=56)),
        pytest.raises(ValueError, match="expected 400 tokens"),
    ):
        split._shard_with_auto_pad(torch.ones(1, 300, 4), 1, None)


class _FakeBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale_shift_table = torch.zeros(1, 6, 8)
        self.norm2 = torch.nn.Identity()

    def norm3(self, x, scale, shift):
        return x * (1 + scale) + shift

    def attn2(self, x, context, metadata):
        assert metadata is None
        return 10 * x

    def ffn(self, x):
        return 2 * x

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb, mask):
        return "stock"


def test_block_runs_the_op_only_with_a_plan(monkeypatch):
    seen = []

    def _residual(block, x, shift, scale, gate, rotary_emb, plan):
        seen.append(
            (float(shift[0, 0, 0]), float(scale[0, 0, 0]), float(gate[0, 0, 0]))
        )
        return x + 1

    monkeypatch.setattr(mk, "_self_attention_residual", _residual)
    monkeypatch.setattr(mk, "synchronize_tensors", lambda *a, **k: None)
    mk._patch_block(_FakeBlock)
    block = _FakeBlock()
    x = torch.zeros(1, 4, 8)
    # shift, scale and gate of self-attention, then of the FFN.
    temb = torch.arange(1.0, 7.0).reshape(1, 6, 1).expand(1, 6, 8)
    assert block(x, None, temb, None, None) == "stock"
    with _active(mk._Plan(outer_size=1, seq_len=16, pad=0)):
        out = block(x, None, temb, None, None)
    assert seen == [(1.0, 2.0, 3.0)]
    after_cross = 1.0 + 10.0
    want = after_cross + 2 * (after_cross * (1 + 5.0) + 4.0) * 6.0
    assert torch.equal(out, torch.full_like(x, want))


def _model(**attn_overrides):
    """A one-block Wan2.2 14B stand-in that every check accepts."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    from vllm_omni_torchtpu.attention import TpuFlashAttentionImpl

    layer = SimpleNamespace(
        causal=False,
        _schedule_configured=False,
        is_paged_kv_active=lambda: False,
        use_ring=True,
        ring_runner=SimpleNamespace(attn_backend_pref=None),
        attention=object.__new__(TpuFlashAttentionImpl),
    )
    attn = SimpleNamespace(
        num_heads=40,
        num_kv_heads=40,
        head_dim=128,
        to_gate_compress=None,
        norm_q=RMSNorm(1),
        norm_k=RMSNorm(1),
        to_qkv=SimpleNamespace(weight=SimpleNamespace(numel=lambda: 3 * 5120**2)),
        to_out=SimpleNamespace(),
        attn=layer,
    )
    for name, value in attn_overrides.items():
        setattr(layer if hasattr(layer, name) else attn, name, value)
    norm1 = SimpleNamespace(parameters=lambda: iter(()))
    return SimpleNamespace(
        blocks=[SimpleNamespace(attn1=attn, norm1=norm1, training=False)],
        config=SimpleNamespace(patch_size=(1, 2, 2)),
    )


@pytest.fixture
def ring2_uly2(monkeypatch):
    config = SimpleNamespace(parallel_config=SimpleNamespace(mask_sp_padding=False))
    monkeypatch.setattr(ps, "get_ring_parallel_world_size", lambda: 2)
    monkeypatch.setattr(ps, "get_ulysses_parallel_world_size", lambda: 2)
    monkeypatch.setattr(ps, "is_pipeline_first_stage", lambda: True)
    monkeypatch.setattr(ps, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(omni_diffusion_config=config)
    )
    monkeypatch.setattr(mk, "_bf16_linear", lambda linear: True)
    monkeypatch.setattr(kernels, "supports_shape", lambda *a: a[2] == 18944)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.attention.validate_ring_mesh_groups", lambda *a: None
    )
    return config.parallel_config


def _latents(frames=21, height=90, width=160, **kwargs):
    fields = {
        "shape": torch.Size((1, 16, frames, height, width)),
        "dtype": torch.bfloat16,
        "device": SimpleNamespace(type="tpu"),
    }
    return SimpleNamespace(**(fields | kwargs))


def test_plan_of_wan_720p(ring2_uly2):
    plan, reason = mk._make_plan(_model(), _latents(), torch.zeros(1))
    assert reason == ""
    assert plan == mk._Plan(outer_size=2, seq_len=75600, pad=88)
    assert plan.kv_seq_len == 37800


@pytest.mark.parametrize(
    ("model", "latents", "timestep", "reason"),
    [
        ({"num_kv_heads": 20}, {}, 1, "grouped"),
        ({"causal": True}, {}, 1, "causal"),
        ({"use_ring": False}, {}, 1, "ring attention backend"),
        ({"attention": object()}, {}, 1, "custom attention"),
        ({}, {"dtype": torch.float32}, 1, "float32"),
        ({}, {"height": 60, "width": 104}, 1, "no block sizes"),
        ({}, {"frames": 1, "height": 6, "width": 6}, 1, "do not split"),
        ({}, {}, 2, "per-token timesteps"),
    ],
)
def test_no_plan(ring2_uly2, model, latents, timestep, reason):
    plan, got = mk._make_plan(
        _model(**model), _latents(**latents), torch.zeros((1,) * timestep)
    )
    assert plan is None
    assert reason in got


def test_no_plan_with_masked_padding_or_another_layout(monkeypatch, ring2_uly2):
    ring2_uly2.mask_sp_padding = True
    assert "mask_sp_padding" in mk._make_plan(_model(), _latents(), torch.zeros(1))[1]
    monkeypatch.setattr(ps, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(ps, "get_ulysses_parallel_world_size", lambda: 4)
    assert "ulysses=4" in mk._make_plan(_model(), _latents(), torch.zeros(1))[1]


def test_plan_is_reset_after_the_call(monkeypatch):
    plan = mk._Plan(outer_size=1, seq_len=16, pad=0)
    monkeypatch.setattr(mk, "_make_plan", lambda *a: (plan, ""))

    class Model:
        def forward(self, hidden_states, timestep):
            assert mk._plan.get() is plan
            raise RuntimeError("inside")

    mk._patch_model(Model)
    with pytest.raises(RuntimeError, match="inside"):
        Model().forward(None, None)
    assert mk._plan.get() is None
