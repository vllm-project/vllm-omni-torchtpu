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
from types import SimpleNamespace

import pytest
import torch
from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanSelfAttention

from vllm_omni_torchtpu.kernels.megakernels.wan import (
    ulysses_bhsd,
    wan_lane_pad,
    wan_self_attention,
)

_UPSTREAM_SHARD = sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad
_UPSTREAM_GATHER = sp_hooks.SequenceParallelGatherHook.post_forward


def test_switches_default_off(monkeypatch):
    monkeypatch.delenv(ulysses_bhsd.ULYSSES_BHSD_ENV, raising=False)
    monkeypatch.delenv(wan_lane_pad.WAN_LANE_PAD_ENV, raising=False)
    forward = WanSelfAttention.forward
    wan_self_attention.patch_wan_self_attention_bhsd()
    wan_lane_pad.patch_wan_lane_pad()
    assert WanSelfAttention.forward is forward
    assert sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad is _UPSTREAM_SHARD
    assert sp_hooks.SequenceParallelGatherHook.post_forward is _UPSTREAM_GATHER


def test_lane_pad_standalone_without_ulysses_bhsd(monkeypatch):
    monkeypatch.setenv(wan_lane_pad.WAN_LANE_PAD_ENV, "1")
    monkeypatch.delenv(ulysses_bhsd.ULYSSES_BHSD_ENV, raising=False)
    monkeypatch.setattr(
        sp_hooks.SequenceParallelSplitHook, "_shard_with_auto_pad", _UPSTREAM_SHARD
    )
    monkeypatch.setattr(
        sp_hooks.SequenceParallelGatherHook, "post_forward", _UPSTREAM_GATHER
    )
    wan_lane_pad.patch_wan_lane_pad()
    split_fn = sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad
    assert split_fn is not _UPSTREAM_SHARD
    assert sp_hooks.SequenceParallelGatherHook.post_forward is not _UPSTREAM_GATHER


@pytest.mark.parametrize(
    ("seq", "world", "pad"),
    [(75600, 4, 176), (75776, 4, 0), (18900, 1, 44), (37800, 2, 88)],
)
def test_lane_pad_size(seq, world, pad):
    assert wan_lane_pad.lane_pad_size(seq, world) == pad
    assert (seq + pad) % (world * 128) == 0


@pytest.mark.parametrize(
    ("seq", "ring", "uly", "shard_real", "pad_per_ring"),
    [
        (75600, 1, 4, 75600, 176),
        (75600, 2, 2, 37800, 88),
        (1024, 1, 4, 1024, 0),
        (1024, 2, 2, 512, 0),
    ],
)
def test_ring_lane_pad_spec(seq, ring, uly, shard_real, pad_per_ring):
    got_real, got_pad = wan_lane_pad.ring_lane_pad_spec(seq, ring, uly)
    assert (got_real, got_pad) == (shard_real, pad_per_ring)
    assert (got_real + got_pad) % (uly * 128) == 0


def test_symmetric_ring_split_and_gather_roundtrip(monkeypatch):
    from vllm_omni.diffusion import forward_context as fc_mod
    from vllm_omni.diffusion.distributed import parallel_state as ps_mod

    monkeypatch.setenv(wan_lane_pad.WAN_LANE_PAD_ENV, "1")
    monkeypatch.setattr(
        sp_hooks.SequenceParallelSplitHook, "_shard_with_auto_pad", _UPSTREAM_SHARD
    )
    monkeypatch.setattr(
        sp_hooks.SequenceParallelGatherHook, "post_forward", _UPSTREAM_GATHER
    )
    wan_lane_pad.patch_wan_lane_pad()

    ring_size, uly_size = 2, 2
    ctx = SimpleNamespace(
        sp_original_seq_len=None,
        sp_padding_size=0,
        _sp_shard_depth=0,
        _sp_equal_pad_stack=[],
        sp_shard_metadata={},
    )
    state = {"ring": 0, "uly": 0}
    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc_mod, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(
        ps_mod, "get_sequence_parallel_world_size", lambda: ring_size * uly_size
    )
    monkeypatch.setattr(ps_mod, "get_ring_parallel_world_size", lambda: ring_size)
    monkeypatch.setattr(ps_mod, "get_ulysses_parallel_world_size", lambda: uly_size)
    monkeypatch.setattr(ps_mod, "get_ring_parallel_rank", lambda: state["ring"])
    monkeypatch.setattr(ps_mod, "get_ulysses_parallel_rank", lambda: state["uly"])

    x = torch.arange(1 * 100 * 8, dtype=torch.bfloat16).reshape(1, 100, 8)
    split_hook = sp_hooks.SequenceParallelSplitHook.__new__(
        sp_hooks.SequenceParallelSplitHook
    )
    shards = []
    for r in range(ring_size):
        for u in range(uly_size):
            state["ring"], state["uly"] = r, u
            shards.append(split_hook._shard_with_auto_pad(x, 1, None))
    assert ctx.sp_original_seq_len == 100
    assert ctx.sp_padding_size == 412  # 2 * (-50 % 256)
    assert ctx.sp_ring_shard_padded is True
    assert all(s.shape == (1, 128, 8) for s in shards)

    monkeypatch.setattr(
        sp_hooks, "sp_gather", lambda t, dim, validate=True: torch.cat(shards, dim=dim)
    )
    gather_hook = sp_hooks.SequenceParallelGatherHook.__new__(
        sp_hooks.SequenceParallelGatherHook
    )
    gather_hook.metadata = [
        SimpleNamespace(gather_dim=1, expected_dims=3, shard_group=None)
    ]
    out = gather_hook.post_forward(None, shards[0])
    assert torch.equal(out, x)


def test_padded_self_attn_kv_seq_len(monkeypatch):
    from vllm_omni.diffusion import forward_context as fc_mod

    ctx = SimpleNamespace(sp_original_seq_len=75600, sp_padding_size=176)
    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc_mod, "get_forward_context", lambda: ctx)
    assert wan_lane_pad.padded_self_attn_kv_seq_len(75776, 75776, ring_size=1) == 75600
    assert wan_lane_pad.padded_self_attn_kv_seq_len(37888, 37888, ring_size=2) == 37800
    assert wan_lane_pad.padded_self_attn_kv_seq_len(18944, 512, ring_size=1) is None
    assert wan_lane_pad.padded_self_attn_kv_seq_len(18944, 512, ring_size=2) is None


@pytest.fixture
def lane_pad_attention(monkeypatch):
    """``patch_wan_lane_pad_attention`` with the masked ops replaced by recorders."""
    from vllm_omni_torchtpu import attention as attn_mod

    for owner, name in (
        (attn_mod.TpuFlashAttentionImpl, "forward"),
        (attn_mod, "can_fuse_tpu_ring_ulysses"),
        (attn_mod, "tpu_ring_flash_attention"),
    ):
        # Register the restore before the patch under test rebinds the name.
        monkeypatch.setattr(owner, name, getattr(owner, name))
    calls = []

    def recorder(name):
        def _op(*key):
            def _run(q, k, v, scale):
                calls.append((name, *key, scale))
                return q.clone()

            return _run

        return _op

    monkeypatch.setattr(wan_lane_pad, "_masked_flash_attention_op", recorder("flash"))
    monkeypatch.setattr(wan_lane_pad, "_masked_ring_attention_op", recorder("ring"))
    monkeypatch.setenv(wan_lane_pad.WAN_LANE_PAD_ENV, "1")
    return attn_mod, calls


def _set_forward_context(monkeypatch, **fields):
    from vllm_omni.diffusion import forward_context as fc_mod

    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        fc_mod, "get_forward_context", lambda: SimpleNamespace(**fields)
    )


def test_lane_pad_attention_off_by_default(monkeypatch, lane_pad_attention):
    attn_mod, _ = lane_pad_attention
    before = (
        attn_mod.TpuFlashAttentionImpl.forward,
        attn_mod.can_fuse_tpu_ring_ulysses,
        attn_mod.tpu_ring_flash_attention,
    )
    monkeypatch.delenv(wan_lane_pad.WAN_LANE_PAD_ENV)
    wan_lane_pad.patch_wan_lane_pad_attention()
    assert before == (
        attn_mod.TpuFlashAttentionImpl.forward,
        attn_mod.can_fuse_tpu_ring_ulysses,
        attn_mod.tpu_ring_flash_attention,
    )


def test_masked_flash_attn_forwards_prescaled_scale(monkeypatch, lane_pad_attention):
    attn_mod, calls = lane_pad_attention
    monkeypatch.setattr(
        attn_mod, "_flash_attention_op", lambda: lambda q, *a: "default"
    )
    wan_lane_pad.patch_wan_lane_pad_attention()
    _set_forward_context(monkeypatch, sp_original_seq_len=75600, sp_padding_size=176)

    impl = attn_mod.TpuFlashAttentionImpl(
        num_heads=10, head_size=128, softmax_scale=0.5
    )
    q = torch.empty((1, 75776, 10, 128), dtype=torch.bfloat16)
    impl.forward(q, q, q)
    # A q that already carries scale * log2(e) must not be scaled again.
    meta = SimpleNamespace(attn_mask=None, extra={attn_mod.Q_PRESCALED_LOG2_KEY: True})
    impl.forward(q, q, q, meta)
    assert calls == [("flash", 75600, 0.5), ("flash", 75600, 1.0 / attn_mod.LOG2_E)]

    # Cross-attention and unpadded sequences keep the default kernel.
    text = torch.empty((1, 512, 10, 128), dtype=torch.bfloat16)
    assert impl.forward(q, text, text) == "default"
    _set_forward_context(monkeypatch, sp_original_seq_len=None, sp_padding_size=0)
    assert impl.forward(q, q, q) == "default"
    assert len(calls) == 2


def test_masked_ring_attention_replaces_fused_ring(monkeypatch, lane_pad_attention):
    """Padded ring calls run Ulysses outside and mask K/V in the 1D ring op."""
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.attention.parallel.ring import RingParallelAttention

    from vllm_omni_torchtpu.patches.ring_attention import _patch_ring_attention

    attn_mod, calls = lane_pad_attention
    fused = []
    monkeypatch.setattr(
        attn_mod, "can_fuse_tpu_ring_ulysses", lambda *a, **k: fused.append(a) or True
    )

    def upstream_forward_impl(self, query, key, value, attn_metadata=None):
        # What upstream does around the ring runner: Ulysses gathers rows.
        q, k, v = (torch.cat([t, t], dim=1) for t in (query, key, value))
        return self.ring_runner.run_attention(q, k, v, softmax_scale=0.25)

    monkeypatch.setattr(Attention, "_forward_impl", upstream_forward_impl)
    monkeypatch.setattr(RingParallelAttention, "run_attention", lambda *a, **k: "p2p")
    wan_lane_pad.patch_wan_lane_pad_attention()
    _patch_ring_attention()

    runner = RingParallelAttention(
        SimpleNamespace(ring_world_size=2, ulysses_world_size=2),
        attn_backend_pref="TPU_FLASH_ATTN",
    )
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.use_ring, layer.ring_runner, layer.softmax_scale = True, runner, 0.25
    monkeypatch.setattr(
        layer, "_get_active_parallel_strategy", lambda: SimpleNamespace(name="ulysses")
    )
    monkeypatch.setattr(layer, "_with_kv_cache_dtype", lambda meta: meta)

    _set_forward_context(
        monkeypatch,
        sp_original_seq_len=2 * 248,
        sp_padding_size=2 * 8,
        sp_ring_shard_padded=True,
    )
    q = torch.randn(1, 128, 4, 16, dtype=torch.bfloat16)
    assert layer._forward_impl(q, q, q).shape == (1, 256, 4, 16)
    assert calls == [("ring", 1, 2, 2, 248, 0.25)]
    assert fused == []

    # The same layer fuses again once the sequence is not padded.
    monkeypatch.setattr(
        attn_mod,
        "_ring_ulysses_attention_op",
        lambda *key: lambda q, k, v, scale: calls.append(("fused", *key)) or q,
    )
    _set_forward_context(monkeypatch, sp_original_seq_len=None, sp_padding_size=0)
    assert layer._forward_impl(q, q, q).shape == q.shape
    assert calls[1:] == [("fused", 1, 2, 2, True)] and len(fused) == 1
