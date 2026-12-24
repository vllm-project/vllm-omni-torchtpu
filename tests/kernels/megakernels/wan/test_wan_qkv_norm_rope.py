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
"""Numerics and call-site tests for the head-major Wan self-attention path."""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental import pallas as pl

from vllm_omni_torchtpu.kernels.diffusion_attention.qk_norm_rope import qk_norm_rope
from vllm_omni_torchtpu.kernels.megakernels.wan import (
    wan_self_attention as self_attn_mod,
)
from vllm_omni_torchtpu.kernels.megakernels.wan.wan_qkv_norm_rope import (
    qkv_norm_rope_bhsd_with_stats,
)

_PALLAS_CALL = pl.pallas_call


def _interpreted_pallas_call(*args, compiler_params=None, **kwargs):
    del compiler_params
    return _PALLAS_CALL(*args, interpret=True, **kwargs)


_BATCH, _SEQ, _HEADS, _HEAD_DIM = 1, 16, 4, 128
_DIM = _HEADS * _HEAD_DIM


def _fake_self_attn() -> SimpleNamespace:
    qkv = torch.randn(_BATCH, _SEQ, 3 * _DIM, dtype=torch.bfloat16)
    norm = SimpleNamespace(
        weight=torch.ones(_DIM, dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    return SimpleNamespace(
        num_heads=_HEADS,
        num_kv_heads=_HEADS,
        head_dim=_HEAD_DIM,
        to_qkv=lambda x: (qkv, None),
        norm_q=norm,
        norm_k=norm,
        attn=SimpleNamespace(
            attention=SimpleNamespace(softmax_scale=_HEAD_DIM**-0.5),
            ring_runner=SimpleNamespace(),
        ),
        to_out=lambda x: x,
        dropout=lambda x: x,
    )


def _inputs() -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    table = (1, _SEQ, 1, _HEAD_DIM // 2)
    return torch.zeros(_BATCH, _SEQ, _DIM, dtype=torch.bfloat16), (
        torch.randn(table, dtype=torch.bfloat16),
        torch.randn(table, dtype=torch.bfloat16),
    )


def test_patch_wan_self_attention_bhsd_switch_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanSelfAttention

    from vllm_omni_torchtpu.kernels.megakernels.wan import (
        ring_ulysses_bhsd,
        ulysses_bhsd,
    )

    def installed(self, hidden_states, rotary_emb=None, attn_metadata=None):
        return "installed"

    monkeypatch.setattr(WanSelfAttention, "forward", installed)
    monkeypatch.delenv(ring_ulysses_bhsd.RING_ULYSSES_BHSD_ENV, raising=False)
    monkeypatch.delenv(ulysses_bhsd.ULYSSES_BHSD_ENV, raising=False)
    self_attn_mod.patch_wan_self_attention_bhsd()
    assert WanSelfAttention.forward is installed

    monkeypatch.setenv(ring_ulysses_bhsd.RING_ULYSSES_BHSD_ENV, "1")
    self_attn_mod.patch_wan_self_attention_bhsd()
    patched = WanSelfAttention.forward
    assert patched is not installed
    self_attn_mod.patch_wan_self_attention_bhsd()  # idempotent
    assert WanSelfAttention.forward is patched

    # A call that the fused ops decline runs the forward installed before.
    attn, (hidden, rope) = _fake_self_attn(), _inputs()
    monkeypatch.setattr(self_attn_mod, "can_fuse_qk_norm_rope", lambda *a: True)
    monkeypatch.setattr(
        ring_ulysses_bhsd, "can_use_ring_ulysses_bhsd", lambda *a: False
    )
    assert patched(attn, hidden, rope) == "installed"

    monkeypatch.setattr(ring_ulysses_bhsd, "can_use_ring_ulysses_bhsd", lambda *a: True)
    monkeypatch.setattr(self_attn_mod, "wan_self_attention_bhsd", lambda *a: "fused")
    assert patched(attn, hidden, rope) == "fused"


def test_wan_self_attention_bhsd_prescale_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu.kernels.megakernels.wan import (
        ring_ulysses_bhsd,
        ulysses_bhsd,
    )

    seen: dict[str, object] = {}

    def fake_stats_op(*, prescaled):
        def _run(qkv, wq, wk, c, s, valid_len, eps, hd, *q_scale):
            assert len(q_scale) == int(prescaled)
            seen["stats_q_scale"] = q_scale[0] if q_scale else 1.0
            z = torch.zeros(_BATCH, _HEADS, _SEQ, _HEAD_DIM, dtype=qkv.dtype)
            stats = torch.ones(_BATCH, _HEADS, 2 * _HEAD_DIM, dtype=torch.float32)
            return z, z.clone(), z.clone(), stats

        return _run

    def fake_bshd_op(qkv, wq, wk, c, s, eps, hd, q_scale):
        seen["bshd_q_scale"] = q_scale
        return qkv[:, :_DIM].clone(), qkv[:, _DIM : 2 * _DIM].clone()

    def fake_attention(name):
        def _run(query, key, qkv, attn, attn_metadata=None, **kwargs):
            seen[name] = (tuple(query.shape), kwargs)
            return torch.zeros(_BATCH, _SEQ, _DIM, dtype=query.dtype)

        return _run

    monkeypatch.setattr(self_attn_mod, "_qkv_norm_rope_bhsd_stats_op", fake_stats_op)
    monkeypatch.setattr(self_attn_mod, "_qk_norm_rope_op", lambda: fake_bshd_op)
    monkeypatch.setattr(
        ring_ulysses_bhsd, "ring_ulysses_flash_attention", fake_attention("ring")
    )
    monkeypatch.setattr(
        ulysses_bhsd, "ulysses_flash_attention", fake_attention("ulysses")
    )
    monkeypatch.setattr(ulysses_bhsd, "can_use_ulysses_bhsd", lambda *a: False)
    attn, (hidden, rope) = _fake_self_attn(), _inputs()
    bshd, bhsd = (
        (_BATCH, _SEQ, _HEADS, _HEAD_DIM),
        (_BATCH, _HEADS, _SEQ, _HEAD_DIM),
    )

    def run(meta=None):
        seen.clear()
        out = self_attn_mod.wan_self_attention_bhsd(attn, hidden, rope, meta)
        assert out.shape == (_BATCH, _SEQ, _DIM)

    # Without the ring statistics q stays unscaled, whatever PRESCALE_QK says.
    monkeypatch.setenv(self_attn_mod.WAN_PRESCALE_QK_ENV, "1")
    for env in (
        self_attn_mod.WAN_QKNORM_BHSD_ENV,
        self_attn_mod.WAN_QKV_BHSD_ENV,
        self_attn_mod.WAN_QKV_PRECOMPUTE_STATS_ENV,
    ):
        monkeypatch.delenv(env, raising=False)
    run()
    assert seen == {"bshd_q_scale": 1.0, "ring": (bshd, {"qk_prescaled": False})}

    # With them q is scaled once, in the stats kernel, and the ring is told so.
    for env in (
        self_attn_mod.WAN_QKNORM_BHSD_ENV,
        self_attn_mod.WAN_QKV_BHSD_ENV,
        self_attn_mod.WAN_QKV_PRECOMPUTE_STATS_ENV,
    ):
        monkeypatch.setenv(env, "1")
    run()
    assert seen["stats_q_scale"] == (_HEAD_DIM**-0.5) * 1.4426950408889634
    shape, kwargs = seen["ring"]
    assert shape == bhsd and kwargs["qk_prescaled"] is True
    assert kwargs["value_bhsd"].shape == bhsd
    assert kwargs["precomputed_stats"].shape == (_BATCH, _HEADS, 2 * _HEAD_DIM)

    # The Ulysses-only op takes sequence-major q and k and no statistics.
    monkeypatch.setattr(ulysses_bhsd, "can_use_ulysses_bhsd", lambda *a: True)
    run()
    assert seen == {"bshd_q_scale": 1.0, "ulysses": (bshd, {"qk_prescaled": False})}
    monkeypatch.setattr(ulysses_bhsd, "can_use_ulysses_bhsd", lambda *a: False)

    # A mask or PRESCALE_QK=0 leaves q unscaled.
    run(SimpleNamespace(attn_mask=torch.ones(_BATCH, _SEQ, dtype=torch.bool), extra={}))
    assert seen["stats_q_scale"] == 1.0 and seen["ring"][1]["qk_prescaled"] is False
    monkeypatch.setenv(self_attn_mod.WAN_PRESCALE_QK_ENV, "0")
    run()
    assert seen["stats_q_scale"] == 1.0 and seen["ring"][1]["qk_prescaled"] is False


@pytest.mark.parametrize(
    ("seq_len", "valid_len", "head_block", "prescale"),
    [
        (24, 24, None, False),
        (24, 18, None, True),
        (16, 0, None, True),
        (16, 11, 2, True),
    ],
)
def test_qkv_norm_rope_bhsd_with_stats_parity_and_nan_pad_mask(
    seq_len: int,
    valid_len: int,
    head_block: int | None,
    prescale: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """qkv_norm_rope_bhsd_with_stats matches Q/K/V 0-ULP and masks NaN/1e30 pad."""
    rng = np.random.default_rng(3100 + seq_len + valid_len + int(prescale))
    batch, heads, head_dim = 1, 4, 128
    dim = heads * head_dim
    qkv_np = rng.normal(0.0, 0.5, (batch, seq_len, 3 * dim)).astype(np.float32)
    if valid_len < seq_len:
        mid = valid_len + max(1, (seq_len - valid_len) // 2)
        qkv_np[:, valid_len:mid, :] = np.nan
        qkv_np[:, mid:, :] = 1e30
    qkv = jnp.asarray(qkv_np, dtype=jnp.bfloat16)
    wq = jnp.asarray(rng.normal(1.0, 0.1, (dim,)), dtype=jnp.bfloat16)
    wk = jnp.asarray(rng.normal(1.0, 0.1, (dim,)), dtype=jnp.bfloat16)
    cos = jnp.asarray(rng.normal(0.0, 1.0, (1, seq_len, head_dim)), dtype=jnp.float32)
    sin = jnp.asarray(rng.normal(0.0, 1.0, (1, seq_len, head_dim)), dtype=jnp.float32)
    q_scale = (head_dim**-0.5) * self_attn_mod.LOG2_E if prescale else 1.0
    vlen_arr = jnp.asarray([valid_len], dtype=jnp.int32)

    lowered = qkv_norm_rope_bhsd_with_stats.lower(
        qkv,
        wq,
        wk,
        cos,
        sin,
        vlen_arr,
        eps=1e-6,
        head_dim=head_dim,
        block_rows=8,
        head_block=head_block,
        q_scale=q_scale,
        interpret=True,
    )
    assert "partition_id" not in str(lowered.compiler_ir())

    valid_mask = (jnp.arange(seq_len) < valid_len)[None, :, None]
    qkv_clean = jnp.where(valid_mask, qkv, jnp.bfloat16(0.0))
    # qk_norm_rope has no interpret argument: run its Pallas body through pl.
    with monkeypatch.context() as ctx:
        ctx.setattr(pl, "pallas_call", _interpreted_pallas_call)
        qk_norm_rope.clear_cache()
        q_bshd, k_bshd = qk_norm_rope(
            qkv_clean[0],
            wq,
            wk,
            cos[0],
            sin[0],
            eps=1e-6,
            head_dim=head_dim,
            block_rows=8,
            q_scale=q_scale,
        )
    qk_norm_rope.clear_cache()
    q_ref = q_bshd.reshape(batch, seq_len, heads, head_dim).transpose(0, 2, 1, 3)
    k_ref = k_bshd.reshape(batch, seq_len, heads, head_dim).transpose(0, 2, 1, 3)
    v_ref = (
        qkv_clean[:, :, 2 * dim :]
        .reshape(batch, seq_len, heads, head_dim)
        .transpose(0, 2, 1, 3)
    )
    q_got, k_got, v_got, stats = qkv_norm_rope_bhsd_with_stats(
        qkv,
        wq,
        wk,
        cos,
        sin,
        vlen_arr,
        eps=1e-6,
        head_dim=head_dim,
        block_rows=8,
        head_block=head_block,
        q_scale=q_scale,
        interpret=True,
    )
    if valid_len > 0:
        np.testing.assert_array_equal(
            np.asarray(q_got[:, :, :valid_len, :]),
            np.asarray(q_ref[:, :, :valid_len, :]),
        )
        np.testing.assert_array_equal(
            np.asarray(k_got[:, :, :valid_len, :]),
            np.asarray(k_ref[:, :, :valid_len, :]),
        )
        np.testing.assert_array_equal(
            np.asarray(v_got[:, :, :valid_len, :]),
            np.asarray(v_ref[:, :, :valid_len, :]),
        )

    st_np = np.asarray(stats)
    assert st_np.shape == (batch, heads, 2 * head_dim)
    assert st_np.dtype == np.float32
    assert np.all(np.isfinite(st_np))
    np.testing.assert_array_equal(st_np[:, :, head_dim + 3 :], 0.0)

    if valid_len == 0:
        np.testing.assert_array_equal(st_np, 0.0)
    else:
        qf = np.asarray(q_ref[:, :, :valid_len, :], dtype=np.float32)
        kf = np.asarray(k_ref[:, :, :valid_len, :], dtype=np.float32)
        vf = np.asarray(v_ref[:, :, :valid_len, :], dtype=np.float32)
        np.testing.assert_allclose(
            st_np[:, :, :head_dim], kf.sum(axis=2), rtol=2e-6, atol=2e-5
        )
        np.testing.assert_allclose(
            st_np[:, :, head_dim],
            (qf * qf).sum(axis=-1).max(axis=2),
            rtol=2e-6,
            atol=2e-5,
        )
        np.testing.assert_allclose(
            st_np[:, :, head_dim + 1],
            (kf * kf).sum(axis=-1).max(axis=2),
            rtol=2e-6,
            atol=2e-5,
        )
        np.testing.assert_array_equal(
            st_np[:, :, head_dim + 2], np.abs(vf).max(axis=(2, 3))
        )


def test_wan_qkv_precompute_stats_handoff_and_valid_local_len(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WAN_QKV_PRECOMPUTE_STATS is default-OFF, caches valid_len, and hands off."""
    import sys

    import vllm_omni.diffusion.forward_context as fc_mod

    from vllm_omni_torchtpu.kernels.megakernels import wan as wan_pkg
    from vllm_omni_torchtpu.kernels.megakernels.wan import ulysses_bhsd

    monkeypatch.delenv(self_attn_mod.WAN_QKV_PRECOMPUTE_STATS_ENV, raising=False)
    assert not self_attn_mod._wan_qkv_precompute_stats_enabled()
    self_attn_mod._VALID_LOCAL_LEN_CACHE.clear()

    # Check c2r2u2 Wan2.2 720p valid_local_len resolution: u=0 -> 18944, u=1 -> 18856.
    fake_ctx = SimpleNamespace(
        sp_original_seq_len=75600,
        sp_padding_size=176,
        sp_ring_shard_padded=True,
    )
    monkeypatch.setattr(fc_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc_mod, "get_forward_context", lambda: fake_ctx)

    def _mk_attn_for_rank(u_rank: int) -> SimpleNamespace:
        sp_group = SimpleNamespace(
            ring_world_size=2,
            ulysses_world_size=2,
            ulysses_rank=u_rank,
        )
        attn_layer = SimpleNamespace(
            causal=False,
            softmax_scale=128**-0.5,
            attention=SimpleNamespace(softmax_scale=128**-0.5),
            ring_runner=SimpleNamespace(_sp_group=sp_group),
        )
        return SimpleNamespace(
            num_heads=4,
            num_kv_heads=4,
            head_dim=128,
            attn=attn_layer,
            norm_q=SimpleNamespace(
                weight=torch.ones(512, dtype=torch.bfloat16),
                variance_epsilon=1e-6,
            ),
            norm_k=SimpleNamespace(
                weight=torch.ones(512, dtype=torch.bfloat16),
                variance_epsilon=1e-6,
            ),
            to_qkv=lambda h: (
                torch.zeros(h.shape[0], h.shape[1], 3 * 512, dtype=h.dtype),
                None,
            ),
            to_out=lambda o: o,
            dropout=lambda o: o,
        )

    attn_u0 = _mk_attn_for_rank(0)
    attn_u1 = _mk_attn_for_rank(1)
    assert self_attn_mod._resolve_valid_local_len(attn_u0, 18944) == 18944
    assert self_attn_mod._resolve_valid_local_len(attn_u1, 18944) == 18856

    t_u1_a = self_attn_mod._get_valid_local_len_tensor(
        attn_u1, 18944, torch.device("cpu")
    )
    t_u1_b = self_attn_mod._get_valid_local_len_tensor(
        attn_u1, 18944, torch.device("cpu")
    )
    assert t_u1_a is t_u1_b
    assert t_u1_a.dtype == torch.int32
    assert tuple(t_u1_a.shape) == (1,)
    assert int(t_u1_a.item()) == 18856

    # Verify wan_self_attention_fused handoff with WAN_QKV_PRECOMPUTE_STATS=1 vs 0.
    batch, seq, heads, head_dim = 1, 16, 4, 128
    dim = heads * head_dim
    fake_ctx.sp_original_seq_len = 56
    fake_ctx.sp_padding_size = 8
    seen_stats_calls: list[tuple[int, float]] = []
    seen_qkv_calls: list[float] = []
    seen_ring_kw: dict[str, object] = {}

    def _fake_stats_op(block_rows: int = 256, *, prescaled: bool = False):
        def _run(qkv_in, wq, wk, c, s, vlen_t, eps, hd, q_sc=1.0):
            seen_stats_calls.append((int(vlen_t.item()), float(q_sc)))
            z = torch.zeros(batch, heads, seq, hd, dtype=qkv_in.dtype)
            st = torch.ones(batch, heads, 2 * hd, dtype=torch.float32)
            return z, z.clone(), z.clone(), st

        return _run

    def _fake_bshd_op():
        def _run(qkv_in, wq, wk, c, s, eps, hd, q_sc):
            seen_qkv_calls.append(q_sc)
            z = torch.zeros(batch * seq, dim, dtype=qkv_in.dtype)
            return z, z.clone()

        return _run

    def _fake_ring_uly(
        query,
        key,
        qkv_in,
        attn_obj,
        attn_metadata=None,
        *,
        qk_prescaled: bool = False,
        value_bhsd=None,
        precomputed_stats=None,
    ):
        seen_ring_kw.clear()
        seen_ring_kw.update(
            {
                "qk_prescaled": qk_prescaled,
                "has_value": value_bhsd is not None,
                "stats_shape": (
                    tuple(precomputed_stats.shape)
                    if precomputed_stats is not None
                    else None
                ),
            }
        )
        return query.transpose(1, 2).reshape(batch, seq, dim)

    fake_ring_uly_mod = SimpleNamespace(
        can_use_ring_ulysses_bhsd=lambda a, h, m=None: True,
        ring_ulysses_flash_attention=_fake_ring_uly,
    )
    monkeypatch.setattr(
        ulysses_bhsd,
        "can_use_ulysses_bhsd",
        lambda a, h, m=None: False,
    )
    monkeypatch.setattr(self_attn_mod, "_qkv_norm_rope_bhsd_stats_op", _fake_stats_op)
    monkeypatch.setattr(self_attn_mod, "_qk_norm_rope_op", _fake_bshd_op)
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni_torchtpu.kernels.megakernels.wan.ring_ulysses_bhsd",
        fake_ring_uly_mod,
    )
    monkeypatch.setattr(wan_pkg, "ring_ulysses_bhsd", fake_ring_uly_mod, raising=False)

    monkeypatch.setenv(self_attn_mod.WAN_QKNORM_BHSD_ENV, "1")
    monkeypatch.setenv(self_attn_mod.WAN_QKV_BHSD_ENV, "1")
    monkeypatch.setenv(self_attn_mod.WAN_PRESCALE_QK_ENV, "1")
    cos = torch.ones(1, seq, 1, head_dim // 2, dtype=torch.float32)
    sin = torch.zeros(1, seq, 1, head_dim // 2, dtype=torch.float32)
    hs = torch.zeros(batch, seq, dim, dtype=torch.bfloat16)

    # Default OFF -> falls back to BSHD op, no value_bhsd or precomputed_stats.
    self_attn_mod.wan_self_attention_bhsd(attn_u1, hs, (cos, sin))
    assert len(seen_qkv_calls) == 1
    assert len(seen_stats_calls) == 0
    assert seen_ring_kw == {
        "qk_prescaled": False,
        "has_value": False,
        "stats_shape": None,
    }

    # Enabled -> calls _qkv_norm_rope_bhsd_stats_op with valid_local_len=12 (28 - 16)
    monkeypatch.setenv(self_attn_mod.WAN_QKV_PRECOMPUTE_STATS_ENV, "1")
    self_attn_mod.wan_self_attention_bhsd(attn_u1, hs, (cos, sin))
    assert len(seen_stats_calls) == 1
    assert seen_stats_calls[0][0] == 12
    assert seen_ring_kw == {
        "qk_prescaled": True,
        "has_value": True,
        "stats_shape": (batch, heads, 2 * head_dim),
    }
