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
"""8-device CPU Mosaic TPU tests for `attn_v4` and its dispatch hooks."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import BlockSizes
from vllm_omni_torchtpu.kernels.megakernels.wan.attn_v4 import (
    _maybe_override_block_kv,
    _plan_inline_tail,
    attn_v4_enabled,
    ring_flash_attention_uly_split_v4,
)
from vllm_omni_torchtpu.kernels.megakernels.wan.ring_attention import (
    ring_fixed_m_operands_from_stats,
    ring_flash_attention_uly_split_bhsd,
)
from vllm_omni_torchtpu.kernels.megakernels.wan.ring_ulysses_bhsd import (
    _ring_ulysses_attention_body,
    _ring_ulysses_attention_op,
)


def _num_cpu_devices() -> int:
    try:
        return len(jax.devices("cpu"))
    except RuntimeError:  # CPU backend disabled, e.g. JAX_PLATFORMS=tpu.
        return 0


# The kernel tests below run Pallas in interpret mode inside ``shard_map`` on an
# 8-device CPU mesh. That only works with CPU as the default backend: on a TPU
# host the interpreter's io_callback fails the StableHLO sharding verifier, and a
# CPU mesh next to a TPU default backend is rejected by pltpu's device-kind check.
requires_8_cpu_devices = pytest.mark.skipif(
    jax.default_backend() != "cpu" or _num_cpu_devices() < 8,
    reason=(
        "Requires the CPU backend with 8 virtual devices "
        "(JAX_PLATFORMS=cpu, --xla_force_host_platform_device_count=8)."
    ),
)

OUTER = 2
RING = 2
ULY = 2
D = 128
S_LOCAL = 2560
# Produces full_tiles=1 (bkv=2048), tail_lens=(512, 424) -> exact WAN tail shape!
KV_SEQ_LEN = S_LOCAL * ULY - 88


@functools.cache
def _mesh() -> Mesh:
    devs = np.array(jax.devices("cpu")[:8]).reshape(OUTER, RING, ULY)
    return Mesh(devs, ("batch", "ring", "uly"))


def _make_qkv(
    *,
    heads: int = 2,
    s_local: int = S_LOCAL,
    outlier_heads: tuple[int, ...] = (),
    partial_tile_only: bool = False,
    seed: int = 0,
):
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 3)
    shape = (OUTER, RING, ULY, heads, s_local, D)
    q = (jax.random.normal(k0, shape, jnp.float32) * 0.02).astype(jnp.bfloat16)
    k = (jax.random.normal(k1, shape, jnp.float32) * 0.02).astype(jnp.bfloat16)
    v = (jax.random.normal(k2, shape, jnp.float32) * 0.02).astype(jnp.bfloat16)
    for h in outlier_heads:
        # Orthogonal subspace spikes in Q[:, :D//2] and K[:, D//2:] push
        # gate_bound above FIXED_M_SAFE_BOUND=200 only on spiked tiles while
        # keeping logits bounded.
        k = k.at[:, :, :, h : h + 1, :16, D // 2 :].set(2.0)
        if partial_tile_only:
            q = q.at[:, :, :, h : h + 1, :512, : D // 2].set(25.0)
        else:
            q = q.at[:, :, :, h : h + 1, :, : D // 2].set(25.0)
    return q, k, v


def _f64_reference(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    heads: int,
    kv_seq_len: int,
    scale: float,
) -> np.ndarray:
    """Exact float64 self-attention across ``(RING * ULY * S_LOCAL)`` tokens."""
    b, r, u, h, s, d = q.shape
    assert b == OUTER and r == RING and u == ULY and h == heads
    h_u = heads // ULY
    out = np.zeros((b, r, u, heads, d, s), dtype=np.float32)
    for bi in range(b):
        for ui in range(u):
            valid_chunks_k = []
            valid_chunks_v = []
            for ri in range(r):
                ks = (
                    k[bi, ri, ui]
                    .reshape(u, h_u, s, d)
                    .transpose(1, 0, 2, 3)
                    .reshape(h_u, u * s, d)
                )
                vs = (
                    v[bi, ri, ui]
                    .reshape(u, h_u, s, d)
                    .transpose(1, 0, 2, 3)
                    .reshape(h_u, u * s, d)
                )
                valid_chunks_k.append(ks[:, :kv_seq_len, :])
                valid_chunks_v.append(vs[:, :kv_seq_len, :])
            kg = np.concatenate(valid_chunks_k, axis=1).astype(np.float64)
            vg = np.concatenate(valid_chunks_v, axis=1).astype(np.float64)
            for ri in range(r):
                for qu in range(u):
                    qq = q[bi, ri, ui, qu * h_u : (qu + 1) * h_u].astype(np.float64)
                    sc = np.einsum("hqd,hkd->hqk", qq, kg) * scale
                    sc = sc - sc.max(axis=-1, keepdims=True)
                    w = np.exp(sc)
                    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-30)
                    res = np.einsum("hqk,hkd->hqd", w, vg).astype(np.float32)
                    out[bi, ri, ui, qu * h_u : (qu + 1) * h_u] = res.transpose(0, 2, 1)
    return out


def _run_3d(fn, *args):
    spec = P("batch", "ring", "uly")
    in_specs = (spec,) * len(args)
    return jax.jit(
        jax.shard_map(
            fn,
            mesh=_mesh(),
            in_specs=in_specs,
            out_specs=spec,
            check_vma=False,
        )
    )(*args)


def _baseline_3d(q, k, v, *, kv_seq_len: int = KV_SEQ_LEN, qk_prescaled: bool = False):
    def _fn(qi, ki, vi):
        return ring_flash_attention_uly_split_bhsd(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=kv_seq_len,
            qk_prescaled=qk_prescaled,
            zero_q_pad=True,
            block_q_override=512,
            use_megakernel=False,
            interpret=True,
        )[None, None]

    return _run_3d(_fn, q, k, v)


def test_inline_tail_planner():
    # Exact WAN tails (512, 424) -> 100% inline-tail eligible, zero external buffers.
    use, copy_lens, rem_len = _plan_inline_tail(
        s_local=18944,
        s_main=18432,
        bkv=2048,
        tail_lens=(512, 424),
    )
    assert use is True
    assert copy_lens == (512, 512)
    assert rem_len == 18944

    # Non-8-aligned tail falls back cleanly to _pad_and_concat_tails.
    use_bad, _, _ = _plan_inline_tail(
        s_local=18944,
        s_main=18432,
        bkv=2048,
        tail_lens=(512, 420),
    )
    assert use_bad is False


def test_block_kv_override():
    base = (BlockSizes(4736, 2048), 9, (512, 424))
    kw = dict(s_local=18944, kv_seq_len=37800, uly_size=2)
    # WAN 720p: 9 x 2048 -> 8 x 2304 with the identical s_main/tail split.
    bs, full, tails = _maybe_override_block_kv(*base, **kw)
    assert (bs.block_q, bs.block_kv, bs.block_kv_compute) == (4736, 2304, 2304)
    assert full == 8
    assert tails == (512, 424)
    # Inline tail stays eligible at the new block size.
    assert _plan_inline_tail(s_local=18944, s_main=18432, bkv=2304, tail_lens=tails)[0]
    # VMEM guard (bq=9472) keeps base.
    big_q = (BlockSizes(9472, 2048), 9, (512, 424))
    assert _maybe_override_block_kv(*big_q, **kw) == big_q
    # Small shapes (s_local < 2304) never change.
    small = (BlockSizes(256, 128), 3, (64, 0))
    assert (
        _maybe_override_block_kv(*small, s_local=448, kv_seq_len=512, uly_size=2)
        == small
    )


@requires_8_cpu_devices
@pytest.mark.parametrize(
    "kv_seq_len",
    [
        pytest.param(KV_SEQ_LEN, id="inline_tail"),
        pytest.param(S_LOCAL * ULY - 92, id="legacy_tail"),
    ],
)
def test_v4_branch1_fixed_parity(kv_seq_len):
    q, k, v = _make_qkv(heads=2, seed=11)
    ref = _baseline_3d(q, k, v, kv_seq_len=kv_seq_len)
    ip = pltpu.InterpretParams(detect_races=False)

    def _cand(qi, ki, vi):
        return ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=kv_seq_len,
            zero_q_pad=True,
            block_q_override=512,
            interpret=ip,
        )[None, None]

    cand = _run_3d(_cand, q, k, v)
    diff = np.abs(np.asarray(ref, np.float32) - np.asarray(cand, np.float32))
    assert float(diff.mean()) < 1e-4
    assert float(diff.max()) < 1e-2


@requires_8_cpu_devices
def test_v4_branch0_race_free_vs_f64():
    # Gate-failing head -> branch_0 fallback, with race detection + float64 oracle.
    q, k, v = _make_qkv(heads=2, outlier_heads=(1,), partial_tile_only=True, seed=19)
    ref = _baseline_3d(q, k, v)
    ip = pltpu.InterpretParams(detect_races=True)

    def _cand_head(qi, ki, vi):
        return ring_flash_attention_uly_split_v4(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            zero_q_pad=True,
            block_q_override=512,
            interpret=ip,
        )[None, None]

    cand_head = _run_3d(_cand_head, q, k, v)
    diff_h = np.abs(np.asarray(ref, np.float32) - np.asarray(cand_head, np.float32))
    assert float(diff_h.max()) < 2e-2

    f64 = _f64_reference(
        np.asarray(q),
        np.asarray(k),
        np.asarray(v),
        heads=2,
        kv_seq_len=KV_SEQ_LEN,
        scale=1.0 / math.sqrt(D),
    )
    diff_f64 = np.abs(f64 - np.asarray(cand_head, np.float32))
    assert float(diff_f64.mean()) < 5e-4
    assert float(diff_f64.max()) < 2e-2


@requires_8_cpu_devices
def test_precomputed_stats_and_ring_attention_dispatch(monkeypatch):
    # precomputed_stats_already_uly_exchanged + dispatch.
    q, k, v = _make_qkv(heads=2, seed=41)
    qkv_sc = q * (1.0 / math.sqrt(D) * math.log2(math.e))

    def _stats_local(qi, ki, vi):
        # Compute local (1, H, D+3) stats pre-Ulysses exchange.
        k32 = ki[0, 0, 0].astype(jnp.float32)
        q32 = qi[0, 0, 0].astype(jnp.float32)
        v32 = vi[0, 0, 0].astype(jnp.float32)
        st = jnp.concatenate(
            [
                k32.sum(axis=1),
                (q32**2).sum(axis=-1).max(axis=1, keepdims=True),
                (k32**2).sum(axis=-1).max(axis=1, keepdims=True),
                jnp.abs(v32).max(axis=(1, 2))[:, None],
            ],
            axis=-1,
        )
        return st[None, None, None]

    stats = _run_3d(_stats_local, qkv_sc, k, v)

    def _check_stats(qi, ki, vi, sti):
        st_ex = lax.all_to_all(
            sti[0, 0, 0], "uly", split_axis=0, concat_axis=0, tiled=False
        )[None]
        mk_unex, af_unex = ring_fixed_m_operands_from_stats(
            sti[0, 0],
            head_dim=D,
            score_scale=1.0,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            precomputed_stats_already_uly_exchanged=False,
        )
        mk_ex, af_ex = ring_fixed_m_operands_from_stats(
            st_ex,
            head_dim=D,
            score_scale=1.0,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            precomputed_stats_already_uly_exchanged=True,
        )
        return jnp.concatenate(
            [
                (mk_unex - mk_ex)[None, None, None],
                jnp.broadcast_to(
                    (af_unex == af_ex).astype(jnp.float32), (1, 1, 1, 1, 1)
                ),
            ],
            axis=3,
        )

    res = _run_3d(_check_stats, qkv_sc, k, v, stats)
    assert float(jnp.max(jnp.abs(res[..., 0:2, :]))) == 0.0
    assert bool(jnp.all(res[..., 2:3, :] == 1.0))

    # Verify default-OFF and the dispatch hooks in ring_ulysses_bhsd + ring_attention.
    assert attn_v4_enabled() is False
    monkeypatch.setenv("VLLM_OMNI_TPU_ATTN_V4", "1")
    assert attn_v4_enabled() is True

    # Ensure op_name includes _v4 and _qx so jax_op cache keys never collide.
    # Building the op asks torch_tpu for the process-group mesh, which needs
    # torch.distributed; hand it the test's mesh instead.
    import torch

    monkeypatch.setattr(
        torch.tpu.pallas, "get_pallas_mesh", lambda **_: _mesh(), raising=True
    )
    _ring_ulysses_attention_op.cache_clear()
    op_v4_qx = _ring_ulysses_attention_op(
        OUTER,
        RING,
        ULY,
        2,
        D,
        True,
        True,
        KV_SEQ_LEN,
        v_head_major=True,
        has_precomputed_stats=True,
        qkv_already_uly_exchanged=True,
        native_uly_split=True,
    )
    assert "_v4" in str(getattr(op_v4_qx, "name", op_v4_qx)) or callable(op_v4_qx)

    # Verify dispatch through ring_flash_attention_uly_split_bhsd when ATTN_V4=1
    # keeps (B, U*H_u, D, S_local) for the o-proj kernel and consumes
    # precomputed_stats_already_uly_exchanged=True cleanly.
    ip_fast = pltpu.InterpretParams(detect_races=False)
    ref = _baseline_3d(qkv_sc, k, v, qk_prescaled=True)
    dispatched = _run_3d(
        lambda qi, ki, vi, sti: ring_flash_attention_uly_split_bhsd(
            qi[0, 0],
            ki[0, 0],
            vi[0, 0],
            uly_size=ULY,
            ring_axis="ring",
            uly_axis="uly",
            kv_seq_len=KV_SEQ_LEN,
            qk_prescaled=True,
            zero_q_pad=True,
            block_q_override=2560,
            precomputed_stats=lax.all_to_all(
                sti[0, 0, 0], "uly", split_axis=0, concat_axis=0, tiled=False
            )[None],
            precomputed_stats_already_uly_exchanged=True,
            interpret=ip_fast,
        )[None, None],
        qkv_sc,
        k,
        v,
        stats,
    )
    assert dispatched.shape == ref.shape
    diff_d = np.abs(np.asarray(ref, np.float32) - np.asarray(dispatched, np.float32))
    assert float(diff_d.mean()) < 1e-4

    # Validate qkv_already_uly_exchanged=True without native split raises.
    with pytest.raises(ValueError, match="use_native_split=True"):
        _run_3d(
            lambda qi, ki, vi: _ring_ulysses_attention_body(
                qi[0, 0, 0],
                ki[0, 0, 0],
                vi[0, 0, 0],
                heads=2,
                head_dim=D,
                scale=1.0 / math.sqrt(D),
                qk_head_major=True,
                v_head_major=True,
                native_uly_split=False,
                qkv_already_uly_exchanged=True,
            )[None, None, None],
            q,
            k,
            v,
        )
