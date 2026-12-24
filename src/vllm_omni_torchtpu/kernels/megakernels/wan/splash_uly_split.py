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
# ruff: noqa: E741
"""Ulysses-split splash attention kernel for Wan2.2 self-attention.

``residual_attention_uly_split`` attends a local Q shard to one ring
shard of K/V. It reads Q, K and V as ``(U * H_u, S_local, D)``, the layout the
Ulysses all-to-all leaves them in, and writes ``(U * H_u, D, S_local)``, the
layout the reverse all-to-all sends, so nothing is transposed or stacked in HBM.

It returns the unnormalized partials ``(o, m, l)``. ``partial_to_lse`` and
``merge_partials`` combine the partials of several ring hops. Heads whose
fixed-m bound holds use a fixed softmax maximum; the others track it online.

K/V rows past ``kv_seq_len`` are sequence padding and are never read.
"""

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_omni_torchtpu.kernels.diffusion_attention.block_sizes import (
    _VMEM_RESERVE_BYTES,
    TpuSpec,
    detect_spec,
    score_tile_bytes,
    tile_grid_cost,
    vmem_footprint_bytes,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    DEFAULT_MASK_VALUE,
    FIXED_M_RECENTER,
    NT_DIM_NUMBERS,
    NUM_SUBLANES,
    RING_LSE_INIT,
    BlockSizes,
    _exp2,
    _local_blocks,
    _splash_vmem_limit_bytes,
)

# Floor of the normalizer ``o / max(l, LSE_EPS)``. The fixed-m gate only
# guarantees ``l >= 2^-112``. 1e-37 (2^-122.9) is below that, so no row that
# passes the gate is divided by the floor instead of by ``l``.
LSE_EPS = 1e-37

# Largest ``block_q * (block_kv + tail rows)`` that compiles in the 64 MiB of
# VMEM of v7x. The float32 score tiles of a full K/V block and of the tail are
# live at the same time. 4864 * 3456 needs 67.5 MiB.
MAX_SCORE_ELEMENTS = 3968 * 4096

# Usable share of VMEM per TPU generation for the fixed-m kernel.
_VMEM_FRACTION: dict[int, float] = {6: 0.4, 7: 0.75}


def _search_block_q(
    seq_len: int, kv_seq_len: int, block_kv: int, head_dim: int, spec: TpuSpec
) -> int:
    """Cheapest ``block_q`` that fits VMEM, in steps of the lane count.

    ``block_sizes`` searches in steps of the MXU width. Steps of 128 also find
    sizes that divide the Ulysses shard, so no Q tile is padded.
    """
    fraction = _VMEM_FRACTION.get(spec.generation)
    if fraction is not None:
        spec = dataclasses.replace(
            spec, usable_vmem_fraction=min(spec.usable_vmem_fraction, fraction)
        )
    budget = int(spec.vmem_bytes * spec.usable_vmem_fraction)
    hard_limit = spec.vmem_bytes - _VMEM_RESERVE_BYTES
    step = spec.num_lanes
    candidates = []
    for block_q in range(step, seq_len + 1, step):
        if block_q > step and (
            score_tile_bytes(block_q, block_kv, head_dim, block_kv, 2) > budget
            or vmem_footprint_bytes(block_q, block_kv, head_dim, block_kv) > hard_limit
        ):
            break
        if block_q < seq_len:
            candidates.append(block_q)
    return min(
        candidates or [seq_len],
        key=lambda bq: (
            tile_grid_cost(seq_len, kv_seq_len, bq, block_kv, spec),
            math.ceil(seq_len / bq) * bq,
            -bq,
        ),
    )


def uly_split_plan(
    s_local: int, kv_seq_len: int | None, uly_size: int, head_dim: int
) -> tuple[BlockSizes, int, tuple[int, ...]] | None:
    """``(block sizes, full KV blocks, tail rows)`` per shard, or None.

    Every Ulysses shard holds the same number of full KV blocks. The rows left
    over, ``tail_lens``, must fit in one more block. None means that the shape
    does not divide this way, or that its tiles do not fit VMEM.
    """
    if (
        uly_size < 2
        or s_local <= 0
        or s_local % 128 != 0
        or head_dim % NUM_SUBLANES != 0
    ):
        return None
    q_total = uly_size * s_local
    eff_kv = q_total if kv_seq_len is None else kv_seq_len
    if eff_kv <= 0 or eff_kv > q_total:
        return None
    spec = detect_spec()
    if eff_kv <= spec.safe_kv_block:
        return None
    block_kv = min(spec.safe_kv_block, eff_kv)
    block_q = _search_block_q(q_total, eff_kv, block_kv, head_dim, spec)
    bsizes = _local_blocks(
        q_total,
        eff_kv,
        block_q=block_q,
        block_kv=block_kv,
        block_kv_compute=block_kv,
    )
    if eff_kv <= bsizes.block_kv:
        return None
    if s_local % bsizes.block_q != 0:
        return None
    full_tiles = s_local // bsizes.block_kv
    if full_tiles < 1:
        return None
    s_main = full_tiles * bsizes.block_kv
    tail_lens: list[int] = []
    for u in range(uly_size):
        valid_u = max(0, min(s_local, eff_kv - u * s_local))
        if valid_u < s_main:
            return None
        tail_lens.append(valid_u - s_main)
    tot_tail = sum(tail_lens)
    if tot_tail > bsizes.block_kv:
        return None
    if bsizes.block_q * (bsizes.block_kv + tot_tail) > MAX_SCORE_ELEMENTS:
        return None
    return bsizes, full_tiles, tuple(tail_lens)


def partial_to_lse(
    o_unnorm: jax.Array,
    m: jax.Array,
    l: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Converts splash residuals ``(o_unnorm, m, l)`` to ``(o_norm, lse)``."""
    l_safe = jnp.maximum(l, LSE_EPS)
    o_norm = jnp.where(l > 0.0, o_unnorm / l_safe, 0.0)
    lse = jnp.where(l > 0.0, m + jnp.log2(l_safe), RING_LSE_INIT)
    return o_norm, lse


def merge_partials(
    o_a: jax.Array,
    lse_a: jax.Array,
    o_b: jax.Array,
    lse_b: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Merges two partial attention outputs using log2-sum-exp."""
    lse_max = jnp.maximum(lse_a, lse_b)
    w_a = jnp.exp2(lse_a - lse_max)
    w_b = jnp.exp2(lse_b - lse_max)
    w_sum = jnp.maximum(w_a + w_b, LSE_EPS)
    lse_new = lse_max + jnp.log2(w_sum)
    o_new = (w_a * o_a + w_b * o_b) / w_sum
    return o_new, lse_new


def residual_attention_uly_split(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mk: jax.Array,
    *,
    uly_size: int,
    kv_seq_len: int | None = None,
    interpret: Any = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Attention of a local Q shard over one ring shard of K/V.

    Args:
        q: ``(U * H_u, S_local, D)`` bf16, multiplied by ``scale * log2(e)``.
        k, v: ``(U * H_u, S_local, D)`` bf16. The ``U`` Ulysses shards are
            consecutive pieces of one ring shard of ``U * S_local`` rows.
        mk: ``(2, H_u)`` float32: the bound on ``q . k`` per head, and 1.0 where
            the head may use it as a fixed softmax maximum.
        kv_seq_len: Valid K/V rows in the ring shard, None for all of them.

    Returns:
        ``(o, m, l)`` as ``(U * H_u, D | 1 | 1, S_local)`` float32: the
        unnormalized output, the log2 maximum and the normalizer.
    """
    total_q_heads, s_local, head_dim_qk = q.shape
    plan = uly_split_plan(s_local, kv_seq_len, uly_size, head_dim_qk)
    if plan is None:
        raise ValueError(
            f"unsupported shape: s_local={s_local}, kv_seq_len={kv_seq_len}, "
            f"uly_size={uly_size}, head_dim={head_dim_qk}"
        )
    bsizes, full_tiles, tail_lens = plan
    total_kv_heads, _, head_dim_v = v.shape
    num_q_heads = total_q_heads // uly_size
    num_kv_heads = total_kv_heads // uly_size
    q_heads_per_kv_head = num_q_heads // num_kv_heads
    bq, bkv, bkv_compute = bsizes.block_q, bsizes.block_kv, bsizes.block_kv_compute
    q_tiles = s_local // bq
    s_main = full_tiles * bkv
    tot_tail = sum(tail_lens)

    has_tail = tot_tail > 0
    pad_tail = (
        ((tot_tail + NUM_SUBLANES - 1) // NUM_SUBLANES) * NUM_SUBLANES
        if has_tail
        else 0
    )
    if has_tail:
        k_tail_parts = [
            k[u * num_kv_heads : (u + 1) * num_kv_heads, s_main : s_main + tl, :]
            for u, tl in enumerate(tail_lens)
            if tl > 0
        ]
        v_tail_parts = [
            v[u * num_kv_heads : (u + 1) * num_kv_heads, s_main : s_main + tl, :]
            for u, tl in enumerate(tail_lens)
            if tl > 0
        ]
        k_tail = jnp.concatenate(k_tail_parts, axis=1)
        v_tail = jnp.concatenate(v_tail_parts, axis=1)
        if pad_tail > tot_tail:
            k_tail = jnp.pad(k_tail, ((0, 0), (0, pad_tail - tot_tail), (0, 0)))
            v_tail = jnp.pad(v_tail, ((0, 0), (0, pad_tail - tot_tail), (0, 0)))
    else:
        k_tail = None
        v_tail = None

    def _kern(mk_ref, q_ref, k_ref, v_ref, *refs):
        float32 = jnp.float32
        sv_dims = (((0,), (0,)), ((), ()))
        idx = 0
        if has_tail:
            kt_ref, vt_ref = refs[idx], refs[idx + 1]
            idx += 2
        else:
            kt_ref = vt_ref = None
        m_sc, l_sc, o_sc, o_out, m_out, l_out = refs[idx : idx + 6]

        h = pl.program_id(0)
        uk = pl.program_id(3)
        j = pl.program_id(4)
        is_fixed = mk_ref[1, h] > 0.5

        @pl.when((uk == 0) & (j == 0))
        def init():
            o_sc[...] = jnp.zeros_like(o_sc)
            l_sc[...] = jnp.zeros_like(l_sc)

            @pl.when(is_fixed)
            def init_fixed():
                m_sc[...] = jnp.full_like(m_sc, mk_ref[0, h] - FIXED_M_RECENTER)

            @pl.when(jnp.logical_not(is_fixed))
            def init_online():
                m_sc[...] = jnp.full_like(m_sc, DEFAULT_MASK_VALUE)

        def _upd(k_chunk, v_chunk, *, fixed: bool, valid_len: int | None = None):
            q_tile = q_ref[...]
            if valid_len is not None:
                v_mask = lax.broadcasted_iota(jnp.int32, v_chunk.shape, 0) < valid_len
                v_chunk = jnp.where(v_mask, v_chunk, 0)
            qk = lax.dot_general(
                k_chunk, q_tile, NT_DIM_NUMBERS, preferred_element_type=float32
            )
            if fixed:
                logits = qk - (mk_ref[0, h] - FIXED_M_RECENTER)
                if valid_len is not None:
                    qk_mask = (
                        lax.broadcasted_iota(jnp.int32, logits.shape, 0) < valid_len
                    )
                    logits = jnp.where(qk_mask, logits, DEFAULT_MASK_VALUE)
                s_curr = _exp2(logits)
                s_cast = s_curr.astype(jnp.bfloat16)
                l_sc[...] = l_sc[...] + s_curr.sum(axis=0, keepdims=True).astype(
                    float32
                )
                o_sc[:] = o_sc[:] + lax.dot_general(
                    v_chunk, s_cast, sv_dims, preferred_element_type=float32
                )
                return
            if valid_len is not None:
                qk_mask = lax.broadcasted_iota(jnp.int32, qk.shape, 0) < valid_len
                qk = jnp.where(qk_mask, qk, DEFAULT_MASK_VALUE)
            m_prev, l_prev = m_sc[...], l_sc[...]
            m_next = jnp.maximum(m_prev, qk.max(axis=0)[None, :])
            s_curr = _exp2(qk - m_next[0:1])
            s_cast = s_curr.astype(jnp.bfloat16)
            l_curr = s_curr.sum(axis=0, keepdims=True)
            alpha = jnp.exp2(m_prev - m_next)
            o_curr = lax.dot_general(
                v_chunk, s_cast, sv_dims, preferred_element_type=float32
            )
            o_sc[:] = alpha[0:1, ...] * o_sc[:] + o_curr
            m_sc[...], l_sc[...] = m_next, l_curr + alpha * l_prev

        def _run_main(fixed: bool):
            for k_idx in range(bkv // bkv_compute):
                sk = pl.ds(k_idx * bkv_compute, bkv_compute)
                _upd(k_ref[sk, :], v_ref[sk, :], fixed=fixed)

        @pl.when(is_fixed)
        def body_fixed():
            _run_main(True)

        @pl.when(jnp.logical_not(is_fixed))
        def body_online():
            _run_main(False)

        def _run_tail(fixed: bool):
            assert kt_ref is not None and vt_ref is not None
            full_t = tot_tail // bkv_compute
            rem_t = tot_tail % bkv_compute
            for t_idx in range(full_t):
                sk = pl.ds(t_idx * bkv_compute, bkv_compute)
                _upd(kt_ref[sk, :], vt_ref[sk, :], fixed=fixed)
            if rem_t > 0:
                start = full_t * bkv_compute
                if rem_t % NUM_SUBLANES == 0:
                    sk = pl.ds(start, rem_t)
                    _upd(kt_ref[sk, :], vt_ref[sk, :], fixed=fixed)
                else:
                    aligned_rem = pad_tail - start
                    sk = pl.ds(start, aligned_rem)
                    _upd(
                        kt_ref[sk, :],
                        vt_ref[sk, :],
                        fixed=fixed,
                        valid_len=rem_t,
                    )

        @pl.when((uk == uly_size - 1) & (j == full_tiles - 1))
        def end():
            if has_tail:

                @pl.when(is_fixed)
                def tail_fixed():
                    _run_tail(True)

                @pl.when(jnp.logical_not(is_fixed))
                def tail_online():
                    _run_tail(False)

            o_out[...] = o_sc[...]
            m_out[...] = m_sc[...]
            l_out[...] = l_sc[...]

    in_specs = [
        pl.BlockSpec(
            (None, bq, head_dim_qk),
            lambda h, uq, i, uk, j, *_: (uq * num_q_heads + h, i, 0),
        ),
        pl.BlockSpec(
            (None, bkv, head_dim_qk),
            lambda h, uq, i, uk, j, *_: (
                uk * num_kv_heads + (h // q_heads_per_kv_head),
                j,
                0,
            ),
        ),
        pl.BlockSpec(
            (None, bkv, head_dim_v),
            lambda h, uq, i, uk, j, *_: (
                uk * num_kv_heads + (h // q_heads_per_kv_head),
                j,
                0,
            ),
        ),
    ]
    call_args: list[Any] = [mk, q, k, v]
    if has_tail:
        in_specs.extend(
            [
                pl.BlockSpec(
                    (None, pad_tail, head_dim_qk),
                    lambda h, uq, i, uk, j, *_: (h // q_heads_per_kv_head, 0, 0),
                ),
                pl.BlockSpec(
                    (None, pad_tail, head_dim_v),
                    lambda h, uq, i, uk, j, *_: (h // q_heads_per_kv_head, 0, 0),
                ),
            ]
        )
        call_args.extend([k_tail, v_tail])

    def out_map(h, uq, i, uk, j, *_):
        return (uq * num_q_heads + h, 0, i)

    out_shapes = [
        jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
        jax.ShapeDtypeStruct((NUM_SUBLANES, bq), jnp.float32),
        jax.ShapeDtypeStruct((head_dim_v, bq), jnp.float32),
        jax.ShapeDtypeStruct((total_q_heads, head_dim_v, s_local), jnp.float32),
        jax.ShapeDtypeStruct((total_q_heads, NUM_SUBLANES, s_local), jnp.float32),
        jax.ShapeDtypeStruct((total_q_heads, NUM_SUBLANES, s_local), jnp.float32),
    ]
    out_specs = [
        pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
        pl.BlockSpec((NUM_SUBLANES, bq), lambda *_: (0, 0)),
        pl.BlockSpec((head_dim_v, bq), lambda *_: (0, 0)),
        pl.BlockSpec((None, head_dim_v, bq), out_map),
        pl.BlockSpec((None, NUM_SUBLANES, bq), out_map),
        pl.BlockSpec((None, NUM_SUBLANES, bq), out_map),
    ]

    compiler_kwargs: dict[str, Any] = {
        "dimension_semantics": (
            "parallel",
            "arbitrary",
            "arbitrary",
            "arbitrary",
            "arbitrary",
        ),
        "flags": {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
        "vmem_limit_bytes": _splash_vmem_limit_bytes(),
        "disable_bounds_checks": s_local % NUM_SUBLANES == 0,
        "skip_device_barrier": True,
    }

    pallas_kwargs: dict[str, Any] = {
        "grid_spec": pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=(num_q_heads, uly_size, q_tiles, uly_size, full_tiles),
        ),
        "compiler_params": pltpu.CompilerParams(**compiler_kwargs),
        "out_shape": out_shapes,
    }
    if interpret:
        pallas_kwargs["interpret"] = interpret

    all_out = pl.pallas_call(_kern, **pallas_kwargs)(*call_args)
    return all_out[3], all_out[4][:, 0:1], all_out[5][:, 0:1]
