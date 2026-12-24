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
"""Persistent two-hop Ulysses-split ring attention megakernel (``ATTN_V4``).

Opt-in with ``VLLM_OMNI_TPU_ATTN_V4=1`` (default off, so
``ring_flash_attention_uly_split_bhsd`` runs unchanged).

For ``ring_size == 2`` a single ``pallas_call`` computes both ring hops: the
peer's K/V shards are fetched with in-kernel remote DMAs that overlap hop-0
compute, the ``(o, l)`` accumulators stay in VMEM across both hops, and the
final normalization is fused, so no partial outputs round-trip through HBM.
When every head passes the fixed-m gate the kernel runs the fixed-m update;
otherwise ``ring_flash_attention_uly_split_v4`` falls back to two residual
splash calls merged with ``partial_to_lse`` / ``merge_partials``.

Ragged Ulysses tails whose lengths are ``NUM_SUBLANES``-aligned are DMA'd
inline into the next KV slot; other tails go through padded tail buffers.

``precomputed_stats_already_uly_exchanged`` lets callers that already did the
Ulysses exchange (the fused QKV and o-proj megakernels) pass their fixed-m
statistics straight through.
"""

from __future__ import annotations

import math
import os
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
    LOG2_E,
    RING_V_MAX_BOUND,
    ring_fixed_m_operands_from_stats,
    ring_fixed_m_operands_uly_split,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.wan_splash_kernel import (
    DEFAULT_MASK_VALUE,
    FIXED_M_RECENTER,
    FIXED_M_SAFE_BOUND,
    LSE_EPS,
    NT_DIM_NUMBERS,
    NUM_SUBLANES,
    BlockSizes,
    _exp2,
    _resolve_compiler_flags,
    _splash_vmem_limit_bytes,
    _uly_split_plan,
)

NUM_LANES = 128

ATTN_V4_ENV = "VLLM_OMNI_TPU_ATTN_V4"

# 8 x 2304 = 18432 = 9 x 2048: WAN 2.2 720p (s_local=18944) keeps the exact same
# main/tail split with one fewer KV block per Ulysses shard, which removes one
# MXU pipeline fill/drain per shard (about -0.23 ms per call on v7x).
DEFAULT_V4_BLOCK_KV = 2304
# VMEM guard: bkv=3072 at bq=4736 exhausts 64 MiB VMEM on register-spill slots.
_MAX_V4_SCORE_TILE = 4736 * 2304


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _pad_and_concat_tails(
    k: jax.Array,
    v: jax.Array,
    *,
    num_kv_heads: int,
    s_main: int,
    tail_lens: tuple[int, ...],
) -> tuple[jax.Array | None, jax.Array | None, int, int]:
    """Extracts and 8-aligns trailing valid KV rows across Ulysses shards."""
    tot_tail = sum(tail_lens)
    if tot_tail <= 0:
        return None, None, 0, 0
    pad_tail = ((tot_tail + NUM_SUBLANES - 1) // NUM_SUBLANES) * NUM_SUBLANES
    k_parts = [
        k[u * num_kv_heads : (u + 1) * num_kv_heads, s_main : s_main + tl, :]
        for u, tl in enumerate(tail_lens)
        if tl > 0
    ]
    v_parts = [
        v[u * num_kv_heads : (u + 1) * num_kv_heads, s_main : s_main + tl, :]
        for u, tl in enumerate(tail_lens)
        if tl > 0
    ]
    k_tail = jnp.concatenate(k_parts, axis=1)
    v_tail = jnp.concatenate(v_parts, axis=1)
    if pad_tail > tot_tail:
        k_tail = jnp.pad(k_tail, ((0, 0), (0, pad_tail - tot_tail), (0, 0)))
        v_tail = jnp.pad(v_tail, ((0, 0), (0, pad_tail - tot_tail), (0, 0)))
    return k_tail, v_tail, tot_tail, pad_tail


def _ring_barrier(ring_axis: str, peer: Any) -> None:
    """Barrier across ring=2 peers before/after DMA."""
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, device_id={ring_axis: peer})
    pl.semaphore_wait(barrier)


def _make_persistent_step_fn(run_one_q_tile_fn: Any) -> Any:
    """Module-level factory so lax.fori_loop avoids PF108 local closure lint."""

    def _step(step: Any, _: None) -> None:
        run_one_q_tile_fn(step)

    return _step


def attn_v4_enabled() -> bool:
    return _env_flag(ATTN_V4_ENV, False)


def _maybe_override_block_kv(
    bsizes: BlockSizes,
    full_tiles: int,
    tail_lens: tuple[int, ...],
    *,
    s_local: int,
    kv_seq_len: int | None,
    uly_size: int,
) -> tuple[BlockSizes, int, tuple[int, ...]]:
    """Returns ``(bsizes, full_tiles, tail_lens)`` with an optional larger block_kv.

    The override is only adopted when it keeps the identical main/tail split
    (same ``s_main``), strictly reduces the KV block count, and stays within
    the VMEM-safe score tile size. Otherwise the original plan is returned.
    """
    orig = (bsizes, full_tiles, tail_lens)
    req = DEFAULT_V4_BLOCK_KV
    if req <= 0 or req == bsizes.block_kv or req % NUM_LANES != 0:
        return orig
    if req * bsizes.block_q > _MAX_V4_SCORE_TILE:
        return orig
    new_full = s_local // req
    if new_full < 1 or new_full >= full_tiles:
        return orig
    if new_full * req != full_tiles * bsizes.block_kv:
        return orig
    if sum(tail_lens) > req:
        return orig
    del kv_seq_len, uly_size  # Same s_main => identical tail_lens.
    return BlockSizes(bsizes.block_q, req), new_full, tail_lens


def _normalize_mk_for_kernel(
    mk: jax.Array,
    *,
    num_q_heads: int,
    uly_size: int,
) -> jax.Array:
    """Returns 2D ``(2, entries)`` SMEM metadata."""
    total_q_heads = num_q_heads * uly_size
    if mk.ndim == 2:
        if mk.shape[0] != 2:
            raise ValueError(f"Expected mk leading dim 2, got {mk.shape}")
        if mk.shape[1] == total_q_heads:
            return mk.astype(jnp.float32)
        if mk.shape[1] == num_q_heads:
            return jnp.tile(mk.astype(jnp.float32), (1, uly_size))
        raise ValueError(
            f"Incompatible mk shape {mk.shape} for "
            f"num_q_heads={num_q_heads}, uly_size={uly_size}"
        )
    raise ValueError(f"Expected mk ndim 2, got {mk.ndim}")


def _mask_kv_tail(
    qk: jax.Array,
    v_chunk: jax.Array,
    valid_len: int,
) -> tuple[jax.Array, jax.Array]:
    v_mask = lax.broadcasted_iota(jnp.int32, v_chunk.shape, 0) < valid_len
    v_masked = jnp.where(v_mask, v_chunk, jnp.asarray(0, dtype=v_chunk.dtype))
    qk_mask = lax.broadcasted_iota(jnp.int32, qk.shape, 0) < valid_len
    qk_masked = jnp.where(qk_mask, qk, DEFAULT_MASK_VALUE)
    return qk_masked, v_masked


def _fixed_inner_step(
    q_sub: jax.Array,
    k_chunk: jax.Array,
    v_chunk: jax.Array,
    o_acc: jax.Array,
    l_acc: jax.Array,
    m_fixed: jax.Array,
    *,
    score_scale: float,
    valid_len: int | None,
) -> tuple[jax.Array, jax.Array]:
    """Single fixed-m update over one ``(bkv_c, sq)`` tile."""
    qk = lax.dot_general(
        k_chunk, q_sub, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    if score_scale != 1.0:
        qk = qk * score_scale
    if valid_len is not None:
        qk, v_chunk = _mask_kv_tail(qk, v_chunk, valid_len)

    sv_dims = (((0,), (0,)), ((), ()))
    s_curr = _exp2(qk - m_fixed)
    s_cast = s_curr.astype(q_sub.dtype)
    l_acc = l_acc + s_curr.sum(axis=0, keepdims=True).astype(jnp.float32)
    o_acc = o_acc + lax.dot_general(
        v_chunk, s_cast, sv_dims, preferred_element_type=jnp.float32
    )
    return o_acc, l_acc


def _run_fori(lo: int, hi: int, body_fn: Any, init_val: Any) -> Any:
    """Module-level wrapper so ``lax.fori_loop`` passes PF108 cleanly."""
    return lax.fori_loop(lo, hi, body_fn, init_val)


def _compute_kv_block(
    q_buf: Any,
    k_buf: Any,
    v_buf: Any,
    o_sc: Any,
    l_sc: Any,
    m_fixed: Any,
    *,
    score_scale: float,
) -> None:
    """Computes one ``(bkv, D)`` K/V block with the fixed-m update."""
    o_new, l_new = _fixed_inner_step(
        q_buf[...],
        k_buf[...],
        v_buf[...],
        o_sc[...],
        l_sc[...],
        m_fixed,
        score_scale=score_scale,
        valid_len=None,
    )
    o_sc[...] = o_new
    l_sc[...] = l_new


def _compute_tail_block(
    q_buf: Any,
    kt_buf: Any,
    vt_buf: Any,
    o_sc: Any,
    l_sc: Any,
    m_fixed: Any,
    *,
    tot_tail: int,
    bkv: int,
    score_scale: float,
) -> None:
    """Computes the ragged Ulysses-tail K/V block inside ``kt_buf/vt_buf``."""
    full_t = tot_tail // bkv
    rem_t = tot_tail % bkv
    aligned_rem = (
        ((rem_t + NUM_SUBLANES - 1) // NUM_SUBLANES) * NUM_SUBLANES if rem_t > 0 else 0
    )
    q_sub = q_buf[...]
    o_acc = o_sc[...]
    l_acc = l_sc[...]

    for t_idx in range(full_t):
        sk = pl.ds(t_idx * bkv, bkv)
        o_acc, l_acc = _fixed_inner_step(
            q_sub,
            kt_buf[sk, :],
            vt_buf[sk, :],
            o_acc,
            l_acc,
            m_fixed,
            score_scale=score_scale,
            valid_len=None,
        )

    if rem_t > 0:
        start = full_t * bkv
        sk = pl.ds(start, aligned_rem)
        valid_len = None if rem_t == aligned_rem else rem_t
        o_acc, l_acc = _fixed_inner_step(
            q_sub,
            kt_buf[sk, :],
            vt_buf[sk, :],
            o_acc,
            l_acc,
            m_fixed,
            score_scale=score_scale,
            valid_len=valid_len,
        )

    o_sc[...] = o_acc
    l_sc[...] = l_acc


def _plan_inline_tail(
    *,
    s_local: int,
    s_main: int,
    bkv: int,
    tail_lens: tuple[int, ...],
) -> tuple[bool, tuple[int, ...], int]:
    """Returns ``(use_inline, tail_copy_lens, rem_copy_len)``."""
    tot_tail = sum(tail_lens)
    if tot_tail == 0:
        return False, (), s_main
    if any(tl % NUM_SUBLANES != 0 for tl in tail_lens):
        return False, (), s_main

    padded = tuple(
        min(s_local - s_main, ((tl + NUM_LANES - 1) // NUM_LANES) * NUM_LANES)
        if tl > 0
        else 0
        for tl in tail_lens
    )
    copy_lens = padded if sum(padded) <= bkv else tuple(tail_lens)
    # Check strictly that non-last nonzero tail shards have zero slack between
    # valid rows and copied rows so packed tail rows [0:tot_tail] stay contiguous.
    nonzero_indices = [u for u, tl in enumerate(tail_lens) if tl > 0]
    for u in nonzero_indices[:-1]:
        if copy_lens[u] != tail_lens[u]:
            copy_lens = tuple(tail_lens)
            break
    if any(s_main + cl > s_local for cl in copy_lens) or sum(copy_lens) > bkv:
        return False, (), s_main
    rem_copy_len = s_main + max(copy_lens)
    return True, copy_lens, rem_copy_len


def persistent_ring_flash_attention_uly_split_v4(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mk: jax.Array,
    bsizes: BlockSizes,
    *,
    uly_size: int,
    full_tiles: int,
    tail_lens: tuple[int, ...],
    score_scale: float,
    ring_axis: str = "ring",
    out_dtype: Any | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    interpret: Any = False,
) -> jax.Array:
    """Single-launch persistent 2-hop Ulysses-split ring attention megakernel."""
    if lax.axis_size(ring_axis) != 2:
        raise ValueError(
            f"persistent_v4 requires ring_size == 2, got {lax.axis_size(ring_axis)}"
        )
    q3 = q[0] if q.ndim == 4 else q
    k3 = k[0] if k.ndim == 4 else k
    v3 = v[0] if v.ndim == 4 else v
    total_q_heads, s_local, head_dim_qk = q3.shape
    total_kv_heads, _, head_dim_v = v3.shape
    num_q_heads = total_q_heads // uly_size
    num_kv_heads = total_kv_heads // uly_size
    q_heads_per_kv_head = num_q_heads // num_kv_heads
    bq, bkv = bsizes.block_q, bsizes.block_kv
    q_tiles = s_local // bq
    s_main = full_tiles * bkv
    tot_tail = sum(tail_lens)
    has_tail = tot_tail > 0

    eff_out_dtype = q3.dtype if out_dtype is None else out_dtype

    mk_2d = _normalize_mk_for_kernel(mk, num_q_heads=num_q_heads, uly_size=uly_size)

    use_inline_tail, tail_copy_lens, rem_copy_len = _plan_inline_tail(
        s_local=s_local,
        s_main=s_main,
        bkv=bkv,
        tail_lens=tail_lens,
    )
    legacy_tail = has_tail and not use_inline_tail
    if legacy_tail:
        k_tail, v_tail, tot_tail, pad_tail = _pad_and_concat_tails(
            k3,
            v3,
            num_kv_heads=num_kv_heads,
            s_main=s_main,
            tail_lens=tail_lens,
        )
    else:
        k_tail = v_tail = None
        pad_tail = 0

    if num_kv_heads >= 5:
        head_chunks: tuple[tuple[int, int], ...] = (
            (0, 1),
            (1, 4),
            (4, num_kv_heads),
        )
    elif num_kv_heads >= 2:
        head_chunks = ((0, 1), (1, num_kv_heads))
    else:
        head_chunks = ((0, num_kv_heads),)
    n_chunks = len(head_chunks)

    tiles_per_q_head_pair = q_heads_per_kv_head * q_tiles
    tiles_per_kvh = uly_size * tiles_per_q_head_pair
    total_q_tiles = num_kv_heads * tiles_per_kvh

    _, eff_disable_bc, eff_skip_barrier = _resolve_compiler_flags(
        uniform_fixed_m=True,
        disable_bounds_checks=disable_bounds_checks,
        skip_device_barrier=skip_device_barrier,
    )

    def _decode_step(step: Any) -> tuple[Any, Any]:
        kvh = lax.div(step, tiles_per_kvh)
        rem = lax.rem(step, tiles_per_kvh)
        uq = lax.div(rem, tiles_per_q_head_pair)
        rem2 = lax.rem(rem, tiles_per_q_head_pair)
        hq_local = lax.div(rem2, q_tiles)
        qi = lax.rem(rem2, q_tiles)
        h_q = (uq * num_kv_heads + kvh) * q_heads_per_kv_head + hq_local
        return h_q, qi

    def _kern(mk_ref, q_hbm, k_hbm, v_hbm, *refs):
        idx = 0
        if legacy_tail:
            kt_hbm, vt_hbm = refs[idx], refs[idx + 1]
            idx += 2
        else:
            kt_hbm = vt_hbm = None

        out_hbm = refs[idx]
        idx += 1
        k_rem_hbm, v_rem_hbm = refs[idx], refs[idx + 1]
        idx += 2
        if legacy_tail:
            kt_rem_hbm, vt_rem_hbm = refs[idx], refs[idx + 1]
            idx += 2
        else:
            kt_rem_hbm = vt_rem_hbm = None

        q_vmem = refs[idx]
        o_sc = refs[idx + 1]
        l_sc = refs[idx + 2]
        idx += 3
        k_vmem, v_vmem = refs[idx], refs[idx + 1]
        idx += 2
        if legacy_tail:
            kt_vmem, vt_vmem = refs[idx], refs[idx + 1]
            idx += 2
        else:
            kt_vmem = vt_vmem = None
        out_vmem = refs[idx]
        idx += 1

        sem_k = refs[idx]
        sem_v = refs[idx + 1]
        sem_q = refs[idx + 2]
        sem_out = refs[idx + 3]
        idx += 4
        if legacy_tail:
            sem_kt, sem_vt = refs[idx], refs[idx + 1]
            idx += 2
        else:
            sem_kt = sem_vt = None
        send_k_sem = refs[idx]
        recv_k_sem = refs[idx + 1]
        send_v_sem = refs[idx + 2]
        recv_v_sem = refs[idx + 3]
        idx += 4
        if legacy_tail:
            send_kt_sem, recv_kt_sem, send_vt_sem, recv_vt_sem = refs[idx : idx + 4]
            idx += 4
        else:
            send_kt_sem = recv_kt_sem = send_vt_sem = recv_vt_sem = None

        my_ring = lax.axis_index(ring_axis)
        ring_partner = lax.rem(my_ring + 1, 2)

        _ring_barrier(ring_axis, ring_partner)

        # Launch remote K/V chunk transfers across ring before compute begins so
        # ICI overlaps behind hop 0 compute of each chunk.
        k_copies: list[list[Any]] = []
        v_copies: list[list[Any]] = []
        for c, (lo, hi) in enumerate(head_chunks):
            c_k = []
            c_v = []
            hc = hi - lo
            for uk in range(uly_size):
                h0 = uk * num_kv_heads + lo
                h_ds = pl.ds(h0, hc)
                if rem_copy_len == s_local:
                    src_k_ref = k_hbm.at[h_ds]
                    dst_k_ref = k_rem_hbm.at[h_ds]
                    src_v_ref = v_hbm.at[h_ds]
                    dst_v_ref = v_rem_hbm.at[h_ds]
                else:
                    s_ds = pl.ds(0, rem_copy_len)
                    src_k_ref = k_hbm.at[h_ds, s_ds, :]
                    dst_k_ref = k_rem_hbm.at[h_ds, s_ds, :]
                    src_v_ref = v_hbm.at[h_ds, s_ds, :]
                    dst_v_ref = v_rem_hbm.at[h_ds, s_ds, :]
                ck = pltpu.make_async_remote_copy(
                    src_k_ref,
                    dst_k_ref,
                    send_k_sem.at[c, uk],
                    recv_k_sem.at[c, uk],
                    device_id={ring_axis: ring_partner},
                )
                cv = pltpu.make_async_remote_copy(
                    src_v_ref,
                    dst_v_ref,
                    send_v_sem.at[c, uk],
                    recv_v_sem.at[c, uk],
                    device_id={ring_axis: ring_partner},
                )
                ck.start()
                cv.start()
                c_k.append(ck)
                c_v.append(cv)
            k_copies.append(c_k)
            v_copies.append(c_v)

        kt_copy = vt_copy = None
        if legacy_tail:
            assert kt_hbm is not None and vt_hbm is not None
            assert kt_rem_hbm is not None and vt_rem_hbm is not None
            kt_copy = pltpu.make_async_remote_copy(
                kt_hbm,
                kt_rem_hbm,
                send_kt_sem.at[0],
                recv_kt_sem.at[0],
                device_id={ring_axis: ring_partner},
            )
            vt_copy = pltpu.make_async_remote_copy(
                vt_hbm,
                vt_rem_hbm,
                send_vt_sem.at[0],
                recv_vt_sem.at[0],
                device_id={ring_axis: ring_partner},
            )
            kt_copy.start()
            vt_copy.start()

        def _wait_remote_uk(step_cur: Any, uk_w: int) -> None:
            for ci, (lo, _hi) in enumerate(head_chunks):

                @pl.when(step_cur == lo * tiles_per_kvh)
                def _wu(_ci: int = ci) -> None:
                    k_copies[_ci][uk_w].wait_recv()
                    v_copies[_ci][uk_w].wait_recv()
                    if legacy_tail and _ci == 0 and uk_w == 0:
                        assert kt_copy is not None and vt_copy is not None
                        kt_copy.wait_recv()
                        vt_copy.wait_recv()

        def _start_q_dma(h_q: Any, qi: Any, slot: Any) -> Any:
            q_off = pl.multiple_of(qi * bq, bq)
            cp = pltpu.make_async_copy(
                q_hbm.at[h_q, pl.ds(q_off, bq), :],
                q_vmem.at[slot],
                sem_q.at[slot],
            )
            cp.start()
            return cp

        def _wait_q_dma(h_q: Any, qi: Any, slot: Any) -> None:
            q_off = pl.multiple_of(qi * bq, bq)
            pltpu.make_async_copy(
                q_hbm.at[h_q, pl.ds(q_off, bq), :],
                q_vmem.at[slot],
                sem_q.at[slot],
            ).wait()

        def _start_kv_dma(src_k: Any, src_v: Any, kvh: Any, uk: Any, j: Any, slot: Any):
            kv_idx = uk * num_kv_heads + kvh
            j_off = pl.multiple_of(j * bkv, bkv)
            s_ds = pl.ds(j_off, bkv)
            ck = pltpu.make_async_copy(
                src_k.at[kv_idx, s_ds, :], k_vmem.at[slot], sem_k.at[slot]
            )
            cv = pltpu.make_async_copy(
                src_v.at[kv_idx, s_ds, :], v_vmem.at[slot], sem_v.at[slot]
            )
            ck.start()
            cv.start()
            return ck, cv

        def _wait_kv_at(
            src_k: Any, src_v: Any, kvh: Any, uk: Any, j: Any, slot: Any
        ) -> None:
            kv_idx = uk * num_kv_heads + kvh
            j_off = pl.multiple_of(j * bkv, bkv)
            s_ds = pl.ds(j_off, bkv)
            pltpu.make_async_copy(
                src_k.at[kv_idx, s_ds, :], k_vmem.at[slot], sem_k.at[slot]
            ).wait()
            pltpu.make_async_copy(
                src_v.at[kv_idx, s_ds, :], v_vmem.at[slot], sem_v.at[slot]
            ).wait()

        def _start_inline_tail_dma(src_k: Any, src_v: Any, kvh: Any, slot: Any):
            k_list = []
            v_list = []
            off = 0
            for uk, (tl, cl) in enumerate(zip(tail_lens, tail_copy_lens)):
                if tl <= 0:
                    continue
                kv_idx = uk * num_kv_heads + kvh
                src_ds = pl.ds(s_main, cl)
                dst_ds = pl.ds(off, cl)
                ck = pltpu.make_async_copy(
                    src_k.at[kv_idx, src_ds, :],
                    k_vmem.at[slot, dst_ds, :],
                    sem_k.at[slot],
                )
                cv = pltpu.make_async_copy(
                    src_v.at[kv_idx, src_ds, :],
                    v_vmem.at[slot, dst_ds, :],
                    sem_v.at[slot],
                )
                ck.start()
                cv.start()
                k_list.append(ck)
                v_list.append(cv)
                off += cl
            return k_list, v_list

        def _wait_inline_tail_dma(src_k: Any, src_v: Any, kvh: Any, slot: Any) -> None:
            off = 0
            for uk, (tl, cl) in enumerate(zip(tail_lens, tail_copy_lens)):
                if tl <= 0:
                    continue
                kv_idx = uk * num_kv_heads + kvh
                src_ds = pl.ds(s_main, cl)
                dst_ds = pl.ds(off, cl)
                pltpu.make_async_copy(
                    src_k.at[kv_idx, src_ds, :],
                    k_vmem.at[slot, dst_ds, :],
                    sem_k.at[slot],
                ).wait()
                pltpu.make_async_copy(
                    src_v.at[kv_idx, src_ds, :],
                    v_vmem.at[slot, dst_ds, :],
                    sem_v.at[slot],
                ).wait()
                off += cl

        total_kv_blocks = uly_size * full_tiles
        hop0_start = 0
        if use_inline_tail:
            tail0_slot = total_kv_blocks & 1
            hop1_start = tail0_slot ^ 1
            tail1_slot = (hop1_start + total_kv_blocks) & 1
        else:
            tail0_slot = 0
            hop1_start = 0
            tail1_slot = 0

        def _run_hop_unified(
            q_buf: Any,
            src_k: Any,
            src_v: Any,
            kvh: Any,
            start_slot: int,
            m_fixed: Any,
            *,
            step_outer: Any,
            staged_remote: bool,
        ) -> None:
            def _unified_kv(step_kv: Any, _: None) -> None:
                cur = (start_slot + step_kv) & 1
                nxt = cur ^ 1
                uk_c = lax.div(step_kv, full_tiles)
                j_c = lax.rem(step_kv, full_tiles)
                next_kv = step_kv + 1

                @pl.when(next_kv < total_kv_blocks)
                def _pref():
                    if staged_remote and uly_size > 1:
                        for uk_r in range(1, uly_size):

                            @pl.when(next_kv == uk_r * full_tiles)
                            def _wuk(_uk_r: int = uk_r) -> None:
                                _wait_remote_uk(step_outer, _uk_r)

                    uk_n = lax.div(next_kv, full_tiles)
                    j_n = lax.rem(next_kv, full_tiles)
                    _start_kv_dma(src_k, src_v, kvh, uk_n, j_n, nxt)

                if use_inline_tail:

                    @pl.when(next_kv == total_kv_blocks)
                    def _pref_tail():
                        _start_inline_tail_dma(src_k, src_v, kvh, nxt)

                _wait_kv_at(src_k, src_v, kvh, uk_c, j_c, cur)
                _compute_kv_block(
                    q_buf,
                    k_vmem.at[cur],
                    v_vmem.at[cur],
                    o_sc,
                    l_sc,
                    m_fixed,
                    score_scale=score_scale,
                )

            _run_fori(0, total_kv_blocks, _unified_kv, None)

        # Prolog: prefetch first Q tile and first Hop-0 K/V block.
        h0, qi0 = _decode_step(0)
        q0_cp = _start_q_dma(h0, qi0, 0)
        _start_kv_dma(k_hbm, v_hbm, 0, 0, 0, hop0_start)

        def _run_step(step: Any) -> None:
            cur_q = step & 1
            nxt_q = cur_q ^ 1
            cur_o = cur_q

            h_q, qi = _decode_step(step)
            kvh = lax.div(step, tiles_per_kvh)

            @pl.when(step == 0)
            def _wait_q0():
                q0_cp.wait()

            @pl.when(step > 0)
            def _wait_qn():
                _wait_q_dma(h_q, qi, cur_q)

            @pl.when(step + 1 < total_q_tiles)
            def _pref_q_next():
                hn, qin = _decode_step(step + 1)
                _start_q_dma(hn, qin, nxt_q)

            m_fixed = mk_ref[0, h_q] - FIXED_M_RECENTER

            o_sc[...] = jnp.zeros_like(o_sc)
            l_sc[...] = jnp.zeros_like(l_sc)

            q_tile_ref = q_vmem.at[cur_q]
            leg_kt_l = leg_vt_l = None
            if legacy_tail:
                assert kt_hbm is not None and vt_hbm is not None
                leg_kt_l = pltpu.make_async_copy(kt_hbm.at[kvh], kt_vmem, sem_kt.at[0])
                leg_vt_l = pltpu.make_async_copy(vt_hbm.at[kvh], vt_vmem, sem_vt.at[0])
                leg_kt_l.start()
                leg_vt_l.start()

            _run_hop_unified(
                q_tile_ref,
                k_hbm,
                v_hbm,
                kvh,
                hop0_start,
                m_fixed,
                step_outer=step,
                staged_remote=False,
            )

            _wait_remote_uk(step, 0)
            _start_kv_dma(k_rem_hbm, v_rem_hbm, kvh, 0, 0, hop1_start)

            leg_kt_r = leg_vt_r = None
            if legacy_tail:
                assert leg_kt_l is not None and leg_vt_l is not None
                assert kt_rem_hbm is not None and vt_rem_hbm is not None
                leg_kt_l.wait()
                leg_vt_l.wait()
                leg_kt_r = pltpu.make_async_copy(
                    kt_rem_hbm.at[kvh], kt_vmem, sem_kt.at[0]
                )
                leg_vt_r = pltpu.make_async_copy(
                    vt_rem_hbm.at[kvh], vt_vmem, sem_vt.at[0]
                )
                leg_kt_r.start()
                leg_vt_r.start()
                _compute_tail_block(
                    q_tile_ref,
                    kt_vmem,
                    vt_vmem,
                    o_sc,
                    l_sc,
                    m_fixed,
                    tot_tail=tot_tail,
                    bkv=bkv,
                    score_scale=score_scale,
                )
            elif use_inline_tail:
                _wait_inline_tail_dma(k_hbm, v_hbm, kvh, tail0_slot)
                _compute_tail_block(
                    q_tile_ref,
                    k_vmem.at[tail0_slot],
                    v_vmem.at[tail0_slot],
                    o_sc,
                    l_sc,
                    m_fixed,
                    tot_tail=tot_tail,
                    bkv=bkv,
                    score_scale=score_scale,
                )

            _run_hop_unified(
                q_tile_ref,
                k_rem_hbm,
                v_rem_hbm,
                kvh,
                hop1_start,
                m_fixed,
                step_outer=step,
                staged_remote=True,
            )

            @pl.when(step + 1 < total_q_tiles)
            def _pref_next_step_kv0():
                next_kvh = lax.div(step + 1, tiles_per_kvh)
                _start_kv_dma(k_hbm, v_hbm, next_kvh, 0, 0, hop0_start)

            if legacy_tail:
                assert leg_kt_r is not None and leg_vt_r is not None
                leg_kt_r.wait()
                leg_vt_r.wait()
                _compute_tail_block(
                    q_tile_ref,
                    kt_vmem,
                    vt_vmem,
                    o_sc,
                    l_sc,
                    m_fixed,
                    tot_tail=tot_tail,
                    bkv=bkv,
                    score_scale=score_scale,
                )
            elif use_inline_tail:
                _wait_inline_tail_dma(k_rem_hbm, v_rem_hbm, kvh, tail1_slot)
                _compute_tail_block(
                    q_tile_ref,
                    k_vmem.at[tail1_slot],
                    v_vmem.at[tail1_slot],
                    o_sc,
                    l_sc,
                    m_fixed,
                    tot_tail=tot_tail,
                    bkv=bkv,
                    score_scale=score_scale,
                )

            @pl.when(step >= 2)
            def _wait_prev_o():
                ph_q, pqi = _decode_step(step - 2)
                pq_off = pl.multiple_of(pqi * bq, bq)
                pltpu.make_async_copy(
                    out_vmem.at[cur_o],
                    out_hbm.at[ph_q, :, pl.ds(pq_off, bq)],
                    sem_out.at[cur_o],
                ).wait()

            # Normalize into out_vmem[cur_o].
            l_tot = l_sc[...]
            l_safe = jnp.maximum(l_tot, LSE_EPS)
            inv_l = 1.0 / l_safe
            out_vmem.at[cur_o][...] = jnp.where(
                l_tot[0:1, :] > 0.0, o_sc[...] * inv_l[0:1, :], 0.0
            ).astype(eff_out_dtype)

            q_off_out = pl.multiple_of(qi * bq, bq)
            oc = pltpu.make_async_copy(
                out_vmem.at[cur_o],
                out_hbm.at[h_q, :, pl.ds(q_off_out, bq)],
                sem_out.at[cur_o],
            )
            oc.start()

        lax.fori_loop(0, total_q_tiles, _make_persistent_step_fn(_run_step), None)

        for prev in (1, 2):
            if total_q_tiles >= prev:
                tstep = total_q_tiles - prev
                th_q, tqi = _decode_step(tstep)
                tq_off = pl.multiple_of(tqi * bq, bq)
                slot = tstep & 1
                pltpu.make_async_copy(
                    out_vmem.at[slot],
                    out_hbm.at[th_q, :, pl.ds(tq_off, bq)],
                    sem_out.at[slot],
                ).wait()

        # Ensure all outbound remote DMAs completed before returning.
        for c_list in k_copies:
            for ck in c_list:
                ck.wait_send()
        for c_list in v_copies:
            for cv in c_list:
                cv.wait_send()
        if legacy_tail:
            assert kt_copy is not None and vt_copy is not None
            kt_copy.wait_send()
            vt_copy.wait_send()

    # Build BlockSpecs, out_shapes, and scratch allocations.
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    in_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        hbm_spec,
        hbm_spec,
        hbm_spec,
    ]
    call_args: list[Any] = [mk_2d, q3, k3, v3]
    if legacy_tail:
        in_specs.extend([hbm_spec, hbm_spec])
        call_args.extend([k_tail, v_tail])

    out_shapes: list[jax.ShapeDtypeStruct] = [
        jax.ShapeDtypeStruct((total_q_heads, head_dim_v, s_local), eff_out_dtype),
        jax.ShapeDtypeStruct((total_kv_heads, rem_copy_len, head_dim_qk), k3.dtype),
        jax.ShapeDtypeStruct((total_kv_heads, rem_copy_len, head_dim_v), v3.dtype),
    ]
    out_specs = [hbm_spec, hbm_spec, hbm_spec]
    if legacy_tail:
        assert k_tail is not None and v_tail is not None
        out_shapes.extend(
            [
                jax.ShapeDtypeStruct(k_tail.shape, k3.dtype),
                jax.ShapeDtypeStruct(v_tail.shape, v3.dtype),
            ]
        )
        out_specs.extend([hbm_spec, hbm_spec])

    scratch_shapes: list[Any] = [
        pltpu.VMEM((2, bq, head_dim_qk), jnp.bfloat16),  # q_vmem
        pltpu.VMEM((head_dim_v, bq), jnp.float32),  # o_sc
        pltpu.VMEM((NUM_SUBLANES, bq), jnp.float32),  # l_sc
        pltpu.VMEM((2, bkv, head_dim_qk), jnp.bfloat16),  # k_vmem
        pltpu.VMEM((2, bkv, head_dim_v), jnp.bfloat16),  # v_vmem
    ]
    if legacy_tail:
        scratch_shapes.extend(
            [
                pltpu.VMEM((pad_tail, head_dim_qk), jnp.bfloat16),
                pltpu.VMEM((pad_tail, head_dim_v), jnp.bfloat16),
            ]
        )
    scratch_shapes.extend(
        [
            pltpu.VMEM((2, head_dim_v, bq), eff_out_dtype),  # out_vmem
            pltpu.SemaphoreType.DMA((2,)),  # sem_k
            pltpu.SemaphoreType.DMA((2,)),  # sem_v
            pltpu.SemaphoreType.DMA((2,)),  # sem_q
            pltpu.SemaphoreType.DMA((2,)),  # sem_out
        ]
    )
    if legacy_tail:
        scratch_shapes.extend(
            [
                pltpu.SemaphoreType.DMA((1,)),  # sem_kt
                pltpu.SemaphoreType.DMA((1,)),  # sem_vt
            ]
        )
    scratch_shapes.extend(
        [
            pltpu.SemaphoreType.DMA((n_chunks, uly_size)),  # send_k_sem
            pltpu.SemaphoreType.DMA((n_chunks, uly_size)),  # recv_k_sem
            pltpu.SemaphoreType.DMA((n_chunks, uly_size)),  # send_v_sem
            pltpu.SemaphoreType.DMA((n_chunks, uly_size)),  # recv_v_sem
        ]
    )
    if legacy_tail:
        scratch_shapes.extend(
            [
                pltpu.SemaphoreType.DMA((1,)),  # send_kt_sem
                pltpu.SemaphoreType.DMA((1,)),  # recv_kt_sem
                pltpu.SemaphoreType.DMA((1,)),  # send_vt_sem
                pltpu.SemaphoreType.DMA((1,)),  # recv_vt_sem
            ]
        )

    compiler_params_kwargs: dict[str, Any] = {
        "flags": {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
        "vmem_limit_bytes": _splash_vmem_limit_bytes(),
        "collective_id": 0,
    }
    if eff_disable_bc and s_local % NUM_SUBLANES == 0:
        compiler_params_kwargs["disable_bounds_checks"] = True
    if eff_skip_barrier:
        compiler_params_kwargs["skip_device_barrier"] = True

    pallas_kwargs: dict[str, Any] = {
        "out_shape": tuple(out_shapes),
        "grid": (),
        "in_specs": tuple(in_specs),
        "out_specs": tuple(out_specs),
        "scratch_shapes": tuple(scratch_shapes),
        "compiler_params": pltpu.CompilerParams(**compiler_params_kwargs),
    }
    if interpret:
        pallas_kwargs["interpret"] = interpret

    outs = pl.pallas_call(_kern, **pallas_kwargs)(*call_args)
    out_ring = outs[0]
    return out_ring[None]


def ring_flash_attention_uly_split_v4(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    uly_size: int,
    ring_axis: str = "ring",
    uly_axis: str | None = None,
    scale: float | None = None,
    kv_seq_len: int | None = None,
    qk_prescaled: bool | None = None,
    disable_bounds_checks: bool | None = None,
    skip_device_barrier: bool | None = None,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
    gate: float = FIXED_M_SAFE_BOUND,
    v_max_bound: float = RING_V_MAX_BOUND,
    v_ok: jax.Array | None = None,
    precomputed_stats: jax.Array | None = None,
    precomputed_stats_already_uly_exchanged: bool = False,
    fuse_final_norm: bool | None = None,
    interpret: Any = False,
) -> jax.Array:
    """Drop-in replacement for ``ring_flash_attention_uly_split_bhsd``."""
    del fuse_final_norm  # v4 always fuses final normalization in VMEM.
    ring_size = lax.axis_size(ring_axis)
    _, _, s_local, head_dim = q.shape
    use_prescale = bool(qk_prescaled)
    if use_prescale:
        score_scale = 1.0
    else:
        scale_factor = 1.0 / math.sqrt(head_dim) if scale is None else scale
        score_scale = scale_factor * LOG2_E

    plan = _uly_split_plan(
        s_local,
        kv_seq_len,
        uly_size,
        head_dim,
        zero_q_pad=zero_q_pad,
        block_q_override=block_q_override,
    )
    if plan is None:
        raise ValueError(
            f"Unsupported shape for attn_v4: s_local={s_local}, kv_seq_len={kv_seq_len}"
        )
    bsizes, full_tiles, tail_lens = plan
    bsizes, full_tiles, tail_lens = _maybe_override_block_kv(
        bsizes,
        full_tiles,
        tail_lens,
        s_local=s_local,
        kv_seq_len=kv_seq_len,
        uly_size=uly_size,
    )

    if precomputed_stats is not None:
        kv_orig_len = uly_size * s_local if kv_seq_len is None else kv_seq_len
        mk_arr, all_fixed_global = ring_fixed_m_operands_from_stats(
            precomputed_stats,
            head_dim=head_dim,
            score_scale=score_scale,
            ring_axis=ring_axis,
            uly_axis=uly_axis,
            kv_seq_len=kv_orig_len,
            gate=gate,
            v_max_bound=v_max_bound,
            precomputed_stats_already_uly_exchanged=(
                precomputed_stats_already_uly_exchanged
            ),
        )
    else:
        mk_arr, all_fixed_global = ring_fixed_m_operands_uly_split(
            q,
            k,
            v,
            uly_size=uly_size,
            score_scale=score_scale,
            ring_axis=ring_axis,
            gate=gate,
            v_max_bound=v_max_bound,
            v_ok=v_ok,
            kv_seq_len=kv_seq_len,
        )

    q_bf16 = q.astype(jnp.bfloat16)
    k_bf16 = k.astype(jnp.bfloat16)
    v_bf16 = v.astype(jnp.bfloat16)

    if ring_size == 2:

        def _pers_fixed(_: None) -> jax.Array:
            mk_u = jnp.stack([mk_arr[0], jnp.ones_like(mk_arr[0])])
            return persistent_ring_flash_attention_uly_split_v4(
                q_bf16,
                k_bf16,
                v_bf16,
                mk_u,
                bsizes,
                uly_size=uly_size,
                full_tiles=full_tiles,
                tail_lens=tail_lens,
                score_scale=score_scale,
                ring_axis=ring_axis,
                out_dtype=q.dtype,
                disable_bounds_checks=disable_bounds_checks,
                skip_device_barrier=skip_device_barrier,
                interpret=interpret,
            )

        def _direct_hybrid_lse_scan(_: None) -> jax.Array:
            from vllm_omni_torchtpu.kernels.diffusion_attention.wan_splash_kernel import (  # noqa: E501
                merge_partials,
                partial_to_lse,
                residual_flash_attention_uly_split_bhsd,
            )

            perm = [(i, (i + 1) % ring_size) for i in range(ring_size)]
            k_cur, v_cur = k_bf16, v_bf16
            o_acc: jax.Array | None = None
            lse_acc: jax.Array | None = None
            mk_2d = (
                jnp.stack(
                    [jnp.max(mk_arr[0], axis=-1), jnp.min(mk_arr[1], axis=-1)],
                    axis=0,
                )
                if mk_arr.ndim == 3
                else mk_arr
            )
            for hop in range(ring_size):
                is_last = hop == ring_size - 1
                if not is_last:
                    k_next = lax.ppermute(k_cur, axis_name=ring_axis, perm=perm)
                    v_next = lax.ppermute(v_cur, axis_name=ring_axis, perm=perm)
                o_curr, m_curr, l_curr = residual_flash_attention_uly_split_bhsd(
                    q_bf16,
                    k_cur,
                    v_cur,
                    uly_size=uly_size,
                    mk=mk_2d,
                    scale=scale,
                    kv_seq_len=kv_seq_len,
                    qk_prescaled=use_prescale,
                    disable_bounds_checks=disable_bounds_checks,
                    skip_device_barrier=skip_device_barrier,
                    zero_q_pad=zero_q_pad,
                    block_q_override=block_q_override,
                    interpret=bool(interpret),
                )
                o_part, lse_part = partial_to_lse(o_curr, m_curr, l_curr)
                if o_acc is None or lse_acc is None:
                    o_acc, lse_acc = o_part, lse_part
                else:
                    o_acc, lse_acc = merge_partials(o_acc, lse_acc, o_part, lse_part)
                if not is_last:
                    k_cur, v_cur = k_next, v_next
            assert o_acc is not None
            return o_acc.astype(q.dtype)

        return lax.cond(all_fixed_global, _pers_fixed, _direct_hybrid_lse_scan, None)

    # Non-persistent fallback (e.g. ring_size != 2).
    from vllm_omni_torchtpu.kernels.diffusion_attention.ring_attention import (
        ring_flash_attention_uly_split_bhsd,
    )

    return ring_flash_attention_uly_split_bhsd(
        q,
        k,
        v,
        uly_size=uly_size,
        ring_axis=ring_axis,
        uly_axis=uly_axis,
        scale=scale,
        kv_seq_len=kv_seq_len,
        qk_prescaled=qk_prescaled,
        disable_bounds_checks=disable_bounds_checks,
        skip_device_barrier=skip_device_barrier,
        zero_q_pad=zero_q_pad,
        block_q_override=block_q_override,
        gate=gate,
        v_max_bound=v_max_bound,
        v_ok=v_ok,
        precomputed_stats=precomputed_stats,
        precomputed_stats_already_uly_exchanged=(
            precomputed_stats_already_uly_exchanged
        ),
        use_megakernel=False,
        interpret=bool(interpret),
    )
