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
"""Two-hop ring attention for Wan2.2 self-attention on a 2x2 Ulysses-ring mesh.

One ``pallas_call`` computes both ring hops. The peer's K/V shards arrive by
remote DMA while the local hop computes, the ``(o, l)`` accumulators stay in
VMEM across both hops, and the output is normalized before it is written, so no
partial result goes through HBM.

The kernel uses a fixed softmax maximum, bounded from per-head norms. When a
head fails the bound, ``ring_attention_uly_split`` runs the online kernel of
``splash_uly_split`` once per hop and merges the partials instead.

Q, K and V are ``(U * H_u, S_local, D)``, as the Ulysses all-to-all leaves them.
"""

from __future__ import annotations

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
    vmem_footprint_bytes,
)
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    FIXED_M_RECENTER,
    FIXED_M_SAFE_BOUND,
    NT_DIM_NUMBERS,
    NUM_SUBLANES,
    BlockSizes,
    _exp2,
    _splash_vmem_limit_bytes,
)
from vllm_omni_torchtpu.kernels.megakernels.wan.splash_uly_split import (
    LSE_EPS,
    _max_score_elements,
    merge_partials,
    partial_to_lse,
    residual_attention_uly_split,
    uly_split_plan,
)

NUM_LANES = 128

# Largest |V| for which the fixed-m sum ``2^FIXED_M_RECENTER * S * |V|`` stays
# well below the float32 maximum.
V_MAX_BOUND = 256.0

# 8 x 2304 = 9 x 2048 = 18432: Wan2.2 720p (S_local = 18944) keeps the same
# main/tail split with one KV block less per shard, which saves one MXU pipeline
# fill and drain.
DEFAULT_BLOCK_KV = 2304


def fixed_m_operands(
    stats: jax.Array,
    *,
    head_dim: int,
    uly_size: int,
    kv_seq_len: int,
    ring_axis: str,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-head softmax bound over both ring shards, from per-shard statistics.

    Args:
        stats: ``(U * H_u, C)`` float32 after the Ulysses all-to-all. Columns:
            ``[:D]`` sum of the K rows, ``[D]`` max ``||q||^2``, ``[D + 1]`` max
            ``||k||^2``, ``[D + 2]`` max ``|v|``, all over valid rows only.

    Returns:
        ``(m_bound, head_ok, all_ok)``. ``q . k <= m_bound`` holds for this
        rank's valid Q rows (``< kv_seq_len``) and all valid K rows; Q padding
        rows (``>= kv_seq_len``) are not bounded. ``head_ok`` tells which local
        heads may use the bound. ``all_ok`` is the same on both ring ranks,
        because they must take the same branch.
    """
    st = stats.reshape(uly_size, -1, stats.shape[-1])
    k_mean = st[..., :head_dim].sum(axis=0) / float(kv_seq_len)
    qn_max = jnp.sqrt(st[..., head_dim].max(axis=0))
    k_sq_max = st[..., head_dim + 1].max(axis=0)
    v_abs_max = st[..., head_dim + 2].max(axis=0)

    # One exchange instead of three reductions.
    heads = qn_max.shape[0]
    packed = jnp.concatenate([k_mean.reshape(-1), qn_max, k_sq_max, v_abs_max])
    peer = lax.ppermute(packed, axis_name=ring_axis, perm=[(0, 1), (1, 0)])
    peer_k_mean = peer[: k_mean.size].reshape(k_mean.shape)
    peer_qn, peer_k_sq, peer_v_abs = peer[k_mean.size :].reshape(3, heads)

    k_mean_global = 0.5 * (k_mean + peer_k_mean)
    kn_mean = jnp.sqrt((k_mean_global**2).sum(axis=-1))
    kn_max = jnp.sqrt(jnp.maximum(k_sq_max, peer_k_sq))
    v_ok = jnp.maximum(v_abs_max, peer_v_abs) <= V_MAX_BOUND

    # q.k <= |q||k|, and the row maximum is at least the row mean, which is at
    # least -|q||mean(k)|. The gap between bound and maximum is at most the sum.
    m_bound = jnp.ceil(qn_max * kn_max)
    head_ok = (qn_max * (kn_max + kn_mean) <= FIXED_M_SAFE_BOUND) & v_ok
    qn_both = jnp.maximum(qn_max, peer_qn)
    all_ok = jnp.all((qn_both * (kn_max + kn_mean) <= FIXED_M_SAFE_BOUND) & v_ok)
    return m_bound, head_ok, all_ok


def _ring_barrier(ring_axis: str, peer: Any) -> None:
    """Barrier across ring=2 peers before/after DMA."""
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, device_id={ring_axis: peer})
    pl.semaphore_wait(barrier)


def _maybe_override_block_kv(
    bsizes: BlockSizes,
    full_tiles: int,
    tail_lens: tuple[int, ...],
    *,
    s_local: int,
    head_dim: int = 128,
    spec: TpuSpec | None = None,
) -> tuple[BlockSizes, int, tuple[int, ...]]:
    """Use ``DEFAULT_BLOCK_KV`` if it leaves the tails as they are.

    It must also need fewer blocks and fit VMEM on ``spec``.
    """
    if spec is None:
        spec = detect_spec()
    new_full = s_local // DEFAULT_BLOCK_KV
    hard_limit = spec.vmem_bytes - _VMEM_RESERVE_BYTES
    if (
        bsizes.block_q * (DEFAULT_BLOCK_KV + sum(tail_lens)) > _max_score_elements(spec)
        or vmem_footprint_bytes(
            bsizes.block_q, DEFAULT_BLOCK_KV, head_dim, DEFAULT_BLOCK_KV
        )
        > hard_limit
        or not 1 <= new_full < full_tiles
        or new_full * DEFAULT_BLOCK_KV != full_tiles * bsizes.block_kv
    ):
        return bsizes, full_tiles, tail_lens
    return BlockSizes(bsizes.block_q, DEFAULT_BLOCK_KV), new_full, tail_lens


def _accumulate_kv(
    q_buf: Any,
    k_buf: Any,
    v_buf: Any,
    o_sc: Any,
    l_sc: Any,
    m_fixed: Any,
    *,
    rows: int,
) -> None:
    """Add the first ``rows`` K/V rows of a VMEM block to ``(o, l)``."""
    q = q_buf[...]
    sk = pl.ds(0, rows)
    qk = lax.dot_general(
        k_buf[sk, :], q, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
    )
    s_curr = _exp2(qk - m_fixed)
    o_curr = lax.dot_general(
        v_buf[sk, :],
        s_curr.astype(q.dtype),
        (((0,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    l_sc[...] = l_sc[...] + s_curr.sum(axis=0, keepdims=True).astype(jnp.float32)
    o_sc[...] = o_sc[...] + o_curr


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


def _persistent_ring_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    m_bound: jax.Array,
    bsizes: BlockSizes,
    *,
    uly_size: int,
    full_tiles: int,
    tail_lens: tuple[int, ...],
    ring_axis: str,
    collective_id: int,
    interpret: Any,
) -> jax.Array:
    """Both ring hops in one ``pallas_call``, for heads that all use fixed-m."""
    total_q_heads, s_local, head_dim_qk = q.shape
    total_kv_heads, _, head_dim_v = v.shape
    num_q_heads = total_q_heads // uly_size
    num_kv_heads = total_kv_heads // uly_size
    q_heads_per_kv_head = num_q_heads // num_kv_heads
    bq, bkv = bsizes.block_q, bsizes.block_kv
    q_tiles = s_local // bq
    s_main = full_tiles * bkv
    tot_tail = sum(tail_lens)
    m_fixed_all = jnp.tile(m_bound, uly_size)[None]

    use_inline_tail, tail_copy_lens, rem_copy_len = _plan_inline_tail(
        s_local=s_local,
        s_main=s_main,
        bkv=bkv,
        tail_lens=tail_lens,
    )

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

    def _decode_step(step: Any) -> tuple[Any, Any]:
        kvh = lax.div(step, tiles_per_kvh)
        rem = lax.rem(step, tiles_per_kvh)
        uq = lax.div(rem, tiles_per_q_head_pair)
        rem2 = lax.rem(rem, tiles_per_q_head_pair)
        hq_local = lax.div(rem2, q_tiles)
        qi = lax.rem(rem2, q_tiles)
        h_q = (uq * num_kv_heads + kvh) * q_heads_per_kv_head + hq_local
        return h_q, qi

    def _kern(
        mk_ref: Any,
        q_hbm: Any,
        k_hbm: Any,
        v_hbm: Any,
        out_hbm: Any,
        k_rem_hbm: Any,
        v_rem_hbm: Any,
        q_vmem: Any,
        o_sc: Any,
        l_sc: Any,
        k_vmem: Any,
        v_vmem: Any,
        out_vmem: Any,
        sem_k: Any,
        sem_v: Any,
        sem_q: Any,
        sem_out: Any,
        send_k_sem: Any,
        recv_k_sem: Any,
        send_v_sem: Any,
        recv_v_sem: Any,
    ) -> None:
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

        def _wait_remote_uk(step_cur: Any, uk_w: int) -> None:
            for ci, (lo, _hi) in enumerate(head_chunks):

                @pl.when(step_cur == lo * tiles_per_kvh)
                def _wu(_ci: int = ci) -> None:
                    k_copies[_ci][uk_w].wait_recv()
                    v_copies[_ci][uk_w].wait_recv()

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
                _accumulate_kv(
                    q_buf,
                    k_vmem.at[cur],
                    v_vmem.at[cur],
                    o_sc,
                    l_sc,
                    m_fixed,
                    rows=bkv,
                )

            lax.fori_loop(0, total_kv_blocks, _unified_kv, None)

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

            if use_inline_tail:
                _wait_inline_tail_dma(k_hbm, v_hbm, kvh, tail0_slot)
                _accumulate_kv(
                    q_tile_ref,
                    k_vmem.at[tail0_slot],
                    v_vmem.at[tail0_slot],
                    o_sc,
                    l_sc,
                    m_fixed,
                    rows=tot_tail,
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

            if use_inline_tail:
                _wait_inline_tail_dma(k_rem_hbm, v_rem_hbm, kvh, tail1_slot)
                _accumulate_kv(
                    q_tile_ref,
                    k_vmem.at[tail1_slot],
                    v_vmem.at[tail1_slot],
                    o_sc,
                    l_sc,
                    m_fixed,
                    rows=tot_tail,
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
            ).astype(q.dtype)

            q_off_out = pl.multiple_of(qi * bq, bq)
            oc = pltpu.make_async_copy(
                out_vmem.at[cur_o],
                out_hbm.at[h_q, :, pl.ds(q_off_out, bq)],
                sem_out.at[cur_o],
            )
            oc.start()

        lax.fori_loop(0, total_q_tiles, lambda step, _: _run_step(step), None)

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

        # Ensure all outbound remote DMAs completed and sync with ring peer
        # before returning, so callers need not insert an intervening collective.
        for c_list in k_copies:
            for ck in c_list:
                ck.wait_send()
        for c_list in v_copies:
            for cv in c_list:
                cv.wait_send()
        _ring_barrier(ring_axis, ring_partner)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    peer_shape = (total_kv_heads, rem_copy_len)
    remote_sem = pltpu.SemaphoreType.DMA((n_chunks, uly_size))
    out, *_ = pl.pallas_call(
        _kern,
        out_shape=(
            jax.ShapeDtypeStruct((total_q_heads, head_dim_v, s_local), q.dtype),
            # HBM scratch for the K and V of the ring peer.
            jax.ShapeDtypeStruct((*peer_shape, head_dim_qk), k.dtype),
            jax.ShapeDtypeStruct((*peer_shape, head_dim_v), v.dtype),
        ),
        grid=(),
        in_specs=(pl.BlockSpec(memory_space=pltpu.SMEM), hbm, hbm, hbm),
        out_specs=(hbm, hbm, hbm),
        scratch_shapes=(
            pltpu.VMEM((2, bq, head_dim_qk), jnp.bfloat16),  # q_vmem
            pltpu.VMEM((head_dim_v, bq), jnp.float32),  # o_sc
            pltpu.VMEM((NUM_SUBLANES, bq), jnp.float32),  # l_sc
            pltpu.VMEM((2, bkv, head_dim_qk), jnp.bfloat16),  # k_vmem
            pltpu.VMEM((2, bkv, head_dim_v), jnp.bfloat16),  # v_vmem
            pltpu.VMEM((2, head_dim_v, bq), q.dtype),  # out_vmem
            *(pltpu.SemaphoreType.DMA((2,)),) * 4,  # sem_k, sem_v, sem_q, sem_out
            *(remote_sem,) * 4,  # send and receive, for K and for V
        ),
        compiler_params=pltpu.CompilerParams(
            flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
            vmem_limit_bytes=_splash_vmem_limit_bytes(),
            collective_id=collective_id,
            disable_bounds_checks=s_local % NUM_SUBLANES == 0,
            skip_device_barrier=True,
        ),
        interpret=interpret,
    )(m_fixed_all, q, k, v)
    return out


def ring_plan(
    s_local: int, kv_seq_len: int | None, uly_size: int, head_dim: int
) -> tuple[BlockSizes, int, tuple[int, ...]] | None:
    """``(block sizes, full KV blocks, tail rows)`` per shard, or None.

    None means ``ring_attention_uly_split`` does not support the shape.
    """
    plan = uly_split_plan(s_local, kv_seq_len, uly_size, head_dim)
    if plan is None:
        return None
    bsizes, full_tiles, tail_lens = _maybe_override_block_kv(
        *plan, s_local=s_local, head_dim=head_dim, spec=detect_spec()
    )
    s_main = full_tiles * bsizes.block_kv
    if (
        sum(tail_lens)
        and not _plan_inline_tail(
            s_local=s_local, s_main=s_main, bkv=bsizes.block_kv, tail_lens=tail_lens
        )[0]
    ):
        return None
    return bsizes, full_tiles, tail_lens


def ring_attention_uly_split(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    stats: jax.Array,
    *,
    uly_size: int,
    kv_seq_len: int | None = None,
    ring_axis: str = "ring",
    collective_id: int = 1,
    interpret: Any = False,
) -> jax.Array:
    """Self-attention over a ring of two. Call it inside ``shard_map``.

    Assumes MHA (``q.shape[0] == k.shape[0] == v.shape[0] == stats.shape[0]``).
    Because ``stats`` computes ``max ||q||^2`` over valid rows
    (``< kv_seq_len``) only, ``m_bound`` does not bound Q padding rows
    (``>= kv_seq_len``), and output rows past ``kv_seq_len`` are undefined
    (the caller drops padding rows after the reverse all-to-all).

    Args:
        q: ``(U * H_u, S_local, D)`` bf16, multiplied by ``scale * log2(e)``.
        k, v: ``(U * H_u, S_local, D)`` bf16.
        stats: ``(U * H_u, C)`` float32, see ``fixed_m_operands``.
        kv_seq_len: Valid K/V rows per ring shard. The rows after them, at the
            end of the last Ulysses shard, are padding. None means no padding.
        collective_id: Pallas collective ID for the ring barrier/DMA kernel
            (defaults to ``1`` so it does not collide with ``qkv_uly_split``'s
            default ``0``).

    Returns:
        ``(U * H_u, D, S_local)`` bf16, ready for the reverse all-to-all.
    """
    if lax.axis_size(ring_axis) != 2:
        raise ValueError(f"ring size must be 2, got {lax.axis_size(ring_axis)}")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"q, k, v must be 3D, got q={q.shape}, k={k.shape}, v={v.shape}"
        )
    total_heads, s_local, head_dim = q.shape
    if k.shape != q.shape or v.shape[:2] != q.shape[:2]:
        raise ValueError(
            f"ring_attention_uly_split requires MHA shapes matching q={q.shape}, "
            f"got k={k.shape}, v={v.shape}"
        )
    if total_heads <= 0 or total_heads % uly_size != 0:
        raise ValueError(
            f"total_heads={total_heads} must be a positive multiple of "
            f"uly_size={uly_size}"
        )
    if (
        stats.ndim != 2
        or stats.shape[0] != total_heads
        or stats.shape[1] < head_dim + 3
    ):
        raise ValueError(
            f"stats shape must be ({total_heads}, >={head_dim + 3}), got {stats.shape}"
        )
    plan = ring_plan(s_local, kv_seq_len, uly_size, head_dim)
    if plan is None:
        raise ValueError(
            f"unsupported shape: s_local={s_local}, kv_seq_len={kv_seq_len}, "
            f"uly_size={uly_size}, head_dim={head_dim}"
        )
    bsizes, full_tiles, tail_lens = plan
    m_bound, head_ok, all_ok = fixed_m_operands(
        stats,
        head_dim=head_dim,
        uly_size=uly_size,
        kv_seq_len=uly_size * s_local if kv_seq_len is None else kv_seq_len,
        ring_axis=ring_axis,
    )

    def _fixed(_: None) -> jax.Array:
        return _persistent_ring_attention(
            q,
            k,
            v,
            m_bound,
            bsizes,
            uly_size=uly_size,
            full_tiles=full_tiles,
            tail_lens=tail_lens,
            ring_axis=ring_axis,
            collective_id=collective_id,
            interpret=interpret,
        )

    def _per_hop(_: None) -> jax.Array:
        perm = [(0, 1), (1, 0)]
        k_peer = lax.ppermute(k, axis_name=ring_axis, perm=perm)
        v_peer = lax.ppermute(v, axis_name=ring_axis, perm=perm)
        mk = jnp.stack([m_bound, head_ok.astype(jnp.float32)])
        partials = [
            partial_to_lse(
                *residual_attention_uly_split(
                    q,
                    k_hop,
                    v_hop,
                    mk,
                    uly_size=uly_size,
                    kv_seq_len=kv_seq_len,
                    interpret=interpret,
                )
            )
            for k_hop, v_hop in ((k, v), (k_peer, v_peer))
        ]
        out, _ = merge_partials(*partials[0], *partials[1])
        return out.astype(q.dtype)

    return lax.cond(all_ok, _fixed, _per_hop, None)
