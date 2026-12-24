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
"""QKV projection of Wan2.2 self-attention, fused with the ops around it.

One kernel does, for one shard of tokens:

1. LayerNorm without affine weights, then the AdaLN scale and shift,
2. the QKV projection,
3. RMSNorm of Q and K over the full model width,
4. RoPE, and a scale on Q,
5. the Ulysses all-to-all between the two TensorCores of a chip,
6. the per-head statistics that ``ring_uly_split.fixed_m_operands`` reads.

The weights are loaded one half-projection at a time, and the tokens stream
through each of the six passes, so every weight is read from HBM once. Each pass
also normalizes and rotates what the previous pass projected. The half of the
heads that belongs to the other TensorCore is sent to it straight from VMEM.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

VMEM_LIMIT_BYTES = 56 * 1024 * 1024
BLOCK_ROWS = 256


def _vpu_row_sum(x_f32: jax.Array, rows: int, head_dim: int) -> jax.Array:
    """Sum along axis -1 on VPU/XLU and broadcast back to ``(rows, head_dim)``."""
    return jnp.broadcast_to(jnp.sum(x_f32, axis=-1, keepdims=True), (rows, head_dim))


def _broadcast_1_to_m(row_8_or_1: jax.Array, m_rows: int) -> jax.Array:
    """Broadcast an ``(8, D)`` or ``(1, D)`` vector slice to ``(m_rows, D)``."""
    return jnp.broadcast_to(row_8_or_1[0:1, :], (m_rows, row_8_or_1.shape[1]))


def _pad_heads_8(items: list[jax.Array], total_pad: int) -> jax.Array:
    """Pack up to 8 ``(1, 128)`` rows into a single ``(8, 128)`` vector slice."""
    padded = list(items)
    while len(padded) < total_pad:
        padded.append(jnp.zeros((1, 128), dtype=jnp.float32))
    return jnp.concatenate(padded, axis=0)


def _choose_bk_candidates(dim: int, candidates: tuple[int, ...]) -> int:
    for cand in candidates:
        if dim % cand == 0:
            return cand
    raise ValueError(f"d_model={dim} must be divisible by one of {candidates}")


@functools.partial(
    jax.jit,
    static_argnames=(
        "seq_local",
        "kv_seq_len",
        "d_model",
        "head_dim",
        "uly_axis_name",
        "eps_norm1",
        "eps_qk",
        "q_scale",
        "weights_kn",
        "collective_id",
    ),
)
def _run_qkv_kernel(
    x: jax.Array,
    one_plus_sc: jax.Array,
    sh_8: jax.Array,
    w_qkv: jax.Array,
    b_4d: jax.Array,
    wq_p_arr: jax.Array,
    wk_p_arr: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    *,
    seq_local: int,
    kv_seq_len: int,
    d_model: int,
    head_dim: int,
    uly_axis_name: str,
    eps_norm1: float,
    eps_qk: float,
    q_scale: float,
    weights_kn: bool,
    collective_id: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    heads = d_model // head_dim
    h_part = heads // 2
    n_part = h_part * head_dim
    h_part_pad = ((h_part + 7) // 8) * 8
    bm = BLOCK_ROWS
    n_m = seq_local // bm

    bk_p0 = _choose_bk_candidates(d_model, (2560, 1280, 1024, 512, 256, 128))
    n_k_p0 = d_model // bk_p0
    bk_step = _choose_bk_candidates(d_model, (5120, 2560, 1280, 1024, 512, 256, 128))
    n_k = d_model // bk_step

    # The projection advances 256 columns, two heads, at a time, and so does the
    # normalization and RoPE of the previous projection next to it.
    sub_n = 256
    h_grp = 2
    ep_rows = 64
    ln_rows = 32

    inv_d = 1.0 / float(d_model)
    n_stats_cols = 2 * head_dim
    heads_per_sub = sub_n // head_dim
    n_sn = n_part // sub_n
    n_chunks_d = d_model // head_dim

    def kernel(
        x_hbm: Any,
        sc_hbm: Any,
        sh_hbm: Any,
        w_hbm: Any,
        b_hbm: Any,
        wq_hbm: Any,
        wk_hbm: Any,
        cos_hbm: Any,
        sin_hbm: Any,
        q_out_hbm: Any,
        k_out_hbm: Any,
        v_out_hbm: Any,
        stats_out_hbm: Any,
        x_norm_hbm: Any,
        raw_a_hbm: Any,
        raw_b_hbm: Any,
        raw_c_hbm: Any,
        ss_q_hbm: Any,
        inv_q_hbm: Any,
        ss_k_hbm: Any,
        inv_k_hbm: Any,
        sem_loc: Any,
        sem_rsend: Any,
        sem_rrecv: Any,
        sem_exit: Any,
    ) -> None:
        my_part = lax.axis_index(uly_axis_name)
        half0_part = 1 - my_part
        bsem = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(bsem, 1, device_id={uly_axis_name: half0_part})
        pl.semaphore_wait(bsem, 1)

        # Rows of this shard that are not padding.
        vlen = jnp.clip(kv_seq_len - my_part * seq_local, 0, seq_local)

        def _body(
            w_vmem: Any,
            sc_v: Any,
            sh_v: Any,
            b_v: Any,
            wq_p0: Any,
            wq_p1: Any,
            wk_p0: Any,
            wk_p1: Any,
            stage_peer: Any,
            stage_peer_v: Any,
            stats_vmem: Any,
        ) -> None:
            init_copies = (
                (sc_hbm, sc_v, 0),
                (sh_hbm, sh_v, 1),
                (b_hbm, b_v, 2),
                (wq_hbm.at[half0_part], wq_p0, 4),
                (wq_hbm.at[my_part], wq_p1, 5),
                (wk_hbm.at[half0_part], wk_p0, 6),
                (wk_hbm.at[my_part], wk_p1, 7),
            )
            for rs, rd, si in init_copies:
                pltpu.make_async_copy(rs, rd, sem_loc.at[si]).start()
            for rs, rd, si in init_copies:
                pltpu.make_async_copy(rs, rd, sem_loc.at[si]).wait()

            stats_vmem[0] = jnp.zeros((h_part_pad, n_stats_cols), dtype=jnp.float32)
            stats_vmem[1] = jnp.zeros((h_part_pad, n_stats_cols), dtype=jnp.float32)

            def _w_slice(proj_idx: int, part_idx: int | jax.Array) -> Any:
                n_off = pl.multiple_of(proj_idx * d_model + part_idx * n_part, n_part)
                return (
                    w_hbm.at[:, pl.ds(n_off, n_part)]
                    if weights_kn
                    else w_hbm.at[pl.ds(n_off, n_part), :]
                )

            def _load_w(proj_idx: int, part_idx: int | jax.Array) -> None:
                cp = pltpu.make_async_copy(
                    _w_slice(proj_idx, part_idx), w_vmem, sem_loc.at[0]
                )
                cp.start()
                cp.wait()

            def _run_stage(
                fn: Any,
                in_specs: list[pl.BlockSpec],
                out_specs: list[pl.BlockSpec],
                *refs: Any,
            ) -> None:
                pltpu.emit_pipeline(
                    fn,
                    grid=(n_m,),
                    in_specs=in_specs,
                    out_specs=out_specs,
                    _explicit_indices=True,
                )(*refs)

            def _dot_sub(a_blk: jax.Array, k_sl: slice, sn: int) -> jax.Array:
                if weights_kn:
                    return lax.dot(
                        a_blk,
                        w_vmem[k_sl, sn : sn + sub_n],
                        preferred_element_type=jnp.float32,
                    )
                return lax.dot_general(
                    a_blk,
                    w_vmem[sn : sn + sub_n, k_sl],
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

            def _accum_tile(
                xn_src: Any,
                sn: int,
                k_splits: int = n_k,
            ) -> jax.Array:
                k_len = d_model // k_splits
                acc = _dot_sub(xn_src[:, 0:k_len], slice(0, k_len), sn)
                for ki in range(1, k_splits):
                    k_sl = slice(ki * k_len, (ki + 1) * k_len)
                    acc = acc + _dot_sub(xn_src[:, k_sl], k_sl, sn)
                return acc

            def _start_d2d(
                src_buf: Any,
                proj_sem_id: int,
                slot: int | jax.Array,
                mi: jax.Array,
                out_hbm: Any,
            ) -> None:
                m_off = pl.multiple_of(mi * bm, bm)
                pltpu.make_async_remote_copy(
                    src_buf.at[slot],
                    out_hbm.at[0, my_part, :, pl.ds(m_off, bm), :],
                    sem_rsend.at[proj_sem_id, slot],
                    sem_rrecv.at[proj_sem_id, slot],
                    device_id={uly_axis_name: half0_part},
                ).start()

            def _wait_d2d_send(
                src_buf: Any, proj_sem_id: int, slot: int, out_hbm: Any
            ) -> None:
                pltpu.make_async_remote_copy(
                    src_buf.at[slot],
                    out_hbm.at[0, my_part, :, pl.ds(0, bm), :],
                    sem_rsend.at[proj_sem_id, slot],
                    sem_rrecv.at[proj_sem_id, slot],
                    device_id={uly_axis_name: half0_part},
                ).wait_send()

            def _tile_mask_rows(mi: jax.Array, m_base: int, n_rows: int) -> jax.Array:
                row_2d = (
                    pl.multiple_of(mi * bm, bm)
                    + m_base
                    + lax.broadcasted_iota(jnp.int32, (n_rows, head_dim), 0)
                )
                return row_2d < vlen

            def _bias_row(proj_idx: int, part_idx: int | jax.Array) -> jax.Array:
                return jnp.where(part_idx == 0, b_v[proj_idx, 0], b_v[proj_idx, 1])

            def _flush_stats_arr(
                half_slot: int,
                g0: int,
                col_idx: int,
                grp_sq: jax.Array,
                grp_k: jax.Array | None = None,
            ) -> None:
                iota_col = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
                col_mask = iota_col == col_idx
                if grp_k is not None:
                    stats_vmem[half_slot, g0 : g0 + 8, :128] = (
                        stats_vmem[half_slot, g0 : g0 + 8, :128] + grp_k
                    )
                cur_right = stats_vmem[half_slot, g0 : g0 + 8, 128:256]
                stats_vmem[half_slot, g0 : g0 + 8, 128:256] = jnp.where(
                    col_mask, jnp.maximum(cur_right, grp_sq), cur_right
                )

            def _flush_stats_grp(
                half_slot: int,
                g0: int,
                col_idx: int,
                sqs_g: list[jax.Array],
                sums_g: list[jax.Array] | None = None,
            ) -> None:
                grp_sq = _pad_heads_8(sqs_g, 8)
                grp_k = _pad_heads_8(sums_g, 8) if sums_g is not None else None
                _flush_stats_arr(half_slot, g0, col_idx, grp_sq, grp_k)

            def _flush_vmax_grp(
                half_slot: int, g0: int, cols_g: list[jax.Array]
            ) -> None:
                grp_cm = _pad_heads_8([c.astype(jnp.float32) for c in cols_g], 8)
                grp_max = jnp.broadcast_to(
                    jnp.max(grp_cm, axis=1, keepdims=True), (8, head_dim)
                )
                _flush_stats_arr(half_slot, g0, 2, grp_max)

            def _v_absmax_pair(mi: jax.Array, val_bf: jax.Array) -> list[jax.Array]:
                # Chunk row mask + defer sublane max reduction to (8, head_dim).
                chk_rows = 64
                accs = [
                    jnp.zeros((8, head_dim), dtype=jnp.float32)
                    for _ in range(heads_per_sub)
                ]
                for er in range(0, bm, chk_rows):
                    ms_er = _tile_mask_rows(mi, er, chk_rows)
                    for hi in range(heads_per_sub):
                        vh_e = val_bf[
                            er : er + chk_rows,
                            hi * head_dim : (hi + 1) * head_dim,
                        ]
                        masked_abs = jnp.where(
                            ms_er, jnp.abs(vh_e.astype(jnp.float32)), 0.0
                        )
                        r_max = jnp.max(
                            masked_abs.reshape(chk_rows // 8, 8, head_dim),
                            axis=0,
                        )
                        accs[hi] = jnp.maximum(accs[hi], r_max)
                return [jnp.max(a, axis=0, keepdims=True) for a in accs]

            _sin_sign_1d = jnp.where(
                (jnp.arange(head_dim, dtype=jnp.int32)[None, :] & 1) == 0,
                -1.0,
                1.0,
            ).astype(jnp.float32)
            sin_sign_ep = jnp.broadcast_to(_sin_sign_1d, (ep_rows, head_dim))
            swap_idx_ep = (
                lax.broadcasted_iota(jnp.int32, (h_grp * ep_rows, head_dim), 1) ^ 1
            )

            def _rope_norm_group_one_side(
                pair: int,
                src_ref: Any,
                inv_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                wp_arr: Any,
                mi: jax.Array,
                scv: float,
                isk_flag: bool,
                out_ref: Any,
            ) -> tuple[list[jax.Array], list[jax.Array]]:
                h0 = pair * h_grp
                sqs_acc = [
                    jnp.zeros((8, head_dim), dtype=jnp.float32) for _ in range(h_grp)
                ]
                sums_acc = (
                    [jnp.zeros((1, head_dim), dtype=jnp.float32) for _ in range(h_grp)]
                    if isk_flag
                    else []
                )

                for er in range(0, bm, ep_rows):
                    r_sl = slice(er, er + ep_rows)
                    inv_e = inv_ref[r_sl, :]
                    cos_e = cos_ref[r_sl, :].astype(jnp.float32)
                    sin_e = sin_ref[r_sl, :].astype(jnp.float32)
                    sin_signed_e = sin_e * sin_sign_ep
                    mask_e = _tile_mask_rows(mi, er, ep_rows)
                    inv_g = jnp.concatenate([inv_e] * h_grp, axis=0)
                    cos_g = jnp.concatenate([cos_e] * h_grp, axis=0)
                    sin_sg = jnp.concatenate([sin_signed_e] * h_grp, axis=0)
                    mask_g = jnp.concatenate([mask_e] * h_grp, axis=0)
                    xs = []
                    ws = []
                    for i in range(h_grp):
                        col_sl = slice((h0 + i) * head_dim, (h0 + i + 1) * head_dim)
                        xs.append(src_ref[r_sl, col_sl].astype(jnp.float32))
                        ws.append(
                            _broadcast_1_to_m(
                                wp_arr[0:1, col_sl].astype(jnp.float32),
                                ep_rows,
                            )
                        )
                    x_raw = jnp.concatenate(xs, axis=0)
                    w_raw = jnp.concatenate(ws, axis=0)

                    xn = ((x_raw * inv_g) * w_raw).astype(jnp.bfloat16)
                    xn_f32 = xn.astype(jnp.float32)
                    rot_u = jnp.take_along_axis(xn_f32, swap_idx_ep, axis=1)
                    of32 = xn_f32 * cos_g + rot_u * sin_sg
                    if scv != 1.0:
                        of32 = of32 * scv
                    obf = of32.astype(jnp.bfloat16)
                    xm = jnp.where(mask_g, obf.astype(jnp.float32), 0.0)
                    sq_g = _vpu_row_sum(xm * xm, h_grp * ep_rows, head_dim)
                    for i in range(h_grp):
                        r0, r1 = i * ep_rows, (i + 1) * ep_rows
                        out_ref[h0 + i, r_sl, :] = obf[r0:r1, :]
                        r_max = jnp.max(
                            sq_g[r0:r1, :].reshape(ep_rows // 8, 8, head_dim),
                            axis=0,
                        )
                        sqs_acc[i] = jnp.maximum(sqs_acc[i], r_max)
                        if isk_flag:
                            sums_acc[i] = sums_acc[i] + jnp.sum(
                                xm[r0:r1, :], axis=0, keepdims=True
                            )
                sqs_acc = [jnp.max(s, axis=0, keepdims=True) for s in sqs_acc]
                return sqs_acc, sums_acc

            # ---- PASS 0: LN1+AdaLN1 + Q0 (raw_a_hbm, ss_q_hbm) ----
            _load_w(0, half0_part)

            def _p0(
                step: Any,
                x_ref: Any,
                xn_out_ref: Any,
                q_pr_ref: Any,
                ss_q_ref: Any,
            ) -> None:
                del step
                b_p = _bias_row(0, half0_part)
                for lr in range(0, bm, ln_rows):
                    r0, r1 = lr, lr + ln_rows
                    s_acc = jnp.zeros((ln_rows, head_dim), dtype=jnp.float32)
                    sq_acc = jnp.zeros((ln_rows, head_dim), dtype=jnp.float32)
                    for ci in range(n_chunks_d):
                        c0, c1 = ci * head_dim, (ci + 1) * head_dim
                        xc = x_ref[r0:r1, c0:c1].astype(jnp.float32)
                        s_acc = s_acc + xc
                        sq_acc = sq_acc + xc * xc
                    mean = _vpu_row_sum(s_acc, ln_rows, head_dim) * inv_d
                    msq = _vpu_row_sum(sq_acc, ln_rows, head_dim) * inv_d
                    inv_std = lax.rsqrt(jnp.maximum(msq - mean * mean, 0.0) + eps_norm1)
                    for ci in range(n_chunks_d):
                        c0, c1 = ci * head_dim, (ci + 1) * head_dim
                        xc = x_ref[r0:r1, c0:c1].astype(jnp.float32)
                        yn = ((xc - mean) * inv_std).astype(jnp.bfloat16)
                        sc_b = jnp.broadcast_to(sc_v[0:1, c0:c1], (ln_rows, head_dim))
                        sh_b = jnp.broadcast_to(sh_v[0:1, c0:c1], (ln_rows, head_dim))
                        xn_out_ref[r0:r1, c0:c1] = yn * sc_b + sh_b

                sq = jnp.zeros((bm, head_dim), dtype=jnp.float32)
                for sn in range(0, n_part, sub_n):
                    acc = _accum_tile(xn_out_ref, sn, k_splits=n_k_p0)
                    val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                        b_p[0:1, sn : sn + sub_n], (bm, sub_n)
                    )
                    q_pr_ref[:, sn : sn + sub_n] = val_bf
                    for hi in range(heads_per_sub):
                        v32 = val_bf[:, hi * head_dim : (hi + 1) * head_dim].astype(
                            jnp.float32
                        )
                        sq = sq + v32 * v32
                ss_q_ref[:, :] = sq

            _run_stage(
                _p0,
                [pl.BlockSpec((bm, d_model), lambda mi: (mi, 0))],
                [
                    pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                x_hbm,
                x_norm_hbm,
                raw_a_hbm,
                ss_q_hbm,
            )

            # ---- PASS 1: Q1 (raw_b_hbm) + inv_rms_q (inv_q_hbm) ----
            _load_w(0, my_part)

            def _p1(
                step: Any,
                xn_ref: Any,
                ss_q_ref: Any,
                q_own_ref: Any,
                inv_q_ref: Any,
            ) -> None:
                del step
                b_o = _bias_row(0, my_part)
                sq = ss_q_ref[:, :]
                for sn in range(0, n_part, sub_n):
                    acc = _accum_tile(xn_ref, sn)
                    val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                        b_o[0:1, sn : sn + sub_n], (bm, sub_n)
                    )
                    q_own_ref[:, sn : sn + sub_n] = val_bf
                    for hi in range(heads_per_sub):
                        v32 = val_bf[:, hi * head_dim : (hi + 1) * head_dim].astype(
                            jnp.float32
                        )
                        sq = sq + v32 * v32
                inv_q_ref[:, :] = lax.rsqrt(
                    _vpu_row_sum(sq, bm, head_dim) * inv_d + eps_qk
                )

            _run_stage(
                _p1,
                [
                    pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                [
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                x_norm_hbm,
                ss_q_hbm,
                raw_b_hbm,
                inv_q_hbm,
            )

            # ---- PASS 2: K0 (raw_c_hbm, ss_k_hbm) + Q_peer norm/RoPE/D2D ----
            _load_w(1, half0_part)

            def _p2(
                step: Any,
                xn_ref: Any,
                q_pr_ref: Any,
                inv_q_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                k_pr_out_ref: Any,
                ss_k_ref: Any,
            ) -> None:
                mi = step.index[0]
                slot = mi & 1
                lax.cond(
                    mi >= 2,
                    lambda: _wait_d2d_send(stage_peer, 1, slot, q_out_hbm),
                    lambda: None,
                )
                b_p = _bias_row(1, half0_part)
                sq_k = jnp.zeros((bm, head_dim), dtype=jnp.float32)
                p_sqs_g: list[jax.Array] = []
                g0_q = 0
                for step_i in range(n_sn):
                    sn = step_i * sub_n
                    acc = _accum_tile(xn_ref, sn)
                    val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                        b_p[0:1, sn : sn + sub_n], (bm, sub_n)
                    )
                    k_pr_out_ref[:, sn : sn + sub_n] = val_bf
                    for hi in range(heads_per_sub):
                        v32 = val_bf[:, hi * head_dim : (hi + 1) * head_dim].astype(
                            jnp.float32
                        )
                        sq_k = sq_k + v32 * v32
                    psq, _ = _rope_norm_group_one_side(
                        step_i,
                        q_pr_ref,
                        inv_q_ref,
                        cos_ref,
                        sin_ref,
                        wq_p0,
                        mi,
                        q_scale,
                        False,
                        stage_peer.at[slot],
                    )
                    p_sqs_g.extend(psq)
                    if len(p_sqs_g) == 8 or step_i == n_sn - 1:
                        _flush_stats_grp(0, g0_q, 0, p_sqs_g)
                        g0_q += len(p_sqs_g)
                        p_sqs_g.clear()
                ss_k_ref[:, :] = sq_k
                _start_d2d(stage_peer, 1, slot, mi, q_out_hbm)

            p2_in_specs = [
                pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
            ]
            p2_out_base = [
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
            ]
            _run_stage(
                lambda step, xn, qp, iq, cr, sr, kpo, ssk: _p2(
                    step, xn, qp, iq, cr, sr, kpo, ssk
                ),
                p2_in_specs,
                p2_out_base,
                x_norm_hbm,
                raw_a_hbm,
                inv_q_hbm,
                cos_hbm,
                sin_hbm,
                raw_c_hbm,
                ss_k_hbm,
            )

            # ---- PASS 3: K1 (raw_a_hbm, inv_k_hbm) + Q_own norm/RoPE ----
            _load_w(1, my_part)

            def _p3(
                step: Any,
                xn_ref: Any,
                q_own_ref: Any,
                ss_k_ref: Any,
                inv_q_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                k_own_out_ref: Any,
                inv_k_ref: Any,
                q_own_out_ref: Any,
            ) -> None:
                mi = step.index[0]
                b_o = _bias_row(1, my_part)
                sq = ss_k_ref[:, :]
                o_sqs_g: list[jax.Array] = []
                g0_q = 0
                for step_i in range(n_sn):
                    sn = step_i * sub_n
                    acc = _accum_tile(xn_ref, sn)
                    val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                        b_o[0:1, sn : sn + sub_n], (bm, sub_n)
                    )
                    k_own_out_ref[:, sn : sn + sub_n] = val_bf
                    for hi in range(heads_per_sub):
                        v32 = val_bf[:, hi * head_dim : (hi + 1) * head_dim].astype(
                            jnp.float32
                        )
                        sq = sq + v32 * v32
                    osq, _ = _rope_norm_group_one_side(
                        step_i,
                        q_own_ref,
                        inv_q_ref,
                        cos_ref,
                        sin_ref,
                        wq_p1,
                        mi,
                        q_scale,
                        False,
                        q_own_out_ref,
                    )
                    o_sqs_g.extend(osq)
                    if len(o_sqs_g) == 8 or step_i == n_sn - 1:
                        _flush_stats_grp(1, g0_q, 0, o_sqs_g)
                        g0_q += len(o_sqs_g)
                        o_sqs_g.clear()
                inv_k_ref[:, :] = lax.rsqrt(
                    _vpu_row_sum(sq, bm, head_dim) * inv_d + eps_qk
                )

            _run_stage(
                _p3,
                [
                    pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                [
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0)),
                ],
                x_norm_hbm,
                raw_b_hbm,
                ss_k_hbm,
                inv_q_hbm,
                cos_hbm,
                sin_hbm,
                raw_a_hbm,
                inv_k_hbm,
                q_out_hbm.at[0, my_part],
            )
            for slot in range(min(2, n_m)):
                _wait_d2d_send(stage_peer, 1, slot, q_out_hbm)

            # ---- PASS 4: V0 (stage_peer_v/D2D, V0_max) + K_peer norm/RoPE ----
            _load_w(2, half0_part)

            def _wait_kv_d2d_sends(slot: int | jax.Array) -> None:
                _wait_d2d_send(stage_peer, 2, slot, k_out_hbm)
                _wait_d2d_send(stage_peer_v, 0, slot, v_out_hbm)

            def _p4(
                step: Any,
                xn_ref: Any,
                k_pr_ref: Any,
                inv_k_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
            ) -> None:
                mi = step.index[0]
                slot = mi & 1
                lax.cond(
                    mi >= 2,
                    lambda: _wait_kv_d2d_sends(slot),
                    lambda: None,
                )
                b_v0 = _bias_row(2, half0_part)
                v_maxs_g: list[jax.Array] = []
                g0_v = 0
                p_sqs_g: list[jax.Array] = []
                p_sums_g: list[jax.Array] = []
                g0_k = 0
                for step_i in range(n_sn):
                    sn = step_i * sub_n
                    hb = sn // head_dim
                    acc = _accum_tile(xn_ref, sn)
                    val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                        b_v0[0:1, sn : sn + sub_n], (bm, sub_n)
                    )
                    for hi in range(heads_per_sub):
                        vh = val_bf[:, hi * head_dim : (hi + 1) * head_dim]
                        stage_peer_v[slot, hb + hi, :, :] = vh
                    v_maxs_g.extend(_v_absmax_pair(mi, val_bf))
                    if len(v_maxs_g) == 8 or step_i == n_sn - 1:
                        _flush_vmax_grp(0, g0_v, v_maxs_g)
                        g0_v += len(v_maxs_g)
                        v_maxs_g.clear()
                    psq, psm = _rope_norm_group_one_side(
                        step_i,
                        k_pr_ref,
                        inv_k_ref,
                        cos_ref,
                        sin_ref,
                        wk_p0,
                        mi,
                        1.0,
                        True,
                        stage_peer.at[slot],
                    )
                    p_sqs_g.extend(psq)
                    p_sums_g.extend(psm)
                    if len(p_sqs_g) == 8 or step_i == n_sn - 1:
                        _flush_stats_grp(0, g0_k, 1, p_sqs_g, p_sums_g)
                        g0_k += len(p_sqs_g)
                        p_sqs_g.clear()
                        p_sums_g.clear()
                _start_d2d(stage_peer, 2, slot, mi, k_out_hbm)
                _start_d2d(stage_peer_v, 0, slot, mi, v_out_hbm)

            p4_in_specs = [
                pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
            ]
            _run_stage(
                lambda step, xn, kp, ik, cr, sr: _p4(step, xn, kp, ik, cr, sr),
                p4_in_specs,
                [],
                x_norm_hbm,
                raw_c_hbm,
                inv_k_hbm,
                cos_hbm,
                sin_hbm,
            )

            # ---- PASS 5: V1 (own, V1_max) + K_own norm/RoPE ----
            _load_w(2, my_part)

            def _p5(
                step: Any,
                xn_ref: Any,
                k_own_ref: Any,
                inv_k_ref: Any,
                cos_ref: Any,
                sin_ref: Any,
                k_out_ref: Any,
                v_out_ref: Any,
            ) -> None:
                mi = step.index[0]
                b_o = _bias_row(2, my_part)
                v_maxs_g: list[jax.Array] = []
                g0_v = 0
                o_sqs_g: list[jax.Array] = []
                o_sums_g: list[jax.Array] = []
                g0_k = 0
                for step_i in range(n_sn):
                    sn = step_i * sub_n
                    hb = sn // head_dim
                    acc = _accum_tile(xn_ref, sn)
                    val_bf = acc.astype(jnp.bfloat16) + jnp.broadcast_to(
                        b_o[0:1, sn : sn + sub_n], (bm, sub_n)
                    )
                    for hi in range(heads_per_sub):
                        vh = val_bf[:, hi * head_dim : (hi + 1) * head_dim]
                        v_out_ref[hb + hi, :, :] = vh
                    v_maxs_g.extend(_v_absmax_pair(mi, val_bf))
                    if len(v_maxs_g) == 8 or step_i == n_sn - 1:
                        _flush_vmax_grp(1, g0_v, v_maxs_g)
                        g0_v += len(v_maxs_g)
                        v_maxs_g.clear()
                    osq, osm = _rope_norm_group_one_side(
                        step_i,
                        k_own_ref,
                        inv_k_ref,
                        cos_ref,
                        sin_ref,
                        wk_p1,
                        mi,
                        1.0,
                        True,
                        k_out_ref,
                    )
                    o_sqs_g.extend(osq)
                    o_sums_g.extend(osm)
                    if len(o_sqs_g) == 8 or step_i == n_sn - 1:
                        _flush_stats_grp(1, g0_k, 1, o_sqs_g, o_sums_g)
                        g0_k += len(o_sqs_g)
                        o_sqs_g.clear()
                        o_sums_g.clear()

            _run_stage(
                _p5,
                [
                    pl.BlockSpec((bm, d_model), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, n_part), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                    pl.BlockSpec((bm, head_dim), lambda mi: (mi, 0)),
                ],
                [
                    pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0)),
                    pl.BlockSpec((h_part, bm, head_dim), lambda mi: (0, mi, 0)),
                ],
                x_norm_hbm,
                raw_a_hbm,
                inv_k_hbm,
                cos_hbm,
                sin_hbm,
                k_out_hbm.at[0, my_part],
                v_out_hbm.at[0, my_part],
            )

            cp_sr = pltpu.make_async_remote_copy(
                stats_vmem.at[0],
                stats_out_hbm.at[0, my_part],
                sem_rsend.at[3, 0],
                sem_rrecv.at[3, 0],
                device_id={uly_axis_name: half0_part},
            )
            cp_sl = pltpu.make_async_copy(
                stats_vmem.at[1],
                stats_out_hbm.at[0, my_part],
                sem_loc.at[0],
            )
            cp_sr.start()
            cp_sl.start()
            for slot in range(min(2, n_m)):
                _wait_kv_d2d_sends(slot)
            cp_sl.wait()
            cp_sr.wait_send()
            cp_sr.wait_recv()

            def _wr_pair(p_i: Any, _: Any) -> None:
                del p_i
                for sid, sbuf, oh in (
                    (0, stage_peer_v, v_out_hbm),
                    (1, stage_peer, q_out_hbm),
                    (2, stage_peer, k_out_hbm),
                ):
                    for slot in range(2):
                        pltpu.make_async_remote_copy(
                            sbuf.at[slot],
                            oh.at[0, my_part, :, pl.ds(0, bm), :],
                            sem_rsend.at[sid, slot],
                            sem_rrecv.at[sid, slot],
                            device_id={uly_axis_name: half0_part},
                        ).wait_recv()
                return None

            if n_m >= 2:
                lax.fori_loop(0, n_m // 2, _wr_pair, None)
            if n_m % 2 == 1:
                for sid, sbuf, oh in (
                    (0, stage_peer_v, v_out_hbm),
                    (1, stage_peer, q_out_hbm),
                    (2, stage_peer, k_out_hbm),
                ):
                    pltpu.make_async_remote_copy(
                        sbuf.at[0],
                        oh.at[0, my_part, :, pl.ds(0, bm), :],
                        sem_rsend.at[sid, 0],
                        sem_rrecv.at[sid, 0],
                        device_id={uly_axis_name: half0_part},
                    ).wait_recv()

        w_vmem_shape = (d_model, n_part) if weights_kn else (n_part, d_model)
        stage_shape = (2, h_part, bm, head_dim)
        pl.run_scoped(
            _body,
            pltpu.VMEM(w_vmem_shape, jnp.bfloat16),
            pltpu.VMEM((8, d_model), jnp.bfloat16),
            pltpu.VMEM((8, d_model), jnp.bfloat16),
            pltpu.VMEM((3, 2, 8, n_part), jnp.bfloat16),
            pltpu.VMEM((8, n_part), jnp.bfloat16),
            pltpu.VMEM((8, n_part), jnp.bfloat16),
            pltpu.VMEM((8, n_part), jnp.bfloat16),
            pltpu.VMEM((8, n_part), jnp.bfloat16),
            pltpu.VMEM(stage_shape, jnp.bfloat16),
            pltpu.VMEM(stage_shape, jnp.bfloat16),
            pltpu.VMEM((2, h_part_pad, n_stats_cols), jnp.float32),
        )
        pl.semaphore_signal(sem_exit, 1, device_id={uly_axis_name: half0_part})
        pl.semaphore_wait(sem_exit, 1)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    out_qkv_shape = jax.ShapeDtypeStruct(
        (1, 2, h_part, seq_local, head_dim), jnp.bfloat16
    )
    out_st_shape = jax.ShapeDtypeStruct((1, 2, h_part_pad, n_stats_cols), jnp.float32)
    # LP scheduler disabled cleanly via empty flags on TPU hardware compilation.
    compiler_params = pltpu.CompilerParams(
        collective_id=collective_id,
        vmem_limit_bytes=VMEM_LIMIT_BYTES,
        disable_bounds_checks=True,
        skip_device_barrier=True,
        flags={},
    )
    q_u, k_u, v_u, st_u, *_ = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[hbm] * 9,
            out_specs=[hbm] * 12,
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((8,)),
                pltpu.SemaphoreType.DMA((4, 2)),
                pltpu.SemaphoreType.DMA((4, 2)),
                pltpu.SemaphoreType.REGULAR,
            ],
        ),
        out_shape=(
            out_qkv_shape,
            out_qkv_shape,
            out_qkv_shape,
            out_st_shape,
            jax.ShapeDtypeStruct((seq_local, d_model), jnp.bfloat16),
            jax.ShapeDtypeStruct((seq_local, n_part), jnp.bfloat16),
            jax.ShapeDtypeStruct((seq_local, n_part), jnp.bfloat16),
            jax.ShapeDtypeStruct((seq_local, n_part), jnp.bfloat16),
            jax.ShapeDtypeStruct((seq_local, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((seq_local, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((seq_local, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((seq_local, head_dim), jnp.float32),
        ),
        compiler_params=compiler_params,
    )(
        x,
        one_plus_sc,
        sh_8,
        w_qkv,
        b_4d,
        wq_p_arr,
        wk_p_arr,
        cos,
        sin,
    )
    shape = (heads, seq_local, head_dim)
    st_out = st_u[:, :, :h_part, :].reshape(heads, n_stats_cols)
    return q_u.reshape(shape), k_u.reshape(shape), v_u.reshape(shape), st_out


def qkv_norm_rope_uly_split(
    x: jax.Array,
    scale_msa: jax.Array,
    shift_msa: jax.Array,
    w_qkv: jax.Array,
    b_qkv: jax.Array,
    wq_norm: jax.Array,
    wk_norm: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    *,
    kv_seq_len: int | None = None,
    eps_norm1: float,
    eps_qk: float,
    q_scale: float,
    weights_kn: bool,
    head_dim: int = 128,
    uly_axis: str = "uly",
    collective_id: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Project ``x`` to Q, K and V and exchange them. Call inside ``shard_map``.

    ``uly_axis`` must have size 2 and connect the TensorCores of one chip.

    Args:
        x: ``(S_local, H * D)`` bf16 tokens.
        scale_msa, shift_msa: ``(H * D,)`` bf16 AdaLN parameters.
        w_qkv: bf16 weight, ``(H * D, 3 * H * D)`` if ``weights_kn``, else its
            transpose.
        b_qkv: ``(3 * H * D,)`` bf16.
        wq_norm, wk_norm: ``(H * D,)`` RMSNorm weights.
        cos, sin: ``(S_local, D)`` RoPE tables with every value repeated twice.
        kv_seq_len: Valid rows in the two Ulysses shards together. The rows after
            them are padding and do not count in the statistics. None means no
            padding.
        q_scale: Factor on Q, ``softmax_scale * log2(e)`` for
            ``ring_attention_uly_split``.

    Returns:
        ``(q, k, v, stats)``: three ``(U * H_u, S_local, D)`` bf16 arrays and
        ``(U * H_u, 2 * D)`` float32.
    """
    seq_local, d_model = x.shape
    if lax.axis_size(uly_axis) != 2:
        raise ValueError(f"Ulysses size must be 2, got {lax.axis_size(uly_axis)}")
    if head_dim != 128 or d_model % (2 * head_dim) != 0:
        raise ValueError(f"unsupported head_dim={head_dim} for d_model={d_model}")
    if seq_local % BLOCK_ROWS != 0:
        raise ValueError(f"{seq_local} rows is not a multiple of {BLOCK_ROWS}")
    n_part = d_model // 2

    def _rows8(a: jax.Array) -> jax.Array:
        row = a.reshape(1, d_model).astype(jnp.bfloat16)
        return jnp.broadcast_to(row, (8, d_model))

    def _halves8(a: jax.Array) -> jax.Array:
        return jnp.broadcast_to(a.reshape(2, 1, n_part), (2, 8, n_part))

    return _run_qkv_kernel(
        x,
        _rows8(1.0 + scale_msa.astype(jnp.float32)),
        _rows8(shift_msa),
        w_qkv,
        jnp.broadcast_to(
            b_qkv.reshape(3, 2, 1, n_part).astype(jnp.bfloat16), (3, 2, 8, n_part)
        ),
        _halves8(wq_norm),
        _halves8(wk_norm),
        cos,
        sin,
        seq_local=seq_local,
        kv_seq_len=2 * seq_local if kv_seq_len is None else kv_seq_len,
        d_model=d_model,
        head_dim=head_dim,
        uly_axis_name=uly_axis,
        eps_norm1=eps_norm1,
        eps_qk=eps_qk,
        q_scale=q_scale,
        weights_kn=weights_kn,
        collective_id=collective_id,
    )
