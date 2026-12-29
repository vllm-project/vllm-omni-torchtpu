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
"""Output projection of Wan2.2 self-attention, fused with the ops around it.

One kernel does the reverse Ulysses all-to-all between the two TensorCores of a
chip, the output projection, and the gated residual add. The projection of the
local half of the heads overlaps the transfer of the other half. The weight is
loaded in two halves, so it is read from HBM once.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NUM_SUBLANES = 8
NUM_LANES = 128
VMEM_LIMIT_BYTES = 58 * 1024 * 1024
_MAX_BLOCK_ROWS = 512
_RESIDUAL_ROWS = 64
# At most prefetch_ahead = 4 remote tiles are in flight at once, so an 8-slot
# semaphore ring keeps hardware sync flags O(1) for arbitrarily long sequences.
_REMOTE_SEM_SLOTS = 8


def _choose_block_rows(seq_len: int) -> int:
    for rows in (_MAX_BLOCK_ROWS, 256, NUM_LANES):
        if seq_len % rows == 0:
            return rows
    raise ValueError(f"seq_len ({seq_len}) must be a multiple of {NUM_LANES}")


def _dma_start(src: Any, dst: Any, sem: Any) -> None:
    pltpu.make_async_copy(src, dst, sem).start()


def _dma_wait(src: Any, dst: Any, sem: Any) -> None:
    pltpu.make_async_copy(src, dst, sem).wait()


def _core_barrier(bsem_ref: Any, peer_id: dict[str, Any]) -> None:
    """Two-phase intra-chip barrier across the ``uly`` TensorCore pair."""
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, device_id=peer_id)
    pl.semaphore_wait(barrier)
    pl.semaphore_signal(bsem_ref.at[0], device_id=peer_id)
    pl.semaphore_wait(bsem_ref.at[0])


def _oproj_kernel(
    out_ring_hbm: jax.Ref,  # (2, K_u, S_local) BF16
    w_o_hbm: jax.Ref,  # (D, D) BF16 (K, N)
    b_o_hbm: jax.Ref,  # (8, D) BF16
    x_res_hbm: jax.Ref,  # (S_local, D) BF16
    gate_hbm: jax.Ref,  # (8, D) BF16
    out_hbm: jax.Ref,  # (S_local, D) BF16
    peer_recv_hbm: jax.Ref,  # (K_u, S_local) BF16 HBM scratch
    send_sems: jax.Ref,  # DMA(_REMOTE_SEM_SLOTS)
    recv_sems: jax.Ref,  # DMA(_REMOTE_SEM_SLOTS)
    local_sems: jax.Ref,  # DMA(4)
    bsem: jax.Ref,  # REGULAR(1)
    *,
    seq_len: int,
    dim: int,
    k_u: int,
    bm: int,
    uly_axis: str,
    weights_kn: bool,
) -> None:
    u = lax.axis_index(uly_axis)
    peer_u = 1 - u
    peer_id = {uly_axis: peer_u}

    n_half_dim = dim // 2
    n_m = seq_len // bm
    sub_m = 256 if bm >= 256 and bm % 256 == 0 else bm
    sub_n = 256
    sub_rows = min(_RESIDUAL_ROWS, sub_m)
    bk_step = 1280 if k_u % 1280 == 0 else (1024 if k_u % 1024 == 0 else 512)
    n_k_half = k_u // bk_step
    assert k_u * 2 == dim and k_u % bk_step == 0 and n_half_dim % sub_n == 0

    _core_barrier(bsem, peer_id)

    def _start_remote_tile(mi: Any) -> None:
        s_sl = pl.ds(pl.multiple_of(mi * bm, NUM_LANES), bm)
        sem_slot = mi & (_REMOTE_SEM_SLOTS - 1)
        pltpu.make_async_remote_copy(
            src_ref=out_ring_hbm.at[peer_u, :, s_sl],
            dst_ref=peer_recv_hbm.at[:, s_sl],
            send_sem=send_sems.at[sem_slot],
            recv_sem=recv_sems.at[sem_slot],
            device_id=peer_id,
        ).start()

    def _wait_remote_tile(mi: Any) -> None:
        s_sl = pl.ds(pl.multiple_of(mi * bm, NUM_LANES), bm)
        sem_slot = mi & (_REMOTE_SEM_SLOTS - 1)
        pltpu.make_async_remote_copy(
            src_ref=out_ring_hbm.at[peer_u, :, s_sl],
            dst_ref=peer_recv_hbm.at[:, s_sl],
            send_sem=send_sems.at[sem_slot],
            recv_sem=recv_sems.at[sem_slot],
            device_id=peer_id,
        ).wait()

    def body(
        b_o_vmem: Any,
        gate_vmem: Any,
        w_half_vmem: Any,
        peer_vmem: Any,
    ) -> None:
        _dma_start(b_o_hbm, b_o_vmem, local_sems.at[0])
        _dma_start(gate_hbm, gate_vmem, local_sems.at[0])

        # Kick off first 4 D2D peer tiles immediately so they fly during W0 load.
        prefetch_ahead = min(4, n_m)
        for p in range(prefetch_ahead):
            _start_remote_tile(p)

        _dma_wait(b_o_hbm, b_o_vmem, local_sems.at[0])
        _dma_wait(gate_hbm, gate_vmem, local_sems.at[0])

        def _dot(act_ref: Any, k_off: Any, ki: int, sm: int, sn: int) -> jax.Array:
            act = act_ref[pl.ds(ki * bk_step, bk_step), pl.ds(sm, sub_m)]
            k_ds = pl.ds(pl.multiple_of(k_off + ki * bk_step, NUM_LANES), bk_step)
            n_ds = pl.ds(sn, sub_n)
            weight = w_half_vmem[(k_ds, n_ds) if weights_kn else (n_ds, k_ds)]
            dims = (((0,), (0 if weights_kn else 1,)), ((), ()))
            return lax.dot_general(
                act, weight, dims, preferred_element_type=jnp.float32
            )

        def _project_tile(
            half: int, own_ref: Any, peer_ref: Any, x_ref: Any, out_ref: Any
        ) -> None:
            for sn in range(0, n_half_dim, sub_n):
                n_ds = pl.ds(half * n_half_dim + sn, sub_n)
                b_row = b_o_vmem[0:1, n_ds]
                gate_row = gate_vmem[0:1, n_ds]
                for sm in range(0, bm, sub_m):
                    acc = jnp.zeros((sub_m, sub_n), dtype=jnp.float32)
                    for ki in range(n_k_half):
                        acc = acc + _dot(own_ref, u * k_u, ki, sm, sn)
                        acc = acc + _dot(peer_ref, peer_u * k_u, ki, sm, sn)
                    for r_off in range(0, sub_m, sub_rows):
                        r_sl = slice(sm + r_off, sm + r_off + sub_rows)
                        n_sl = slice(sn, sn + sub_n)
                        o = acc[r_off : r_off + sub_rows].astype(jnp.bfloat16) + b_row
                        out_ref[r_sl, n_sl] = x_ref[r_sl, n_sl] + o * gate_row

        # Half 0: overlap D2D peer receive + manual peer VMEM double-buffering.
        w0_hbm = (
            w_o_hbm.at[:, pl.ds(0, n_half_dim)]
            if weights_kn
            else w_o_hbm.at[pl.ds(0, n_half_dim), :]
        )
        _dma_start(w0_hbm, w_half_vmem, local_sems.at[0])
        _dma_wait(w0_hbm, w_half_vmem, local_sems.at[0])
        _wait_remote_tile(0)
        _dma_start(
            peer_recv_hbm.at[:, pl.ds(0, bm)],
            peer_vmem.at[0],
            local_sems.at[1],
        )

        def _half0_body(step: Any, own_ref: Any, x_ref: Any, out_ref: Any) -> None:
            mi = step.index[0]
            slot = mi & 1

            if prefetch_ahead < n_m:
                lax.cond(
                    mi + prefetch_ahead < n_m,
                    lambda: _start_remote_tile(mi + prefetch_ahead),
                    lambda: None,
                )

            s_sl = pl.ds(pl.multiple_of(mi * bm, NUM_LANES), bm)
            _dma_wait(
                peer_recv_hbm.at[:, s_sl], peer_vmem.at[slot], local_sems.at[1 + slot]
            )

            def _prefetch_peer_next() -> None:
                n_sl = pl.ds(pl.multiple_of((mi + 1) * bm, NUM_LANES), bm)
                _wait_remote_tile(mi + 1)
                _dma_start(
                    peer_recv_hbm.at[:, n_sl],
                    peer_vmem.at[1 - slot],
                    local_sems.at[1 + (1 - slot)],
                )

            lax.cond(mi + 1 < n_m, _prefetch_peer_next, lambda: None)

            _project_tile(0, own_ref, peer_vmem.at[slot], x_ref, out_ref)

        pltpu.emit_pipeline(
            _half0_body,
            grid=(n_m,),
            in_specs=[
                pl.BlockSpec((k_u, bm), lambda mi: (0, mi)),
                pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 0)),
            ],
            out_specs=[pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 0))],
            _explicit_indices=True,
        )(
            out_ring_hbm.at[u],
            x_res_hbm,
            out_hbm.at[:, pl.ds(0, n_half_dim)],
        )

        # Half 1: peer_recv_hbm is already 100% resident in local HBM!
        w1_hbm = (
            w_o_hbm.at[:, pl.ds(n_half_dim, n_half_dim)]
            if weights_kn
            else w_o_hbm.at[pl.ds(n_half_dim, n_half_dim), :]
        )
        _dma_start(w1_hbm, w_half_vmem, local_sems.at[0])
        _dma_wait(w1_hbm, w_half_vmem, local_sems.at[0])

        def _half1_body(
            step: Any, own_ref: Any, peer_ref: Any, x_ref: Any, out_ref: Any
        ) -> None:
            del step
            _project_tile(1, own_ref, peer_ref, x_ref, out_ref)

        pltpu.emit_pipeline(
            _half1_body,
            grid=(n_m,),
            in_specs=[
                pl.BlockSpec((k_u, bm), lambda mi: (0, mi)),
                pl.BlockSpec((k_u, bm), lambda mi: (0, mi)),
                pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 1)),
            ],
            out_specs=[pl.BlockSpec((bm, n_half_dim), lambda mi: (mi, 0))],
            _explicit_indices=True,
        )(
            out_ring_hbm.at[u],
            peer_recv_hbm,
            x_res_hbm,
            out_hbm.at[:, pl.ds(n_half_dim, n_half_dim)],
        )

    w_vmem_shape = (dim, n_half_dim) if weights_kn else (n_half_dim, dim)
    pl.run_scoped(
        body,
        pltpu.VMEM((NUM_SUBLANES, dim), jnp.bfloat16),
        pltpu.VMEM((NUM_SUBLANES, dim), jnp.bfloat16),
        pltpu.VMEM(w_vmem_shape, jnp.bfloat16),
        pltpu.VMEM((2, k_u, bm), jnp.bfloat16),
    )
    _core_barrier(bsem, peer_id)


def oproj_uly_split(
    attn_out: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    residual: jax.Array,
    gate: jax.Array,
    *,
    weights_kn: bool,
    uly_axis: str = "uly",
    collective_id: int = 7,
) -> jax.Array:
    """``residual + gate * (attn_out @ w_o + b_o)``. Call inside ``shard_map``.

    ``uly_axis`` must have size 2 and connect the TensorCores of one chip.

    Args:
        attn_out: ``(2, H_u * D, S_local)`` bf16, the output of
            ``ring_attention_uly_split`` with the heads of a Ulysses shard
            merged. Index 0 holds the rows of Ulysses shard 0.
        w_o: ``(H * D, H * D)`` bf16, input dimension first if ``weights_kn``.
        b_o, gate: ``(H * D,)``.
        residual: ``(S_local, H * D)`` bf16.

    Returns:
        ``(S_local, H * D)`` bf16.
    """
    if lax.axis_size(uly_axis) != 2:
        raise ValueError(f"Ulysses size must be 2, got {lax.axis_size(uly_axis)}")
    if attn_out.ndim != 3:
        raise ValueError(f"expected 3D attn_out, got {attn_out.shape}")
    uly_size, k_u, seq_len = attn_out.shape
    if residual.ndim != 2:
        raise ValueError(f"expected 2D residual, got {residual.shape}")
    dim = residual.shape[-1]
    if uly_size != 2 or k_u <= 0 or k_u * 2 != dim:
        raise ValueError(f"expected (2, {dim // 2}, S_local), got {attn_out.shape}")
    if k_u % 512 != 0:
        raise ValueError(f"k_u ({k_u}) must be a multiple of 512 (dim={dim})")
    if residual.shape != (seq_len, dim):
        raise ValueError(
            f"expected residual shape ({seq_len}, {dim}), got {residual.shape}"
        )
    if w_o.shape != (dim, dim):
        raise ValueError(f"expected w_o shape ({dim}, {dim}), got {w_o.shape}")
    if b_o.size != dim or gate.size != dim:
        raise ValueError(
            f"expected b_o and gate of size {dim}, got {b_o.shape} and {gate.shape}"
        )
    bm = _choose_block_rows(seq_len)

    def _rows8(x: jax.Array) -> jax.Array:
        return jnp.broadcast_to(
            x.reshape(1, dim).astype(jnp.bfloat16), (NUM_SUBLANES, dim)
        )

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    out, _ = pl.pallas_call(
        functools.partial(
            _oproj_kernel,
            seq_len=seq_len,
            dim=dim,
            k_u=k_u,
            bm=bm,
            uly_axis=uly_axis,
            weights_kn=weights_kn,
        ),
        out_shape=[
            jax.ShapeDtypeStruct((seq_len, dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((k_u, seq_len), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[hbm] * 5,
            out_specs=[hbm, hbm],
            scratch_shapes=[
                pltpu.SemaphoreType.DMA((_REMOTE_SEM_SLOTS,)),
                pltpu.SemaphoreType.DMA((_REMOTE_SEM_SLOTS,)),
                pltpu.SemaphoreType.DMA((4,)),
                pltpu.SemaphoreType.REGULAR((1,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=VMEM_LIMIT_BYTES,
            flags={"XLA_TPU_FORCE_LP_LLO_SCHEDULER": True},
            disable_bounds_checks=True,
            skip_device_barrier=True,
        ),
    )(attn_out, w_o, _rows8(b_o), residual, _rows8(gate))
    return out
