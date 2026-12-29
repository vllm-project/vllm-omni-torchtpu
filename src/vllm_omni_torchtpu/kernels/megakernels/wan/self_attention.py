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
"""Wan2.2 self-attention, from the block input to the residual, as one op.

Chains ``qkv_norm_rope_uly_split``, ``ring_attention_uly_split`` and
``oproj_uly_split`` on a ``(batch, ring, uly)`` mesh, so the Ulysses all-to-alls
and the ring transfer all run inside Pallas kernels.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import torch
from jax.sharding import PartitionSpec
from torch_tpu._internal import pallas

from vllm_omni_torchtpu.kernels.diffusion_attention.block_sizes import detect_spec
from vllm_omni_torchtpu.kernels.megakernels.wan.oproj_uly_split import (
    VMEM_LIMIT_BYTES as OPROJ_VMEM_LIMIT_BYTES,
)
from vllm_omni_torchtpu.kernels.megakernels.wan.oproj_uly_split import oproj_uly_split
from vllm_omni_torchtpu.kernels.megakernels.wan.qkv_uly_split import (
    BLOCK_ROWS,
    qkv_norm_rope_uly_split,
)
from vllm_omni_torchtpu.kernels.megakernels.wan.qkv_uly_split import (
    VMEM_LIMIT_BYTES as QKV_VMEM_LIMIT_BYTES,
)
from vllm_omni_torchtpu.kernels.megakernels.wan.ring_uly_split import (
    ring_attention_uly_split,
    ring_plan,
)

RING_SIZE = 2
ULY_SIZE = 2
MIN_VMEM_BYTES = max(QKV_VMEM_LIMIT_BYTES, OPROJ_VMEM_LIMIT_BYTES)
# Above dim=5120, half-projection weight tiles (dim * dim/2 * 2 B) exceed the
# 56-58 MiB VMEM budgets of qkv_uly_split and oproj_uly_split on 64 MiB chips.
MAX_MODEL_DIM = 5120


@functools.cache
def supports_shape(
    dim: int, head_dim: int, seq_local: int, kv_seq_len: int | None
) -> bool:
    """Whether ``self_attention_op`` can run this model width and sequence."""
    return (
        detect_spec().vmem_bytes >= MIN_VMEM_BYTES
        and head_dim == 128
        # The output projection works on K tiles of 512, 1024 or 1280.
        and 0 < dim <= MAX_MODEL_DIM
        and dim % 1024 == 0
        and seq_local > 0
        and seq_local % BLOCK_ROWS == 0
        and ring_plan(seq_local, kv_seq_len, ULY_SIZE, head_dim) is not None
    )


@functools.cache
def self_attention_op(
    outer_size: int,
    head_dim: int,
    kv_seq_len: int | None,
    qkv_weights_kn: bool,
    out_weights_kn: bool,
) -> Any:
    """``x + gate * to_out(attn(qkv(norm(x) * (1 + scale) + shift)))``.

    The op takes, with ``S`` tokens on this rank:

    - ``x``, ``scale``, ``shift``: ``(1, 1, 1, S | 1 | 1, H * D)``,
    - ``w_qkv``, ``b_qkv``, ``wq_norm``, ``wk_norm``,
    - ``cos``, ``sin``: ``(1, 1, 1, S, D)``,
    - ``w_out``, ``b_out``, ``gate`` (``(1, 1, 1, 1, H * D)``),
    - ``eps_norm1``, ``eps_qk`` and ``q_scale`` as Python floats,

    and returns ``(1, 1, 1, S, H * D)``.
    """
    mesh = pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, RING_SIZE, ULY_SIZE),
    )
    local = PartitionSpec("batch", "ring", "uly", None, None)
    shared = PartitionSpec()
    in_specs = (
        *(local,) * 3,
        *(shared,) * 4,
        *(local,) * 2,
        *(shared,) * 2,
        local,
    )

    def _op(
        x: jax.Array,
        scale: jax.Array,
        shift: jax.Array,
        w_qkv: jax.Array,
        b_qkv: jax.Array,
        wq_norm: jax.Array,
        wk_norm: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        w_out: jax.Array,
        b_out: jax.Array,
        gate: jax.Array,
        eps_norm1: float,
        eps_qk: float,
        q_scale: float,
    ) -> jax.Array:
        def _shard(x, scale, shift, w_qkv, b_qkv, wq, wk, cos, sin, w_out, b_out, gate):
            x = x[0, 0, 0]
            seq_local, dim = x.shape
            q, k, v, stats = qkv_norm_rope_uly_split(
                x,
                scale[0, 0, 0, 0],
                shift[0, 0, 0, 0],
                w_qkv,
                b_qkv,
                wq,
                wk,
                cos[0, 0, 0],
                sin[0, 0, 0],
                kv_seq_len=kv_seq_len,
                eps_norm1=eps_norm1,
                eps_qk=eps_qk,
                q_scale=q_scale,
                weights_kn=qkv_weights_kn,
                head_dim=head_dim,
            )
            out = ring_attention_uly_split(
                q, k, v, stats, uly_size=ULY_SIZE, kv_seq_len=kv_seq_len
            )
            out = oproj_uly_split(
                out.reshape(ULY_SIZE, dim // ULY_SIZE, seq_local),
                w_out,
                b_out,
                x,
                gate[0, 0, 0, 0],
                weights_kn=out_weights_kn,
            )
            return out[None, None, None]

        return jax.shard_map(
            _shard, mesh=mesh, in_specs=in_specs, out_specs=local, check_vma=False
        )(
            x,
            scale,
            shift,
            w_qkv,
            b_qkv,
            wq_norm,
            wk_norm,
            cos,
            sin,
            w_out,
            b_out,
            gate,
        )

    # jax_op's stub types partition specs as tuple[tuple[str, ...], ...].
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::wan_mk_self_attention_{outer_size}_{head_dim}_{kv_seq_len or 0}"
        f"_{int(qkv_weights_kn)}_{int(out_weights_kn)}",
        _op,
        mesh=mesh,
        input_partition_specs=(*in_specs, None, None, None),
        output_partition_specs=(local,),
    )

    def _fake(x: torch.Tensor, *_: Any) -> torch.Tensor:
        return torch.empty_like(x)

    op.register_fake(_fake)
    return op
