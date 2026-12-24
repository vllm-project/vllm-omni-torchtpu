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
"""Fused math-exact LN1 + AdaLN1 + to_qkv + QK_RMSNorm + 3D RoPE + stats + D2D A2A.

Replaces five separate HBM-heavy stages in WanTransformerBlock self-attention:
  1. ``norm1`` (AdaLayerNorm without affine): LN + shift/scale modulation
  2. ``to_qkv`` projection: linear ``18944x5120 -> 18944x15360`` with bias
  3. Full ``5120``-dim ``norm_q`` / ``norm_k`` RMSNorm
  4. Interleaved ``3D RoPE`` + optional ``softmax_scale * log2(e)`` Q prescale
  5. Masked fixed-m Q/K/V statistics + intra-chip D2D Ulysses all-to-all

Uses an ``N``-outer schedule: each half-projection weight slice (``25 MiB``,
either native ``(N, K)`` or pre-flipped ``(K, N)``) is loaded into VMEM **once**
total while ``pltpu.emit_pipeline`` streams ``x`` / ``x_norm`` tiles through
``(256, 256)`` FP32 VREG accumulators. On ``uly_size == 2`` (same-chip TensorCore
pair), ``V_peer`` streams over intra-chip ``pltpu.make_async_remote_copy`` first
and ``Q_peer``/``K_peer`` stream directly from their normalized/rotated tiles
into ``(batch, uly_size, h_u, seq_local, head_dim)`` for zero-copy consumption
by ``ring_ulysses_bhsd(..., native_uly_split=True, qkv_already_uly_exchanged=True)``.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec

LOG2_E = 1.4426950408889634
DEFAULT_VMEM_LIMIT_BYTES = 56 * 1024 * 1024
DEFAULT_BLOCK_ROWS = 256
DEFAULT_M_SUB = 256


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


def qkv_rope_d2d_jax(
    x: jax.Array,
    scale_msa: jax.Array,
    shift_msa: jax.Array,
    w_qkv: jax.Array,
    b_qkv: jax.Array,
    wq_norm: jax.Array,
    wk_norm: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    valid_local_len: jax.Array,
    *,
    eps_norm1: float = 1e-6,
    eps_qk: float = 1e-6,
    head_dim: int = 128,
    uly_size: int = 2,
    uly_axis_name: str = "uly",
    q_scale: float | None = None,
    prescale: bool = True,
    block_rows: int = DEFAULT_BLOCK_ROWS,
    m_sub: int = DEFAULT_M_SUB,
    weights_kn: bool | None = None,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    collective_id: int = 0,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run fused LN1+AdaLN1+to_qkv+QKNorm+RoPE+stats+D2D A2A on one shard."""
    batch, seq_local, d_model = x.shape
    if head_dim != 128 or d_model % head_dim != 0:
        raise ValueError(f"Expected head_dim=128 dividing d_model={d_model}")
    heads = d_model // head_dim
    if uly_size not in (1, 2) or heads % 2 != 0:
        raise ValueError(
            f"Expected uly_size in (1, 2) and even heads, got {uly_size}, {heads}"
        )
    if batch != 1:
        raise ValueError(f"Expected batch=1, got {batch}")

    eff_bm = block_rows
    if seq_local < eff_bm or seq_local % eff_bm != 0:
        eff_bm = (
            256 if (seq_local >= 256 and seq_local % 256 == 0) else min(block_rows, 256)
        )
    eff_sub_m = min(m_sub, eff_bm)
    if eff_bm % eff_sub_m != 0:
        eff_sub_m = eff_bm

    pad_rows = (-seq_local) % eff_bm
    if pad_rows > 0:
        x_pad = jnp.pad(x, ((0, 0), (0, pad_rows), (0, 0)))
        cos_pad = jnp.pad(cos, ((0, 0), (0, pad_rows), (0, 0)))
        sin_pad = jnp.pad(sin, ((0, 0), (0, pad_rows), (0, 0)))
    else:
        x_pad, cos_pad, sin_pad = x, cos, sin

    if weights_kn is None:
        if w_qkv.shape == (d_model, 3 * d_model):
            weights_kn = True
        elif w_qkv.shape == (3 * d_model, d_model):
            weights_kn = False
        else:
            raise ValueError(
                f"Unexpected w_qkv shape {w_qkv.shape} for d_model={d_model}"
            )

    eff_q_scale = (
        q_scale
        if q_scale is not None
        else ((1.0 / math.sqrt(head_dim)) * LOG2_E if prescale else 1.0)
    )

    h_part = heads // 2
    n_part = h_part * head_dim
    one_plus_sc = jnp.broadcast_to(
        (1.0 + scale_msa.reshape(d_model).astype(jnp.float32)).astype(jnp.bfloat16)[
            None, :
        ],
        (8, d_model),
    )
    sh_8 = jnp.broadcast_to(
        shift_msa.reshape(d_model).astype(jnp.bfloat16)[None, :], (8, d_model)
    )
    b_4d = jnp.broadcast_to(
        b_qkv.reshape(3, 2, 1, n_part).astype(jnp.bfloat16), (3, 2, 8, n_part)
    )
    wq_p_arr = jnp.broadcast_to(wq_norm.reshape(2, 1, n_part), (2, 8, n_part))
    wk_p_arr = jnp.broadcast_to(wk_norm.reshape(2, 1, n_part), (2, 8, n_part))
    from .qkv_rope_d2d_v6 import _run_qkv_rope_d2d_pallas_v6

    vlen_arr = jnp.atleast_1d(valid_local_len).astype(jnp.int32)
    return _run_qkv_rope_d2d_pallas_v6(
        vlen_arr,
        x_pad,
        one_plus_sc,
        sh_8,
        w_qkv,
        b_4d,
        wq_p_arr,
        wk_p_arr,
        cos_pad,
        sin_pad,
        batch=batch,
        seq_local=seq_local,
        d_model=d_model,
        head_dim=head_dim,
        uly_size=uly_size,
        uly_axis_name=uly_axis_name,
        eps_norm1=float(eps_norm1),
        eps_qk=float(eps_qk),
        q_scale=float(eff_q_scale),
        bm=eff_bm,
        sub_m=eff_sub_m,
        weights_kn=bool(weights_kn),
        vmem_limit_bytes=int(vmem_limit_bytes),
        collective_id=int(collective_id),
        interpret=bool(interpret),
    )


@functools.cache
def get_qkv_rope_d2d_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    *,
    head_dim: int = 128,
    prescale: bool = True,
    block_rows: int = DEFAULT_BLOCK_ROWS,
    m_sub: int = DEFAULT_M_SUB,
    weights_kn: bool = False,
) -> Any:
    """Build cached ``torch.tpu.pallas.jax_op`` for fused QKV+RoPE+D2D."""
    from torch.tpu import pallas

    mesh = pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec_3d = PartitionSpec("batch", "ring", "uly", None, None, None)
    spec_1d = PartitionSpec("batch", "ring", "uly", None)
    spec_rep = PartitionSpec()

    def _fn(
        x: jax.Array,
        scale_msa: jax.Array,
        shift_msa: jax.Array,
        w_qkv: jax.Array,
        b_qkv: jax.Array,
        wq_norm: jax.Array,
        wk_norm: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        valid_local_len: jax.Array,
        eps_norm1: float,
        eps_qk: float,
        q_scale: float,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        def _body(
            x_s: jax.Array,
            sc_s: jax.Array,
            sh_s: jax.Array,
            w_s: jax.Array,
            b_s: jax.Array,
            wq_s: jax.Array,
            wk_s: jax.Array,
            cos_s: jax.Array,
            sin_s: jax.Array,
            vl_s: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            q_u, k_u, v_u, st_u = qkv_rope_d2d_jax(
                x_s[0, 0, 0],
                sc_s[0, 0, 0],
                sh_s[0, 0, 0],
                w_s,
                b_s,
                wq_s,
                wk_s,
                cos_s[0, 0, 0],
                sin_s[0, 0, 0],
                vl_s[0, 0, 0],
                eps_norm1=eps_norm1,
                eps_qk=eps_qk,
                head_dim=head_dim,
                uly_size=uly_size,
                uly_axis_name="uly",
                q_scale=q_scale,
                prescale=prescale,
                block_rows=block_rows,
                m_sub=m_sub,
                weights_kn=weights_kn,
            )
            return (
                q_u[None, None, None],
                k_u[None, None, None],
                v_u[None, None, None],
                st_u[None, None, None],
            )

        return jax.shard_map(
            _body,
            mesh=mesh,
            in_specs=(
                spec_3d,
                spec_3d,
                spec_3d,
                spec_rep,
                spec_rep,
                spec_rep,
                spec_rep,
                spec_3d,
                spec_3d,
                spec_1d,
            ),
            out_specs=(
                PartitionSpec("batch", "ring", "uly", None, None, None, None),
                PartitionSpec("batch", "ring", "uly", None, None, None, None),
                PartitionSpec("batch", "ring", "uly", None, None, None, None),
                PartitionSpec("batch", "ring", "uly", None, None, None),
            ),
            check_vma=False,
        )(
            x,
            scale_msa,
            shift_msa,
            w_qkv,
            b_qkv,
            wq_norm,
            wk_norm,
            cos,
            sin,
            valid_local_len,
        )

    name = (
        f"pallas::wan_mk_qkv_d2d_v6_{outer_size}_{ring_size}_{uly_size}"
        f"_{head_dim}_{block_rows}_{m_sub}_{'kn' if weights_kn else 'nk'}"
        f"_{'ps' if prescale else 'ns'}"
    )
    op = pallas.jax_op(
        name,
        _fn,
        mesh=mesh,
        input_partition_specs=(
            spec_3d,
            spec_3d,
            spec_3d,
            spec_rep,
            spec_rep,
            spec_rep,
            spec_rep,
            spec_3d,
            spec_3d,
            spec_1d,
            None,
            None,
            None,
        ),
        output_partition_specs=(
            PartitionSpec("batch", "ring", "uly", None, None, None, None),
            PartitionSpec("batch", "ring", "uly", None, None, None, None),
            PartitionSpec("batch", "ring", "uly", None, None, None, None),
            PartitionSpec("batch", "ring", "uly", None, None, None),
        ),
    )

    def _fake(
        x: Any,
        scale_msa: Any,
        shift_msa: Any,
        w_qkv: Any,
        b_qkv: Any,
        wq_norm: Any,
        wk_norm: Any,
        cos: Any,
        sin: Any,
        valid_local_len: Any,
        eps_norm1: float,
        eps_qk: float,
        q_scale: float,
    ) -> tuple[Any, Any, Any, Any]:
        del (
            scale_msa,
            shift_msa,
            w_qkv,
            b_qkv,
            wq_norm,
            wk_norm,
            cos,
            sin,
            valid_local_len,
            eps_norm1,
            eps_qk,
            q_scale,
        )
        import torch

        m0, m1, m2, batch, seq_local, d_model = x.shape
        heads = d_model // head_dim
        q = x.new_empty((m0, m1, m2, batch, heads, seq_local, head_dim))
        k = x.new_empty((m0, m1, m2, batch, heads, seq_local, head_dim))
        v = x.new_empty((m0, m1, m2, batch, heads, seq_local, head_dim))
        st = x.new_empty((m0, m1, m2, batch, heads, 2 * head_dim), dtype=torch.float32)
        return q, k, v, st

    op.register_fake(_fake)
    return op


WAN_MK_QKV_ENV = "VLLM_OMNI_TPU_WAN_MK_QKV"


def _env_flag(name: str, default: bool = False) -> bool:
    try:
        from vllm_torchtpu.envs import env_bool  # type: ignore[import-not-found]

        return bool(env_bool(name, default)())
    except ImportError:
        raw = os.environ.get(name, "").strip().lower()
        if not raw:
            return default
        return raw in ("1", "true", "yes", "on")


def wan_mk_qkv_enabled() -> bool:
    """Whether the fused QKV+RoPE+D2D megakernel is enabled."""
    return _env_flag(WAN_MK_QKV_ENV, False)


def _resolve_to_qkv_kn(to_qkv: Any, dim: int) -> bool | None:
    """Return True for (K, N), False for (N, K), or None if incompatible."""
    w = getattr(to_qkv, "weight", None)
    if w is None or tuple(w.shape) not in ((3 * dim, dim), (dim, 3 * dim)):
        return None
    return tuple(w.shape) == (dim, 3 * dim)


def can_use_mk_qkv(
    block: Any,
    hidden_states: Any,
    scale_msa: Any,
    shift_msa: Any,
    rotary_emb: Any = None,
    attn_metadata: Any = None,
) -> bool:
    """Return True when fused LN1+QKV+RoPE+D2D applies cleanly."""
    if not wan_mk_qkv_enabled():
        return False
    if getattr(getattr(hidden_states, "device", None), "type", None) != "tpu":
        return False

    import torch

    if hidden_states.dtype != torch.bfloat16 or hidden_states.ndim != 3:
        return False
    batch, seq_local, dim = hidden_states.shape
    if batch != 1 or seq_local < DEFAULT_M_SUB:
        return False
    if scale_msa.shape != (batch, 1, dim) or shift_msa.shape != (batch, 1, dim):
        return False

    norm1 = getattr(block, "norm1", None)
    if norm1 is None or getattr(norm1, "elementwise_affine", False):
        return False
    if (
        getattr(norm1, "weight", None) is not None
        or getattr(norm1, "bias", None) is not None
    ):
        return False

    attn = getattr(block, "attn1", None)
    if attn is None:
        return False

    from vllm_omni_torchtpu import rope
    from vllm_omni_torchtpu.kernels.megakernels.wan import (
        ring_attention,
        ring_ulysses_bhsd,
    )

    if not rope.can_fuse_qk_norm_rope(attn, hidden_states, rotary_emb):
        return False
    if not isinstance(rotary_emb, (tuple, list)) or len(rotary_emb) != 2:
        return False
    if rotary_emb[0] is None or rotary_emb[1] is None:
        return False
    if attn.head_dim != 128 or dim != attn.num_heads * attn.head_dim:
        return False
    if getattr(attn, "num_kv_heads", attn.num_heads) != attn.num_heads:
        return False
    if float(attn.norm_q.variance_epsilon) != float(attn.norm_k.variance_epsilon):
        return False

    to_qkv = getattr(attn, "to_qkv", None)
    if to_qkv is None or getattr(to_qkv, "bias", None) is None:
        return False
    if _resolve_to_qkv_kn(to_qkv, dim) is None:
        return False
    if tuple(to_qkv.bias.shape) != (3 * dim,):
        return False
    to_out = getattr(attn, "to_out", None)
    if (
        to_out is None
        or not callable(to_out)
        or getattr(to_out, "return_bias", False)
        or not callable(getattr(attn, "dropout", None))
    ):
        return False

    if not (
        ring_ulysses_bhsd.ring_ulysses_native_split_enabled()
        and ring_attention.ring_fixed_m_enabled()
    ):
        return False
    layout = ring_ulysses_bhsd.ring_ulysses_layout(attn, hidden_states, attn_metadata)
    if layout is None:
        return False
    _, _, uly_size = layout
    if uly_size not in (1, 2) or attn.num_heads % 2 != 0:
        return False

    return seq_local % DEFAULT_BLOCK_ROWS == 0


def wan_self_attention_mk_qkv(
    block: Any,
    hidden_states: Any,
    scale_msa: Any,
    shift_msa: Any,
    rotary_emb: tuple[Any, Any],
    attn_metadata: Any = None,
) -> Any:
    """Fused norm1 + to_qkv + qk_norm + RoPE + stats + intra-chip D2D + ring attn."""
    from vllm_omni_torchtpu.kernels.megakernels.wan import ring_ulysses_bhsd
    from vllm_omni_torchtpu.kernels.megakernels.wan import (
        wan_self_attention as self_attn,
    )

    attn = block.attn1
    batch, seq_local, dim = hidden_states.shape
    heads, head_dim = attn.num_heads, attn.head_dim
    layout = ring_ulysses_bhsd.ring_ulysses_layout(attn, hidden_states, attn_metadata)
    if layout is None:
        raise ValueError("wan_self_attention_mk_qkv: ring ulysses layout unavailable")
    outer, ring_size, uly_size = layout

    prescale = (
        self_attn._wan_prescale_qk_enabled()
        and not getattr(getattr(attn, "attn", None), "causal", False)
        and getattr(attn_metadata, "attn_mask", None) is None
    )
    q_scale = (self_attn._resolve_softmax_scale(attn) * LOG2_E) if prescale else 1.0
    weights_kn = bool(_resolve_to_qkv_kn(attn.to_qkv, dim))

    cos, sin = rotary_emb
    cos_3d = self_attn._table_3d(cos, seq_local, head_dim).expand(
        batch, seq_local, head_dim
    )
    sin_3d = self_attn._table_3d(sin, seq_local, head_dim).expand(
        batch, seq_local, head_dim
    )
    valid_len_t = self_attn._get_valid_local_len_tensor(
        attn, seq_local, hidden_states.device
    )

    op = get_qkv_rope_d2d_op(
        outer,
        ring_size,
        uly_size,
        head_dim=head_dim,
        prescale=prescale,
        block_rows=DEFAULT_BLOCK_ROWS,
        m_sub=DEFAULT_M_SUB,
        weights_kn=weights_kn,
    )
    q_u, k_u, v_u, stats_u = op(
        hidden_states.reshape(1, 1, 1, batch, seq_local, dim),
        scale_msa.reshape(1, 1, 1, batch, 1, dim),
        shift_msa.reshape(1, 1, 1, batch, 1, dim),
        attn.to_qkv.weight,
        attn.to_qkv.bias,
        attn.norm_q.weight,
        attn.norm_k.weight,
        cos_3d.reshape(1, 1, 1, batch, seq_local, head_dim),
        sin_3d.reshape(1, 1, 1, batch, seq_local, head_dim),
        valid_len_t.reshape(1, 1, 1, 1),
        float(getattr(block.norm1, "eps", 1e-6)),
        float(attn.norm_q.variance_epsilon),
        float(q_scale),
    )

    attn_out = ring_ulysses_bhsd.ring_ulysses_flash_attention(
        q_u.reshape(batch, heads, seq_local, head_dim),
        k_u.reshape(batch, heads, seq_local, head_dim),
        hidden_states,
        attn,
        attn_metadata,
        qk_prescaled=prescale,
        value_bhsd=v_u.reshape(batch, heads, seq_local, head_dim),
        precomputed_stats=stats_u.reshape(batch, heads, 2 * head_dim),
        qkv_already_uly_exchanged=True,
    )
    out = attn.to_out(attn_out.type_as(hidden_states))
    if isinstance(out, tuple):
        out = out[0]
    return attn.dropout(out)
