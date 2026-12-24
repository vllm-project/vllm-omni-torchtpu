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
"""Flat 2D-grid Pallas Wan FFN megakernels for TPU v7x.

Uses a single flat ``pallas_call`` per phase so Mosaic keeps weight chunks
resident across row tiles (with automatic double-buffered prefetch when
enabled) and compiles one kernel body instead of unrolled chunks. Computes
exact FP32 tanh-GELU via ``lax.logistic(2u)`` (algebraically identical to
``0.5 * (1 + tanh(u))``).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.layout import Layout, with_layout_constraint
from jax.experimental.pallas import tpu as pltpu

NUM_SUBLANES = 8
NUM_LANES = 128
F32 = jnp.float32
BF16 = jnp.bfloat16

_GELU_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_SQRT_2_OVER_PI_X_C = _GELU_SQRT_2_OVER_PI * 0.044715

_SUB_M = 256
_SUB_N = 256
_GELU_2_SQRT_2_OVER_PI = 2.0 * _GELU_SQRT_2_OVER_PI
_GELU_2_SQRT_2_OVER_PI_X_C = 2.0 * _GELU_SQRT_2_OVER_PI_X_C


@dataclasses.dataclass(frozen=True)
class FfnNOuterV2Config:
    """Tiling configuration for flat 2D-grid Wan FFN megakernels."""

    bm_up: int = 512
    bn_up: int = 1536  # 9 chunks for F=13824 -> fits Buffered(2)
    bk_up: int = 1024  # divides 5120
    w_buf_up: int = 2  # 2 = automatic Mosaic weight prefetch; 1 = single-buffered
    bm_dn: int = 512
    bn_dn: int = 1024  # 5 chunks for D=5120
    bk_dn: int = 1536  # divides 13824
    ep_rows_up: int = 64
    ep_rows_dn: int = 64
    sub_m_dn: int = 512  # inner dot M tile (256 or 512; must divide bm_dn)
    sub_n_dn: int = 512  # inner dot N tile (256 or 512; must divide bn_dn)
    vmem_limit_bytes: int = 59 * 1024 * 1024
    sub_n_up: int = 512  # inner dot N tile for fused M-outer W_up (256 or 512)
    norm_rows: int = 16  # rows per VREG group in peeled fused LN3


DEFAULT_NOUTER_V2_CONFIG = FfnNOuterV2Config()


def exact_gelu_f32(y: jax.Array) -> jax.Array:
    """100% exact FP32 tanh-GELU ``0.5 * y * (1 + tanh(u)) == y * sigmoid(2u)``."""
    # Exact identity folding power-of-2 factor 2 into C0/C1 (zero extra rounding).
    u2 = y * (F32(_GELU_2_SQRT_2_OVER_PI) + F32(_GELU_2_SQRT_2_OVER_PI_X_C) * (y * y))
    return y * lax.logistic(u2)


def _mouter_norm_up_kernel(
    x_ref: Any,  # (bm, D) BF16
    w_ref: Any,  # (D, bn) BF16
    b_ref: Any,  # (8, bn) FP32
    sc_ref: Any,  # (8, D) FP32
    sh_ref: Any,  # (8, D) FP32
    g_ref: Any,  # (bm, bn) BF16
    xn_vmem: Any,  # (bm, D) BF16 scratch VMEM (reused across all n_c chunks)
    *,
    bm: int,
    bn: int,
    dim: int,
    bk: int,
    sub_n: int,
    ep_rows: int,
    norm_rows: int,
    eps: float,
) -> None:
    """M-outer fused ``LN3 + AdaLN3 -> W_up -> exact FP32 GELU`` (1x x read).

    Peels ``ci == 0`` (norm + dot) from ``ci > 0`` (branch-free steady dot) so
    Mosaic overlaps LN3+AdaLN3 with the first chunk's dot instead of inserting
    a control-flow merge across every ``ci`` step.
    """
    ci = pl.program_id(1)
    inv_d = 1.0 / dim
    n_k = dim // bk

    def _do_norm() -> None:
        one_plus_sc = F32(1.0) + sc_ref[0:1, :]
        sh_f = sh_ref[0:1, :]
        for r0 in range(0, bm, norm_rows):
            sl = slice(r0, r0 + norm_rows)
            xf = x_ref[sl, :].astype(F32)
            mean = jnp.sum(xf, axis=1, keepdims=True) * F32(inv_d)
            ex2 = jnp.sum(xf * xf, axis=1, keepdims=True) * F32(inv_d)
            var = jnp.maximum(ex2 - mean * mean, F32(0.0))
            rstd = lax.rsqrt(var + F32(eps))
            xn_vmem[sl, :] = ((xf - mean) * rstd * one_plus_sc + sh_f).astype(BF16)

    def _dot_body() -> None:
        for sn in range(0, bn, sub_n):
            b_row = b_ref[0:1, sn : sn + sub_n]
            acc = lax.dot(
                xn_vmem[:, 0:bk],
                w_ref[0:bk, sn : sn + sub_n],
                preferred_element_type=F32,
            )
            for ki in range(1, n_k):
                k_sl = slice(ki * bk, (ki + 1) * bk)
                acc = acc + lax.dot(
                    xn_vmem[:, k_sl],
                    w_ref[k_sl, sn : sn + sub_n],
                    preferred_element_type=F32,
                )
            for r0 in range(0, bm, ep_rows):
                sl = slice(r0, r0 + ep_rows)
                h = acc[sl, :] + b_row
                g_ref[sl, sn : sn + sub_n] = exact_gelu_f32(h).astype(BF16)

    @pl.when(ci > 0)
    def _steady() -> None:
        _dot_body()

    @pl.when(ci == 0)
    def _first() -> None:
        _do_norm()
        _dot_body()


def _emit_dn_epilogue(
    acc: jax.Array,
    b_row: jax.Array,
    g_row: jax.Array,
    x_ref: Any,
    out_ref: Any,
    *,
    sm: int,
    sn: int,
    sub_m: int,
    sub_n: int,
    ep_rows: int,
    gate_is_bf16: bool,
) -> None:
    for r_off in range(0, sub_m, ep_rows):
        r_acc = slice(r_off, r_off + ep_rows)
        r_sl = slice(sm + r_off, sm + r_off + ep_rows)
        # Match TorchTPU F.linear rounding: bf16(acc) + bf16(bias).
        lin = acc[r_acc, :].astype(BF16) + b_row
        if gate_is_bf16:
            # Match native BF16 TorchTPU graph (bf16 mul -> bf16 add).
            out_ref[r_sl, sn : sn + sub_n] = x_ref[r_sl, sn : sn + sub_n] + lin * g_row
        else:
            # Match FP32 gate promotion (f32 mul -> f32 add -> bf16).
            o = lin.astype(F32) * g_row
            out_ref[r_sl, sn : sn + sub_n] = (
                x_ref[r_sl, sn : sn + sub_n].astype(F32) + o
            ).astype(BF16)


def _dn_kernel_peeled_prefetch(
    g_ref: Any,  # (bm, F) BF16
    w_hbm: Any,  # (n_c, n_s, F, sub_n) BF16 in HBM
    b_ref: Any,  # (8, bn) FP32
    gate_ref: Any,  # (8, bn) FP32
    x_ref: Any,  # (bm, bn) BF16
    out_ref: Any,  # (bm, bn) BF16
    w_vmem: Any,  # (n_s, F, sub_n) BF16 scratch VMEM (0 extra VMEM vs w_ref)
    w_sems: Any,  # (n_s,) DMA semaphores
    *,
    bm: int,
    bn: int,
    ffn_dim: int,
    bk: int,
    ep_rows: int,
    sub_m: int,
    sub_n: int,
    n_c: int,
    n_m: int,
    gate_is_bf16: bool,
) -> None:
    """Peeled N-outer ``W_dn`` with zero-extra-VMEM rolling in-place weight prefetch.

    Peels ``mi == 0`` (lazy per-slice DMA wait) and ``mi == n_m - 1`` (async
    in-place overwrite of each finished slice with ``w[ci + 1, si]``) so the
    steady-state row tiles ``0 < mi < n_m - 1`` compile as one branch-free body.
    """
    n_k = ffn_dim // bk
    n_s = bn // sub_n
    ci = pl.program_id(0)
    mi = pl.program_id(1)
    is_first = mi == 0

    def _run_slice(si: int) -> None:
        sn = si * sub_n
        b_row = b_ref[0:1, sn : sn + sub_n].astype(BF16)
        g_row = gate_ref[0:1, sn : sn + sub_n]
        if gate_is_bf16:
            g_row = g_row.astype(BF16)
        for sm in range(0, bm, sub_m):
            acc = lax.dot(
                g_ref[sm : sm + sub_m, 0:bk],
                w_vmem[si, 0:bk, :],
                preferred_element_type=F32,
            )
            for ki in range(1, n_k):
                k_sl = slice(ki * bk, (ki + 1) * bk)
                acc = acc + lax.dot(
                    g_ref[sm : sm + sub_m, k_sl],
                    w_vmem[si, k_sl, :],
                    preferred_element_type=F32,
                )
            _emit_dn_epilogue(
                acc,
                b_row,
                g_row,
                x_ref,
                out_ref,
                sm=sm,
                sn=sn,
                sub_m=sub_m,
                sub_n=sub_n,
                ep_rows=ep_rows,
                gate_is_bf16=gate_is_bf16,
            )

    @pl.when((ci == 0) & is_first)
    def _kick0() -> None:
        for si in range(n_s):
            pltpu.make_async_copy(w_hbm.at[0, si], w_vmem.at[si], w_sems.at[si]).start()

    if n_m == 1:
        has_next = ci < n_c - 1
        for si in range(n_s):
            pltpu.make_async_copy(w_hbm.at[ci, si], w_vmem.at[si], w_sems.at[si]).wait()
            _run_slice(si)

            @pl.when(has_next)
            def _pf_single(_si: int = si) -> None:
                pltpu.make_async_copy(
                    w_hbm.at[ci + 1, _si], w_vmem.at[_si], w_sems.at[_si]
                ).start()

        return

    is_last = mi == n_m - 1
    is_steady = (~is_first) & (~is_last)

    @pl.when(is_steady)
    def _steady() -> None:
        for si in range(n_s):
            _run_slice(si)

    @pl.when(is_first)
    def _first() -> None:
        for si in range(n_s):
            pltpu.make_async_copy(w_hbm.at[ci, si], w_vmem.at[si], w_sems.at[si]).wait()
            _run_slice(si)

    @pl.when(is_last)
    def _last() -> None:
        has_next = ci < n_c - 1
        for si in range(n_s):
            _run_slice(si)

            @pl.when(has_next)
            def _pf(_si: int = si) -> None:
                pltpu.make_async_copy(
                    w_hbm.at[ci + 1, _si], w_vmem.at[_si], w_sems.at[_si]
                ).start()


def _pack_vec(v: jax.Array, dim: int) -> jax.Array:
    if v.ndim == 1:
        v = v.reshape(1, 1, dim)
    elif v.ndim == 2:
        v = v[:, None, :]
    elif v.ndim != 3:
        raise ValueError(f"Expected 1D/2D/3D param, got {v.shape}.")
    return jnp.broadcast_to(v.astype(F32), (v.shape[0], NUM_SUBLANES, dim))


def _cparams(
    cfg: FfnNOuterV2Config,
    interpret: bool,
    *,
    dimension_semantics: tuple[str, str] = ("parallel", "parallel"),
) -> pltpu.CompilerParams:
    kw: dict[str, Any] = {
        "dimension_semantics": dimension_semantics,
    }
    if not interpret:
        kw["vmem_limit_bytes"] = cfg.vmem_limit_bytes
        kw["disable_bounds_checks"] = True
        kw["skip_device_barrier"] = True
    return pltpu.CompilerParams(**kw)


def _check_cfg(seq_len: int, dim: int, ffn_dim: int, cfg: FfnNOuterV2Config) -> None:
    checks: tuple[tuple[bool, str], ...] = (
        (seq_len % cfg.bm_up == 0 and cfg.bm_up % _SUB_M == 0, "bm_up"),
        (ffn_dim % cfg.bn_up == 0 and cfg.bn_up % _SUB_N == 0, "bn_up"),
        (dim % cfg.bk_up == 0 and cfg.bk_up % NUM_LANES == 0, "bk_up"),
        (
            cfg.bm_up % cfg.ep_rows_up == 0 and cfg.ep_rows_up % NUM_SUBLANES == 0,
            "ep_up",
        ),
        (
            cfg.sub_n_up >= _SUB_N
            and cfg.sub_n_up % _SUB_N == 0
            and cfg.bn_up % cfg.sub_n_up == 0,
            "sub_n_up",
        ),
        (
            cfg.norm_rows >= NUM_SUBLANES
            and cfg.norm_rows % NUM_SUBLANES == 0
            and cfg.bm_up % cfg.norm_rows == 0,
            "norm_rows",
        ),
        (seq_len % cfg.bm_dn == 0 and cfg.bm_dn % _SUB_M == 0, "bm_dn"),
        (dim % cfg.bn_dn == 0 and cfg.bn_dn % _SUB_N == 0, "bn_dn"),
        (ffn_dim % cfg.bk_dn == 0 and cfg.bk_dn % NUM_LANES == 0, "bk_dn"),
        (
            cfg.sub_m_dn >= _SUB_M
            and cfg.sub_m_dn % _SUB_M == 0
            and cfg.bm_dn % cfg.sub_m_dn == 0,
            "sub_m_dn",
        ),
        (
            cfg.sub_n_dn >= _SUB_N
            and cfg.sub_n_dn % _SUB_N == 0
            and cfg.bn_dn % cfg.sub_n_dn == 0,
            "sub_n_dn",
        ),
        (
            cfg.sub_m_dn % cfg.ep_rows_dn == 0 and cfg.ep_rows_dn % NUM_SUBLANES == 0,
            "ep_dn",
        ),
    )
    for ok, name in checks:
        if not ok:
            raise ValueError(f"wan_ffn_nouter_v2: bad {name} in {cfg}.")


@functools.partial(jax.jit, static_argnames=("eps", "cfg", "interpret"))
def wan_ffn_up_v2(
    x: jax.Array,
    scale: jax.Array,
    shift: jax.Array,
    w_up: jax.Array,
    b_up: jax.Array,
    *,
    eps: float,
    cfg: FfnNOuterV2Config = DEFAULT_NOUTER_V2_CONFIG,
    interpret: bool = False,
) -> jax.Array:
    """``gelu_tanh(W_up(AdaLN3(LN3(x))) + b_up)`` via flat 2D-grid Pallas."""
    batch, seq_len, dim = x.shape
    ffn_dim = b_up.shape[-1]
    _check_cfg(seq_len, dim, ffn_dim, cfg)

    if not interpret:
        x = with_layout_constraint(x, Layout((0, 1, 2)))

    n_chunks = ffn_dim // cfg.bn_up
    expected_shape = (n_chunks, dim, cfg.bn_up)
    if w_up.shape != expected_shape:
        raise ValueError(
            f"wan_ffn_up_v2 expected 3D chunk-packed weight shape "
            f"{expected_shape}, got {w_up.shape}."
        )
    n_m = seq_len // cfg.bm_up
    b_up_8 = jnp.broadcast_to(
        b_up.reshape(1, ffn_dim).astype(F32), (NUM_SUBLANES, ffn_dim)
    )
    scale_b = _pack_vec(scale, dim)
    shift_b = _pack_vec(shift, dim)
    w_mode = pl.Buffered(cfg.w_buf_up)

    def _ci_map(mi: Any, ci: Any) -> Any:
        return jnp.where((mi & 1) == 0, ci, (n_chunks - 1) - ci)

    w_spec = pl.BlockSpec(
        (None, dim, cfg.bn_up),
        lambda mi, ci: (_ci_map(mi, ci), 0, 0),
        pipeline_mode=w_mode,
    )
    cparams = _cparams(cfg, interpret, dimension_semantics=("arbitrary", "arbitrary"))

    def _run_fused(x_2d: jax.Array, sc_2d: jax.Array, sh_2d: jax.Array) -> jax.Array:
        return pl.pallas_call(
            functools.partial(
                _mouter_norm_up_kernel,
                bm=cfg.bm_up,
                bn=cfg.bn_up,
                dim=dim,
                bk=cfg.bk_up,
                sub_n=cfg.sub_n_up,
                ep_rows=cfg.ep_rows_up,
                norm_rows=cfg.norm_rows,
                eps=eps,
            ),
            out_shape=jax.ShapeDtypeStruct((seq_len, ffn_dim), x.dtype),
            grid=(n_m, n_chunks),
            in_specs=[
                pl.BlockSpec((cfg.bm_up, dim), lambda mi, ci: (mi, 0)),
                w_spec,
                pl.BlockSpec(
                    (NUM_SUBLANES, cfg.bn_up),
                    lambda mi, ci: (0, _ci_map(mi, ci)),
                ),
                pl.BlockSpec((NUM_SUBLANES, dim), lambda mi, ci: (0, 0)),
                pl.BlockSpec((NUM_SUBLANES, dim), lambda mi, ci: (0, 0)),
            ],
            out_specs=pl.BlockSpec(
                (cfg.bm_up, cfg.bn_up),
                lambda mi, ci: (mi, _ci_map(mi, ci)),
            ),
            scratch_shapes=[pltpu.VMEM((cfg.bm_up, dim), x.dtype)],
            compiler_params=cparams,
            interpret=interpret,
            name="wan_ffn_mouter_norm_up_v2",
        )(x_2d, w_up, b_up_8, sc_2d, sh_2d)

    if batch == 1:
        g = _run_fused(x[0], scale_b[0], shift_b[0])[None]
    else:
        sc_in = jnp.broadcast_to(scale_b, (batch, NUM_SUBLANES, dim))
        sh_in = jnp.broadcast_to(shift_b, (batch, NUM_SUBLANES, dim))
        g = jax.vmap(_run_fused)(x, sc_in, sh_in)
    if not interpret:
        g = with_layout_constraint(g, Layout((0, 1, 2)))
    return g


@functools.partial(jax.jit, static_argnames=("cfg", "interpret"))
def wan_ffn_dn_v2(
    g: jax.Array,
    x_res: jax.Array,
    gate: jax.Array,
    w_dn: jax.Array,
    b_dn: jax.Array,
    *,
    cfg: FfnNOuterV2Config = DEFAULT_NOUTER_V2_CONFIG,
    interpret: bool = False,
) -> jax.Array:
    """``x_res + gate * (g @ W_dn + b_dn)`` via flat 2D-grid Pallas."""
    batch, seq_len, ffn_dim = g.shape
    dim = x_res.shape[-1]
    _check_cfg(seq_len, dim, ffn_dim, cfg)

    if not interpret:
        g = with_layout_constraint(g, Layout((0, 1, 2)))
        x_res = with_layout_constraint(x_res, Layout((0, 1, 2)))

    if w_dn.ndim != 4:
        raise ValueError(
            f"wan_ffn_dn_v2 requires 4D (n_c, n_s, F, sub_n) "
            f"weight, got shape {w_dn.shape}."
        )
    n_chunks = dim // cfg.bn_dn
    n_m = seq_len // cfg.bm_dn
    # Inspect dtype before _pack_vec widens gate to F32 for the (8, bn) BlockSpec.
    gate_is_bf16 = gate.dtype == BF16
    gate_b = _pack_vec(gate, dim)
    b_dn_8 = jnp.broadcast_to(b_dn.reshape(1, dim).astype(F32), (NUM_SUBLANES, dim))

    n_s = cfg.bn_dn // cfg.sub_n_dn
    expected_shape = (n_chunks, n_s, ffn_dim, cfg.sub_n_dn)
    if w_dn.shape != expected_shape:
        raise ValueError(
            f"wan_ffn_dn_v2 expected weight shape {expected_shape}, got {w_dn.shape}."
        )
    cparams = _cparams(cfg, interpret, dimension_semantics=("arbitrary", "arbitrary"))

    def _run_one(g_2d: jax.Array, x_2d: jax.Array, gate_2d: jax.Array) -> jax.Array:
        return pl.pallas_call(
            functools.partial(
                _dn_kernel_peeled_prefetch,
                bm=cfg.bm_dn,
                bn=cfg.bn_dn,
                ffn_dim=ffn_dim,
                bk=cfg.bk_dn,
                ep_rows=cfg.ep_rows_dn,
                sub_m=cfg.sub_m_dn,
                sub_n=cfg.sub_n_dn,
                n_c=n_chunks,
                n_m=n_m,
                gate_is_bf16=gate_is_bf16,
            ),
            out_shape=jax.ShapeDtypeStruct((seq_len, dim), x_res.dtype),
            grid=(n_chunks, n_m),
            in_specs=[
                pl.BlockSpec((cfg.bm_dn, ffn_dim), lambda ci, mi: (mi, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((NUM_SUBLANES, cfg.bn_dn), lambda ci, mi: (0, ci)),
                pl.BlockSpec((NUM_SUBLANES, cfg.bn_dn), lambda ci, mi: (0, ci)),
                pl.BlockSpec((cfg.bm_dn, cfg.bn_dn), lambda ci, mi: (mi, ci)),
            ],
            out_specs=pl.BlockSpec((cfg.bm_dn, cfg.bn_dn), lambda ci, mi: (mi, ci)),
            scratch_shapes=[
                pltpu.VMEM((n_s, ffn_dim, cfg.sub_n_dn), w_dn.dtype),
                pltpu.SemaphoreType.DMA((n_s,)),
            ],
            compiler_params=cparams,
            interpret=interpret,
            name="wan_ffn_dn_v2_pf",
        )(g_2d, w_dn, b_dn_8, gate_2d, x_2d)

    if batch == 1:
        out = _run_one(g[0], x_res[0], gate_b[0])[None]
    else:
        gate_in = jnp.broadcast_to(gate_b, (batch, NUM_SUBLANES, dim))
        out = jax.vmap(_run_one)(g, x_res, gate_in)
    if not interpret:
        out = with_layout_constraint(out, Layout((0, 1, 2)))
    return out


@functools.partial(jax.jit, static_argnames=("eps", "cfg", "interpret"))
def wan_ffn_nouter_v2(
    x: jax.Array,
    scale: jax.Array,
    shift: jax.Array,
    gate: jax.Array,
    w_up: jax.Array,
    b_up: jax.Array,
    w_dn: jax.Array,
    b_dn: jax.Array,
    *,
    eps: float,
    cfg: FfnNOuterV2Config = DEFAULT_NOUTER_V2_CONFIG,
    interpret: bool = False,
) -> jax.Array:
    """Full FFN sub-block via flat 2D-grid N-outer pair."""
    g = wan_ffn_up_v2(
        x, scale, shift, w_up, b_up, eps=eps, cfg=cfg, interpret=interpret
    )
    return wan_ffn_dn_v2(g, x, gate, w_dn, b_dn, cfg=cfg, interpret=interpret)


@functools.cache
def wan_ffn_nouter_v2_op(
    cfg: FfnNOuterV2Config = DEFAULT_NOUTER_V2_CONFIG,
) -> Any:
    """Builds the torch custom op wrapping ``wan_ffn_nouter_v2``."""
    from torch.tpu import pallas

    def _fn(
        x: jax.Array,
        scale: jax.Array,
        shift: jax.Array,
        gate: jax.Array,
        w_up: jax.Array,
        b_up: jax.Array,
        w_dn: jax.Array,
        b_dn: jax.Array,
        eps: float,
    ) -> jax.Array:
        return wan_ffn_nouter_v2(
            x, scale, shift, gate, w_up, b_up, w_dn, b_dn, eps=eps, cfg=cfg
        )

    name = (
        f"pallas::wan_ffn_v2_u{cfg.bm_up}x{cfg.bn_up}x{cfg.bk_up}b{cfg.w_buf_up}"
        f"_d{cfg.bm_dn}x{cfg.bn_dn}x{cfg.bk_dn}"
        f"_s{cfg.sub_m_dn}x{cfg.sub_n_dn}"
        f"_su{cfg.sub_n_up}_nr{cfg.norm_rows}"
    )
    op = pallas.jax_op(name, _fn)
    op.register_fake(lambda x, *_: x.new_empty(x.shape))
    return op
