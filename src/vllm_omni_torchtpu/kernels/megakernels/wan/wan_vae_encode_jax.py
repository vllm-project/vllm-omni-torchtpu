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
"""8-TC 2x4 spatial-sharded exact JAX Wan VAE encoder for 720p video on TPU.

Shards ``(1, 3, T, 720, 1280)`` across 8 ranks on a 2x4 spatial grid
(``360x320`` per rank) inside a single ``torch.tpu.pallas.jax_op`` with
``jax.shard_map``. Every spatial convolution exchanges exact 1-pixel halos
across neighbors via ``lax.ppermute``, every temporal convolution applies exact
causal ``(2, 0)`` padding (matching diffusers' 20-chunk ``feat_cache`` loop),
RMSNorm + SiLU run in FP32, and ``mid_block`` self-attention runs T-sharded
across all 8 TCs using tiled exact online-softmax attention.

All weights are concatenated into two flat 1D buffers (BF16 and FP32) to stay
well under PyTorch's 64-argument custom-op schema limit (4 total args).
"""

from __future__ import annotations

import functools
import logging
import math
from typing import Any

import torch

from vllm_omni_torchtpu.kernels.megakernels.wan.wan_vae_whole import (
    _MESH_H,
    _MESH_W,
    _PERM_H_BWD,
    _PERM_H_FWD,
    _PERM_W_BWD,
    _PERM_W_FWD,
    _WORLD_SIZE,
    _extract_conv_wb,
    _extract_rms_gamma_f32s,
    _rms_norm_silu_jax,
)

_logger = logging.getLogger(__name__)

_ENC_WEIGHT_CACHE_ATTR = "_tpu_wan_vae_jax_encode_packed"
_FALLBACK_LOGGED_ATTR = "_tpu_wan_vae_jax_encode_fallback_logged"


def _log_fallback_once(vae: Any, reason: str) -> None:
    if getattr(vae, _FALLBACK_LOGGED_ATTR, False):
        return
    setattr(vae, _FALLBACK_LOGGED_ATTR, True)
    _logger.warning(
        "VLLM_OMNI_WAN_VAE_JAX_ENCODE=1 disabled for this VAE (%s); "
        "falling back to stock encode.",
        reason,
    )


def _extract_encoder_weights(
    vae: Any,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        tuple[tuple[str, int, int, tuple[int, ...]], ...],
    ]
    | None
):
    """Extract canonical Wan 16-ch encoder weights as (bf16_flat, f32_flat, spec)."""
    enc = getattr(vae, "encoder", None)
    qconv = getattr(vae, "quant_conv", None)
    if enc is None or qconv is None:
        return None
    down = getattr(enc, "down_blocks", None)
    mid = getattr(enc, "mid_block", None)
    if down is None or mid is None or len(down) != 11:
        return None
    mid_res = getattr(mid, "resnets", None)
    mid_attns = getattr(mid, "attentions", None)
    if mid_res is None or mid_attns is None or len(mid_res) != 2 or len(mid_attns) != 1:
        return None

    def _c3(mod: Any, co: int, ci: int, kt: int = 3, kh: int = 3, kw: int = 3):
        wb = _extract_conv_wb(mod, expected_shape=(co, ci, kt, kh, kw))
        if wb is None:
            return None
        w, b = wb
        return w.permute(2, 3, 4, 1, 0).contiguous(), b.contiguous()

    def _c2(mod: Any, co: int, ci: int, kh: int = 3, kw: int = 3):
        wb = _extract_conv_wb(mod, expected_shape=(co, ci, kh, kw))
        if wb is None:
            return None
        w, b = wb
        return w.permute(2, 3, 1, 0).contiguous(), b.contiguous()

    def _c1x1_3d(mod: Any, co: int, ci: int):
        wb = _extract_conv_wb(mod, expected_shape=(co, ci, 1, 1, 1))
        if wb is None:
            return None
        w, b = wb
        return w.reshape(co, ci).transpose(0, 1).contiguous(), b.contiguous()

    tensors: list[torch.Tensor] = []

    def _add_pair(pair: tuple[torch.Tensor, torch.Tensor] | None) -> bool:
        if pair is None:
            return False
        tensors.extend(pair)
        return True

    def _add_rms(mod: Any, ch: int) -> bool:
        g = _extract_rms_gamma_f32s(mod, ch)
        if g is None:
            return False
        tensors.append(g.contiguous())
        return True

    def _add_resblock(blk: Any, ci: int, co: int) -> bool:
        if not _add_rms(getattr(blk, "norm1", None), ci):
            return False
        if not _add_pair(_c3(getattr(blk, "conv1", None), co, ci)):
            return False
        if not _add_rms(getattr(blk, "norm2", None), co):
            return False
        if not _add_pair(_c3(getattr(blk, "conv2", None), co, co)):
            return False
        return ci == co or _add_pair(
            _c1x1_3d(getattr(blk, "conv_shortcut", None), co, ci)
        )

    def _add_downsample(blk: Any, ch: int, has_time: bool) -> bool:
        resample = getattr(blk, "resample", None)
        if resample is None or len(resample) < 2:
            return False
        if not _add_pair(_c2(resample[1], ch, ch, 3, 3)):
            return False
        return not has_time or _add_pair(
            _c3(getattr(blk, "time_conv", None), ch, ch, 3, 1, 1)
        )

    if not _add_pair(_c3(getattr(enc, "conv_in", None), 96, 3)):
        return None
    spec_down = [
        ("res", 96, 96),
        ("res", 96, 96),
        ("d2", 96, 96),
        ("res", 96, 192),
        ("res", 192, 192),
        ("d3", 192, 192),
        ("res", 192, 384),
        ("res", 384, 384),
        ("d3", 384, 384),
        ("res", 384, 384),
        ("res", 384, 384),
    ]
    for blk, (kind, ci, co) in zip(down, spec_down):
        if kind == "res":
            if not _add_resblock(blk, ci, co):
                return None
        elif kind == "d2":
            if not _add_downsample(blk, ci, False):
                return None
        elif kind == "d3" and not _add_downsample(blk, ci, True):
            return None

    if not _add_resblock(mid_res[0], 384, 384):
        return None
    attn = mid_attns[0]
    if not _add_rms(getattr(attn, "norm", None), 384):
        return None
    qkv_wb = _extract_conv_wb(
        getattr(attn, "to_qkv", None), expected_shape=(1152, 384, 1, 1)
    )
    proj_wb = _extract_conv_wb(
        getattr(attn, "proj", None), expected_shape=(384, 384, 1, 1)
    )
    if qkv_wb is None or proj_wb is None:
        return None
    tensors.extend(
        [
            qkv_wb[0].reshape(1152, 384).transpose(0, 1).contiguous(),
            qkv_wb[1].contiguous(),
            proj_wb[0].reshape(384, 384).transpose(0, 1).contiguous(),
            proj_wb[1].contiguous(),
        ]
    )
    if not _add_resblock(mid_res[1], 384, 384):
        return None

    if not _add_rms(getattr(enc, "norm_out", None), 384):
        return None
    if not _add_pair(_c3(getattr(enc, "conv_out", None), 32, 384)):
        return None
    if not _add_pair(_c1x1_3d(qconv, 32, 32)):
        return None

    bf16_parts: list[torch.Tensor] = []
    f32_parts: list[torch.Tensor] = []
    bf16_off = 0
    f32_off = 0
    layout_spec: list[tuple[str, int, int, tuple[int, ...]]] = []
    for t in tensors:
        n = t.numel()
        shape = tuple(int(d) for d in t.shape)
        if t.dtype == torch.float32:
            f32_parts.append(t.reshape(-1))
            layout_spec.append(("f32", f32_off, f32_off + n, shape))
            f32_off += n
        else:
            bf16_parts.append(t.to(torch.bfloat16).reshape(-1))
            layout_spec.append(("bf16", bf16_off, bf16_off + n, shape))
            bf16_off += n
    w_bf16 = torch.cat(bf16_parts).contiguous()
    w_f32 = torch.cat(f32_parts).contiguous()
    return w_bf16, w_f32, tuple(layout_spec)


def _get_or_pack_enc_weights(
    vae: Any,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        tuple[tuple[str, int, int, tuple[int, ...]], ...],
    ]
    | None
):
    cached = getattr(vae, _ENC_WEIGHT_CACHE_ATTR, None)
    if cached is not None:
        return cached
    packed = _extract_encoder_weights(vae)
    if packed is None:
        return None
    w_bf16, w_f32, _ = packed
    from vllm_torchtpu.utils import synchronize_tensors

    tpu_w = [w for w in (w_bf16, w_f32) if w.device.type == "tpu"]
    if tpu_w:
        synchronize_tensors(tpu_w, wait=False)
    setattr(vae, _ENC_WEIGHT_CACHE_ATTR, packed)
    return packed


def _make_whole_encode_shard_fn(
    layout_spec: tuple[tuple[str, int, int, tuple[int, ...]], ...],
) -> Any:
    """Build pure-JAX per-rank body for 8-TC 2x4 Wan2.2 720p encode."""
    import jax.numpy as jnp
    from jax import lax

    bf16, f32 = jnp.bfloat16, jnp.float32

    def _rms(x: Any, g_f32s: Any, *, apply_silu: bool = True) -> Any:
        return _rms_norm_silu_jax(x, g_f32s, axis=-1, apply_silu=apply_silu)

    def _halo_2d_both(x: Any) -> Any:
        th = lax.slice_in_dim(x, 0, 1, axis=1)
        bh = lax.slice_in_dim(x, x.shape[1] - 1, x.shape[1], axis=1)
        x = jnp.concatenate(
            [
                lax.ppermute(bh, "sp", _PERM_H_FWD),
                x,
                lax.ppermute(th, "sp", _PERM_H_BWD),
            ],
            axis=1,
        )
        lw = lax.slice_in_dim(x, 0, 1, axis=2)
        rw = lax.slice_in_dim(x, x.shape[2] - 1, x.shape[2], axis=2)
        return jnp.concatenate(
            [
                lax.ppermute(rw, "sp", _PERM_W_FWD),
                x,
                lax.ppermute(lw, "sp", _PERM_W_BWD),
            ],
            axis=2,
        )

    def _halo_2d_br(x: Any) -> Any:
        th = lax.slice_in_dim(x, 0, 1, axis=1)
        x = jnp.concatenate([x, lax.ppermute(th, "sp", _PERM_H_BWD)], axis=1)
        lw = lax.slice_in_dim(x, 0, 1, axis=2)
        return jnp.concatenate([x, lax.ppermute(lw, "sp", _PERM_W_BWD)], axis=2)

    def _causal_conv3d(x: Any, w_dhwio: Any, b: Any) -> Any:
        # Decompose 3x3x3 causal conv into three 2D NHWC convs along T to avoid
        # XLA 3D NDHWC SparseCore layout relayouts on non-128-aligned C=96.
        xh = _halo_2d_both(x)
        t_len = x.shape[0]
        y = lax.conv_general_dilated(
            xh,
            w_dhwio[2],
            (1, 1),
            "VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            preferred_element_type=f32,
        )
        if t_len >= 2:
            y = y.at[1:].add(
                lax.conv_general_dilated(
                    xh[:-1],
                    w_dhwio[1],
                    (1, 1),
                    "VALID",
                    dimension_numbers=("NHWC", "HWIO", "NHWC"),
                    preferred_element_type=f32,
                )
            )
        if t_len >= 3:
            y = y.at[2:].add(
                lax.conv_general_dilated(
                    xh[:-2],
                    w_dhwio[0],
                    (1, 1),
                    "VALID",
                    dimension_numbers=("NHWC", "HWIO", "NHWC"),
                    preferred_element_type=f32,
                )
            )
        return y.astype(bf16) + b

    def _downsample_2d(x: Any, w_hwio: Any, b: Any) -> Any:
        xp = _halo_2d_br(x)
        y = lax.conv_general_dilated(
            xp,
            w_hwio,
            (2, 2),
            "VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            preferred_element_type=f32,
        )
        return y.astype(bf16) + b

    def _downsample_time(x: Any, w_t11io: Any, b: Any) -> Any:
        t_len = x.shape[0]
        if t_len <= 1:
            return x
        w0, w1, w2 = w_t11io[0, 0, 0], w_t11io[1, 0, 0], w_t11io[2, 0, 0]
        n_out = (t_len - 3) // 2 + 1
        x0 = x[0 : 2 * n_out : 2]
        x1 = x[1 : 2 * n_out + 1 : 2]
        x2 = x[2 : 2 * n_out + 2 : 2]
        acc = (
            jnp.einsum("thwc,co->thwo", x0, w0, preferred_element_type=f32)
            + jnp.einsum("thwc,co->thwo", x1, w1, preferred_element_type=f32)
            + jnp.einsum("thwc,co->thwo", x2, w2, preferred_element_type=f32)
        ).astype(bf16) + b
        return jnp.concatenate([x[0:1], acc], axis=0)

    def _exact_tiled_sdpa(q: Any, k: Any, v: Any) -> Any:
        t_cur, s_len, ch = q.shape
        scale = f32(1.0 / math.sqrt(ch))
        bq_e, bkv_e = 1440, 2880
        qb_all = q.reshape(t_cur, s_len // bq_e, bq_e, ch)
        kb_all = k.reshape(t_cur, s_len // bkv_e, bkv_e, ch)
        vb_all = v.reshape(t_cur, s_len // bkv_e, bkv_e, ch)

        def _one_frame(args: tuple[Any, Any, Any]) -> Any:
            qf, kf, vf = args

            def _one_q(_: Any, qb: Any) -> tuple[None, Any]:
                def _kv(carry: tuple[Any, Any, Any], kv: tuple[Any, Any]):
                    o, m_cur, l_cur = carry
                    kb, vb = kv
                    sc = (
                        jnp.einsum("qc,kc->qk", qb, kb, preferred_element_type=f32)
                        * scale
                    )
                    m_new = jnp.maximum(m_cur, jnp.max(sc, axis=-1, keepdims=True))
                    al = jnp.exp(m_cur - m_new)
                    p = jnp.exp(sc - m_new)
                    o_new = o * al + jnp.einsum(
                        "qk,kc->qc", p.astype(bf16), vb, preferred_element_type=f32
                    )
                    l_new = l_cur * al + jnp.sum(p, axis=-1, keepdims=True)
                    return (o_new, m_new, l_new), None

                init = (
                    jnp.zeros((bq_e, ch), f32),
                    jnp.full((bq_e, 1), -jnp.inf, f32),
                    jnp.zeros((bq_e, 1), f32),
                )
                (o, _, l_fin), _ = lax.scan(_kv, init, (kf, vf))
                return None, (o / l_fin).astype(bf16)

            return lax.scan(_one_q, None, qf)[1].reshape(s_len, ch)

        return lax.map(_one_frame, (qb_all, kb_all, vb_all))

    def _mid_attn(
        x: Any, g: Any, wqkv: Any, bqkv: Any, wproj: Any, bproj: Any, rid: Any
    ) -> Any:
        t_cur, hl, wl, ch = x.shape
        g8 = lax.all_gather(x, "sp", axis=0, tiled=False)
        xf = (
            g8.reshape(_MESH_H, _MESH_W, t_cur, hl, wl, ch)
            .transpose(2, 0, 3, 1, 4, 5)
            .reshape(t_cur, _MESH_H * hl, _MESH_W * wl, ch)
        )

        def _run(a: Any) -> Any:
            tt, hh, ww, cc = a.shape
            xn = _rms(a, g, apply_silu=False)
            qkv = (
                jnp.einsum(
                    "thwc,co->thwo", xn, wqkv, preferred_element_type=f32
                ).astype(bf16)
                + bqkv
            )
            q, k, v = jnp.split(qkv.reshape(tt, hh * ww, 3 * cc), 3, axis=-1)
            ao = _exact_tiled_sdpa(q, k, v).reshape(tt, hh, ww, cc)
            return (
                jnp.einsum(
                    "thwc,co->thwo", ao, wproj, preferred_element_type=f32
                ).astype(bf16)
                + bproj
            )

        if t_cur > 1:
            pt = (-t_cur) % _WORLD_SIZE
            xp = jnp.pad(xf, ((0, pt), (0, 0), (0, 0), (0, 0))) if pt else xf
            tp = xp.shape[0] // _WORLD_SIZE
            yl = _run(lax.dynamic_slice_in_dim(xp, rid * tp, tp, axis=0))
            of = lax.all_gather(yl, "sp", axis=0, tiled=True)[:t_cur]
        else:
            of = _run(xf)
        rh, rw = rid // _MESH_W, rid % _MESH_W
        ol = lax.dynamic_slice_in_dim(
            lax.dynamic_slice_in_dim(of, rw * wl, wl, axis=2), rh * hl, hl, axis=1
        )
        return x + ol

    def _shard_body(x_sh_loc: Any, rank_sh: Any, w_bf16: Any, w_f32: Any) -> Any:
        rid = rank_sh[0]
        unpacked = [
            (w_f32 if kind == "f32" else w_bf16)[s:e].reshape(shape)
            for kind, s, e, shape in layout_spec
        ]
        it = iter(unpacked)

        def _res(x: Any, has_shortcut: bool) -> Any:
            g1, w1, b1 = next(it), next(it), next(it)
            g2, w2, b2 = next(it), next(it), next(it)
            if has_shortcut:
                wsc, bsc = next(it), next(it)
                h = (
                    jnp.einsum(
                        "thwc,co->thwo", x, wsc, preferred_element_type=f32
                    ).astype(bf16)
                    + bsc
                )
            else:
                h = x
            y = _causal_conv3d(_rms(x, g1), w1, b1)
            y = _causal_conv3d(_rms(y, g2), w2, b2)
            return y + h

        x = _causal_conv3d(x_sh_loc[0], next(it), next(it))
        x = _res(x, False)
        x = _res(x, False)
        x = _downsample_2d(x, next(it), next(it))
        x = _res(x, True)
        x = _res(x, False)
        x = _downsample_2d(x, next(it), next(it))
        x = _downsample_time(x, next(it), next(it))
        x = _res(x, True)
        x = _res(x, False)
        x = _downsample_2d(x, next(it), next(it))
        x = _downsample_time(x, next(it), next(it))
        x = _res(x, False)
        x = _res(x, False)

        x = _res(x, False)
        x = _mid_attn(x, next(it), next(it), next(it), next(it), next(it), rid)
        x = _res(x, False)

        x = _causal_conv3d(_rms(x, next(it)), next(it), next(it))
        wqc, bqc = next(it), next(it)
        x = (
            jnp.einsum("thwc,co->thwo", x, wqc, preferred_element_type=f32).astype(bf16)
            + bqc
        )

        t_lat, hl, wl, ch = x.shape
        g8 = lax.all_gather(x, "sp", axis=0, tiled=False)
        full = (
            g8.reshape(_MESH_H, _MESH_W, t_lat, hl, wl, ch)
            .transpose(5, 2, 0, 3, 1, 4)
            .reshape(1, ch, t_lat, _MESH_H * hl, _MESH_W * wl)
        )
        return full[None]

    return _shard_body


@functools.cache
def _build_whole_vae_encode_jax_op(
    t_in: int,
    layout_spec: tuple[tuple[str, int, int, tuple[int, ...]], ...],
) -> Any:
    """Register and cache the 8-rank ``pallas.jax_op`` for whole-VAE encode."""
    import jax
    from jax.sharding import PartitionSpec
    from torch.tpu import pallas

    mesh = pallas.get_pallas_mesh(axis_names=("sp",), mesh_shape=(_WORLD_SIZE,))
    spec_x = PartitionSpec("sp", None, None, None, None)
    spec_rank = PartitionSpec("sp")
    spec_rep = PartitionSpec()
    spec_out = PartitionSpec("sp", None, None, None, None, None)
    in_specs = (spec_x, spec_rank, spec_rep, spec_rep)
    body = _make_whole_encode_shard_fn(layout_spec)

    def _fn(x_loc, rank_sh, w_bf16, w_f32):
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=spec_out,
            check_vma=False,
        )(x_loc, rank_sh, w_bf16, w_f32)

    import inspect

    _fn.__signature__ = inspect.Signature(
        [
            inspect.Parameter(
                n, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
            )
            for n in ("x_loc", "rank_sh", "w_bf16", "w_f32")
        ],
        return_annotation=jax.Array,
    )  # type: ignore[attr-defined]

    op = pallas.jax_op(
        f"pallas::wan_vae_whole_encode_t{t_in}",
        _fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=(spec_out,),
    )
    t_lat = 1 + (t_in - 1) // 4

    def _fake(x_loc, rank_sh, w_bf16, w_f32):
        del rank_sh, w_bf16, w_f32
        return x_loc.new_empty((1, 1, 32, t_lat, 90, 160))

    _fake.__signature__ = inspect.Signature(
        [
            inspect.Parameter(
                n, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor
            )
            for n in ("x_loc", "rank_sh", "w_bf16", "w_f32")
        ],
        return_annotation=torch.Tensor,
    )  # type: ignore[attr-defined]
    op.register_fake(_fake)
    return op


def _prepare_whole_vae_encode(
    vae: Any,
    t_in: int,
    h: int,
    w: int,
    device: torch.device,
) -> (
    tuple[
        int,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[tuple[str, str, int, int, tuple[int, ...]], ...],
    ]
    | None
):
    """Validate eligibility, pack/check encoder weights on TPU, and cache rank."""
    import torch.distributed as dist
    from vllm_torchtpu.utils import synchronize_tensors

    if device.type != "tpu":
        _log_fallback_once(vae, f"target device is {device}, not TPU")
        return None
    if h != 720 or w != 1280 or t_in < 5 or (t_in - 1) % 4 != 0:
        _log_fallback_once(
            vae,
            f"input shape (T={t_in}, H={h}, W={w}) is not 720x1280 with T=4n+1>=5",
        )
        return None
    cfg = getattr(vae, "config", None)
    if getattr(cfg, "patch_size", None) is not None or getattr(
        cfg, "is_residual", False
    ):
        _log_fallback_once(vae, "VAE config has patch_size or is_residual set")
        return None
    if not dist.is_initialized() or dist.get_world_size() != _WORLD_SIZE:
        _log_fallback_once(vae, f"torch.distributed world size is not {_WORLD_SIZE}")
        return None
    try:
        from torch.tpu import pallas
    except ImportError:
        _log_fallback_once(vae, "torch.tpu.pallas is unavailable")
        return None
    if not hasattr(pallas, "get_pallas_mesh"):
        _log_fallback_once(vae, "torch.tpu.pallas.get_pallas_mesh is unavailable")
        return None

    packed = _get_or_pack_enc_weights(vae)
    if packed is None:
        _log_fallback_once(vae, "VAE encoder topology is not canonical Wan 720p")
        return None
    w_bf16, w_f32, layout_spec = packed
    if w_bf16.device != device or w_f32.device != device:
        _log_fallback_once(
            vae,
            f"packed encoder weights are on {w_bf16.device}/{w_f32.device}, "
            f"not {device} (e.g. CPU-offloaded VAE)",
        )
        return None

    rank = dist.get_rank()
    rank_cache: dict[tuple[int, str], torch.Tensor] = getattr(
        vae, "_tpu_wan_vae_jax_enc_rank_cache", {}
    )
    rank_key = (rank, str(device))
    rank_sh = rank_cache.get(rank_key)
    if rank_sh is None:
        rank_sh = torch.tensor([rank], dtype=torch.int32, device=device)
        synchronize_tensors([rank_sh], wait=False)
        rank_cache[rank_key] = rank_sh
        vae._tpu_wan_vae_jax_enc_rank_cache = rank_cache

    return rank, rank_sh, w_bf16, w_f32, layout_spec


def try_whole_vae_encode(vae: Any, pixels: torch.Tensor) -> torch.Tensor | None:
    """Run exact 8-TC 2x4 spatial-sharded JAX encode on ``(1, 3, T, 720, 1280)``."""
    from vllm_torchtpu.utils import synchronize_tensors

    if pixels.dtype != torch.bfloat16 or pixels.ndim != 5:
        _log_fallback_once(vae, "pixels is not a 5D BF16 tensor")
        return None
    bsz, ch, t_in, h, w = pixels.shape
    if bsz != 1 or ch != 3:
        _log_fallback_once(vae, f"expected (1, 3, T, H, W), got {tuple(pixels.shape)}")
        return None

    prepared = _prepare_whole_vae_encode(vae, int(t_in), int(h), int(w), pixels.device)
    if prepared is None:
        return None
    rank, rank_sh, w_bf16, w_f32, layout_spec = prepared

    rh, rw = rank // _MESH_W, rank % _MESH_W
    hl, wl = h // _MESH_H, w // _MESH_W
    x_loc = (
        pixels[:, :, :, rh * hl : (rh + 1) * hl, rw * wl : (rw + 1) * wl]
        .permute(0, 2, 3, 4, 1)
        .contiguous()
    )

    op = _build_whole_vae_encode_jax_op(int(t_in), layout_spec)
    synchronize_tensors([x_loc], wait=False)
    return _run_encode_op(op, x_loc, rank_sh, w_bf16, w_f32)


def _run_encode_op(
    op: Any,
    x_loc: torch.Tensor,
    rank_sh: torch.Tensor,
    w_bf16: torch.Tensor,
    w_f32: torch.Tensor,
) -> torch.Tensor:
    from vllm_torchtpu.utils import synchronize_tensors

    from vllm_omni_torchtpu.patches.wan_vae_whole import _read_opt_level

    opt_level = _read_opt_level()
    try:
        from torch.tpu.compiler import custom_compiler_options
    except ImportError:
        moments = op(x_loc, rank_sh, w_bf16, w_f32)[0]
        synchronize_tensors([moments], wait=False)
        return moments

    with custom_compiler_options({"xla_optimization_level": opt_level}):
        moments = op(x_loc, rank_sh, w_bf16, w_f32)[0]
        synchronize_tensors([moments], wait=False)
    return moments


def try_whole_vae_encode_frames(
    vae: Any,
    frames_u8: Any,
    device: torch.device,
) -> torch.Tensor | None:
    """Slice ``(T, 720, 1280, 3)`` uint8 on CPU (1/8 PCIe) and run 8-TC encode."""
    import numpy as np
    from vllm_torchtpu.utils import synchronize_tensors

    if (
        getattr(vae, "dtype", None) != torch.bfloat16
        or not isinstance(frames_u8, np.ndarray)
        or frames_u8.ndim != 4
        or frames_u8.dtype != np.uint8
    ):
        _log_fallback_once(vae, "VAE is not BF16 or frames_u8 is not 4D uint8 ndarray")
        return None
    t_in, h, w, ch = frames_u8.shape
    if ch != 3:
        _log_fallback_once(vae, f"expected 3 RGB channels, got {ch}")
        return None

    prepared = _prepare_whole_vae_encode(vae, int(t_in), int(h), int(w), device)
    if prepared is None:
        return None
    rank, rank_sh, w_bf16, w_f32, layout_spec = prepared

    rh, rw = rank // _MESH_W, rank % _MESH_W
    hl, wl = h // _MESH_H, w // _MESH_W
    shard_u8 = np.ascontiguousarray(
        frames_u8[:, rh * hl : (rh + 1) * hl, rw * wl : (rw + 1) * wl, :]
    )
    x_loc = (
        (torch.from_numpy(shard_u8).to(device).float() / 127.5 - 1.0)
        .to(torch.bfloat16)
        .unsqueeze(0)
        .contiguous()
    )

    op = _build_whole_vae_encode_jax_op(int(t_in), layout_spec)
    synchronize_tensors([x_loc], wait=False)
    return _run_encode_op(op, x_loc, rank_sh, w_bf16, w_f32)
