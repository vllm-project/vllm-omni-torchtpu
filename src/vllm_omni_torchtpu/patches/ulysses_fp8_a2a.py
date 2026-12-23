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
"""Opt-in per-row FP8 Ulysses sequence-parallel all-to-all transport on TPU."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ULYSSES_FP8_A2A_ENV = "VLLM_OMNI_ULYSSES_FP8_A2A"
_FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0
_FP8_MIN_SCALE = 1e-12
_ULYSSES_FP8_PRE_A2A_PATCHED = "_tpu_ulysses_fp8_pre_a2a_patched"
_ULYSSES_FP8_POST_A2A_PATCHED = "_tpu_ulysses_fp8_post_a2a_patched"

_ULYSSES_FP8_A2A_ENABLED: bool | None = None
_FP8_CTX_CLS_CACHE: dict[type[Any], type[Any]] = {}


def _get_fp8_ctx_cls(base_ctx_cls: type[Any]) -> type[Any]:
    """Return a frozen slotted subclass marking contexts from the FP8 pre path."""
    cls = _FP8_CTX_CLS_CACHE.get(base_ctx_cls)
    if cls is None:

        @dataclass(frozen=True, slots=True)
        class _TpuFp8UlyssesCtx(base_ctx_cls):
            """Marker subclass returned when pre_attention took the TPU FP8 path."""

        cls = _TpuFp8UlyssesCtx
        _FP8_CTX_CLS_CACHE[base_ctx_cls] = cls
    return cls


def _read_ulysses_fp8_a2a_env() -> bool:
    return bool(env_bool(ULYSSES_FP8_A2A_ENV, False)())


def is_ulysses_fp8_a2a_enabled() -> bool:
    """Whether opt-in FP8 Ulysses all-to-all is enabled (cached once at init)."""
    global _ULYSSES_FP8_A2A_ENABLED
    if _ULYSSES_FP8_A2A_ENABLED is None:
        _ULYSSES_FP8_A2A_ENABLED = _read_ulysses_fp8_a2a_env()
    return _ULYSSES_FP8_A2A_ENABLED


def reset_ulysses_fp8_a2a_cache() -> None:
    """Clear the cached env flag so the next init call re-reads it (for tests)."""
    global _ULYSSES_FP8_A2A_ENABLED
    _ULYSSES_FP8_A2A_ENABLED = None


def _is_tpu_tensor(x: torch.Tensor) -> bool:
    return x.device.type == "tpu"


def fp8_quantize_per_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 4D ``[B, S, H, D]`` tensor per-row over ``dim=-1`` to FP8.

    Uses a per-row FP32 scale along ``dim=-1`` (one scale per ``[b, s, h, :]``
    head vector, shape ``[B, S, H, 1]``) so each received chunk aligns with its
    originating rank's scale after Ulysses ``all_to_all`` and RMSNormed Q/K do
    not share dynamic range with unnormed V during batched Q/K/V exchange.
    ``torch.div(x, scale)`` promotes to float32, so eager mode still allocates
    one full-size float32 intermediate before the float8 cast; this keeps the
    result bit-identical to the per-row FP32-scaled reference.
    """
    amax = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax.to(torch.float32) / _FP8_E4M3_MAX, min=_FP8_MIN_SCALE)
    q = torch.div(x, scale)
    q.clamp_(min=-_FP8_E4M3_MAX, max=_FP8_E4M3_MAX)
    return q.to(torch.float8_e4m3fn), scale


def fp8_dequantize_per_row(
    q_fp8: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize per-row ``float8_e4m3fn`` + FP32 ``scale`` back to ``out_dtype``."""
    return (q_fp8.to(torch.float32) * scale).to(out_dtype)


def _seq_all_to_all_4d_fp8(
    seq_a2a_cls: Any,
    pg: Any,
    x: torch.Tensor,
    scatter_idx: int,
    gather_idx: int,
    use_sync: bool,
) -> torch.Tensor:
    """Run ``SeqAllToAll4D`` natively on ``float8_e4m3fn`` + FP32 scales."""
    out_dtype = x.dtype
    q_fp8, scale = fp8_quantize_per_row(x)
    q_ex = seq_a2a_cls.apply(pg, q_fp8, scatter_idx, gather_idx, use_sync)
    scale_ex = seq_a2a_cls.apply(pg, scale, scatter_idx, gather_idx, use_sync)
    return fp8_dequantize_per_row(q_ex, scale_ex, out_dtype=out_dtype)


def _patch_ulysses_fp8_a2a() -> bool:
    # -------------------------------------------------------------------------
    # TODO: Revisit this patch once vLLM-Omni's Ulysses attention exposes a
    # quantized all-to-all transport.
    #
    # Target (vllm-omni 0.34.0):
    #   vllm_omni/diffusion/attention/parallel/ulysses.py:229
    #   UlyssesParallelAttention.pre_attention (:278-659) and
    #   UlyssesParallelAttention.post_attention (:661-751).
    #
    # Opt-in via VLLM_OMNI_ULYSSES_FP8_A2A (default False, cached once at init).
    # When OFF, no wrapper is installed and vLLM-Omni's original methods run
    # untouched. When ON, strict-mode BF16 TPU Ulysses calls with world_size > 1
    # batch (Q, K, V) along dim=0, quantize per-row (dim=-1) to float8_e4m3fn
    # with FP32 scales, transport the native float8_e4m3fn payload alongside the
    # FP32 scales through SeqAllToAll4D, and dequantize back to BF16 (likewise
    # for post_attention). Non-matching calls delegate to the original methods.
    # -------------------------------------------------------------------------
    if not is_ulysses_fp8_a2a_enabled():
        return False
    try:
        from vllm_omni.diffusion.attention.parallel import ulysses as uly_mod
    except ImportError:
        logger.debug(
            "vllm_omni.diffusion.attention.parallel.ulysses not available; "
            "skipping FP8 Ulysses all-to-all patch."
        )
        return False

    cls = uly_mod.UlyssesParallelAttention
    fp8_ctx_cls = _get_fp8_ctx_cls(uly_mod._UlyssesCtx)
    patched = False

    orig_pre = cls.pre_attention
    if not getattr(orig_pre, _ULYSSES_FP8_PRE_A2A_PATCHED, False):

        def _tpu_fp8_pre_attention(
            self: Any,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_metadata: Any,
            *extra_args: Any,
            **extra_kwargs: Any,
        ) -> Any:
            ulysses_mode = getattr(self, "_ulysses_mode", None)
            if ulysses_mode is None and hasattr(uly_mod, "get_ulysses_mode"):
                ulysses_mode = uly_mod.get_ulysses_mode(default="strict")
            has_joint_or_gate = False
            has_2d_mask = False
            if attn_metadata is not None:
                if (
                    attn_metadata.joint_query is not None
                    or attn_metadata.joint_key is not None
                    or attn_metadata.joint_value is not None
                    or (
                        attn_metadata.extra is not None
                        and attn_metadata.extra.get("gate_compress") is not None
                    )
                ):
                    has_joint_or_gate = True
                if (
                    attn_metadata.attn_mask is not None
                    and attn_metadata.attn_mask.ndim == 2
                ) or (
                    attn_metadata.joint_attn_mask is not None
                    and attn_metadata.joint_attn_mask.ndim == 2
                ):
                    has_2d_mask = True
            if (
                not _is_tpu_tensor(query)
                or query.dtype != torch.bfloat16
                or ulysses_mode == "advanced_uaa"
                or self._ulysses_a2a_permute
                or self._scatter_idx != 2
                or self._gather_idx != 1
                or has_joint_or_gate
                or has_2d_mask
                or query.shape != key.shape
                or query.shape != value.shape
                or query.dtype != key.dtype
                or query.dtype != value.dtype
            ):
                return orig_pre(
                    self,
                    query,
                    key,
                    value,
                    attn_metadata,
                    *extra_args,
                    **extra_kwargs,
                )

            sp_group = getattr(self, "_sp_group", None)
            if getattr(sp_group, "ring_world_size", 1) > 1:
                return orig_pre(
                    self,
                    query,
                    key,
                    value,
                    attn_metadata,
                    *extra_args,
                    **extra_kwargs,
                )
            ulysses_world_size = getattr(sp_group, "ulysses_world_size", None)
            if ulysses_world_size is None:
                ulysses_world_size = uly_mod.dist.get_world_size(self._ulysses_pg)
            if ulysses_world_size <= 1 or int(query.shape[2]) % ulysses_world_size != 0:
                return orig_pre(
                    self,
                    query,
                    key,
                    value,
                    attn_metadata,
                    *extra_args,
                    **extra_kwargs,
                )

            qkv_cat = torch.cat((query, key, value), dim=0)
            qkv_batched = _seq_all_to_all_4d_fp8(
                uly_mod.SeqAllToAll4D,
                self._ulysses_pg,
                qkv_cat,
                self._scatter_idx,
                self._gather_idx,
                self._use_sync,
            )
            q_ex, k_ex, v_ex = qkv_batched.chunk(3, dim=0)
            ctx = fp8_ctx_cls(
                name=getattr(self, "name", "ulysses"),
                ulysses_pg=self._ulysses_pg,
                scatter_idx=self._scatter_idx,
                gather_idx=self._gather_idx,
                use_sync=self._use_sync,
            )
            return q_ex, k_ex, v_ex, attn_metadata, ctx

        setattr(_tpu_fp8_pre_attention, _ULYSSES_FP8_PRE_A2A_PATCHED, True)
        cls.pre_attention = _tpu_fp8_pre_attention
        patched = True

    orig_post = cls.post_attention
    if not getattr(orig_post, _ULYSSES_FP8_POST_A2A_PATCHED, False):

        def _tpu_fp8_post_attention(
            self: Any, attn_output: torch.Tensor, ctx: Any
        ) -> torch.Tensor:
            if (
                type(ctx) is not fp8_ctx_cls
                or not _is_tpu_tensor(attn_output)
                or attn_output.dtype != torch.bfloat16
                or ctx.joint_len > 0
                or ctx.use_uaa
                or self._ulysses_a2a_permute
                or ctx.scatter_idx != 2
                or ctx.gather_idx != 1
            ):
                return orig_post(self, attn_output, ctx)
            sp_group = getattr(self, "_sp_group", None)
            ulysses_world_size = getattr(sp_group, "ulysses_world_size", None)
            if ulysses_world_size is None:
                ulysses_world_size = uly_mod.dist.get_world_size(ctx.ulysses_pg)
            if (
                ulysses_world_size <= 1
                or int(attn_output.shape[1]) % ulysses_world_size != 0
            ):
                return orig_post(self, attn_output, ctx)
            return _seq_all_to_all_4d_fp8(
                uly_mod.SeqAllToAll4D,
                ctx.ulysses_pg,
                attn_output,
                ctx.gather_idx,
                ctx.scatter_idx,
                ctx.use_sync,
            )

        setattr(_tpu_fp8_post_attention, _ULYSSES_FP8_POST_A2A_PATCHED, True)
        cls.post_attention = _tpu_fp8_post_attention
        patched = True

    if patched:
        logger.info(
            "Applied TPU patch: opt-in per-row FP8 Ulysses all-to-all (%s=1).",
            ULYSSES_FP8_A2A_ENV,
        )
    return patched
