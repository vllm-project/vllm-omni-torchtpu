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
"""Fused per-head q/k RMSNorm + half-split partial RoPE patch for MiniMax-H3."""

from __future__ import annotations

import functools
import weakref
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.patches.minimax_h3.compat import (
    PIPELINE_MODULE,
    _is_tpu,
    _loaded_module,
)

logger = init_logger(__name__)

# -----------------------------------------------------------------------------
# DiT self-attention: fused per-head q/k RMSNorm + half-split partial RoPE.
# -----------------------------------------------------------------------------

BLOCKS_MODULE = "vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks"
TRANSFORMER_MODULE = "vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer"
# Geometry of upstream's fused half-split contract (fused_qk_norm_rope.py:51-52).
H3_QK_HEAD_DIM = 128
H3_QK_ROTARY_DIM = 96
# Exact 12 keyword arguments MiniMaxH3DiTBlock.forward passes to self.attn
# (minimax_h3_blocks.py:843-857 at vllm-omni 0.34.0).
_H3_ATTENTION_FORWARD_KWARGS = frozenset(
    {
        "rope_table",
        "cu_seqlens",
        "max_seqlen",
        "packed_total",
        "num_requests",
        "sp_seq_lens",
        "video_layout",
        "vsa_prefix_segments",
        "reference_kv_state",
        "reference_kv_layer_index",
        "reference_kv_compact",
        "vdn_window",
    }
)
# [weakref to the last rope_table, its (cos, sin) head-width tables].
_H3_ROPE_TABLES: list[Any] = [None, None]


def h3_rope_tables(
    rope_table: torch.Tensor, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[T, R]`` ``[cos | sin]`` -> ``(T, head_dim)`` rotation tables.

    Returns ``[c, c, 1...]`` and ``[s, s, 0...]`` (``c``/``s`` of width
    ``R / 2``), the tables of the half-split kernel's
    ``y * cos + (y @ P) * sin``. The last pair is cached by ``rope_table``
    identity. A denoise run passes one table object to every block and
    step, so they are built once per run. Under Ulysses each forward gets a
    fresh sp_prepare shard, so the cache misses once per step (two
    ``[S/U, 128]`` cats shared by all blocks).
    """
    if not torch.compiler.is_compiling():
        ref, tables = _H3_ROPE_TABLES
        if ref is not None and ref() is rope_table and tables[0].shape[-1] == head_dim:
            return tables
    half = rope_table.shape[-1] // 2
    rows, pad = rope_table.shape[0], head_dim - 2 * half
    cos, sin = rope_table[:, :half], rope_table[:, half : 2 * half]
    tables = (
        torch.cat((cos, cos, cos.new_ones(rows, pad)), dim=-1),
        torch.cat((sin, sin, sin.new_zeros(rows, pad)), dim=-1),
    )

    if not torch.compiler.is_compiling():

        def _clear_cache(w: Any) -> None:
            if _H3_ROPE_TABLES and _H3_ROPE_TABLES[0] is w:
                _H3_ROPE_TABLES[:] = [None, None]

        _H3_ROPE_TABLES[:] = [weakref.ref(rope_table, _clear_cache), tables]
    return tables


def h3_fused_qk_norm_rope_supported(
    attn: Any, x: torch.Tensor, rope_table: Any, kwargs: dict[str, Any]
) -> bool:
    """Whether a MiniMaxH3Attention call fits the fused TPU kernel."""
    if (
        not isinstance(rope_table, torch.Tensor)
        or kwargs.get("vdn_window") is not None
        or kwargs.get("reference_kv_state") is not None
        or bool(kwargs.get("reference_kv_compact", False))
    ):
        return False
    if not set(kwargs) <= _H3_ATTENTION_FORWARD_KWARGS or not {
        "cu_seqlens",
        "max_seqlen",
    } <= set(kwargs):
        return False
    if (
        getattr(attn, "vdn", None) is not None
        or getattr(attn, "to_gate_compress", None) is not None
    ):
        return False
    if not (_is_tpu(x) and _is_tpu(rope_table)):
        return False
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[0] == 0:
        return False
    if (
        getattr(attn, "head_dim", None) != H3_QK_HEAD_DIM
        or getattr(attn, "rot_dim", None) != H3_QK_ROTARY_DIM
        or getattr(attn, "num_kv_heads", None) != getattr(attn, "num_heads", None)
    ):
        return False
    if rope_table.dtype != torch.bfloat16 or tuple(rope_table.shape) != (
        x.shape[0],
        H3_QK_ROTARY_DIM,
    ):
        return False
    if not getattr(getattr(attn, "rope", None), "is_neox_style", True):
        return False
    for norm in (getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)):
        weight = getattr(norm, "weight", None)
        # A bf16 weight keeps upstream's q/k in bf16 (an fp32 one promotes them).
        if (
            not isinstance(weight, torch.Tensor)
            or tuple(weight.shape) != (H3_QK_HEAD_DIM,)
            or weight.dtype != torch.bfloat16
        ):
            return False
    return isinstance(getattr(attn.q_norm, "variance_epsilon", None), float)


_minimax_h3_qk_norm_rope_fn: Any = None


def _get_fused_h3_qk_norm_rope_fn() -> Any:
    """Resolve ``minimax_h3_qk_norm_rope`` lazily outside compiled regions."""
    global _minimax_h3_qk_norm_rope_fn
    if _minimax_h3_qk_norm_rope_fn is None:
        from vllm_omni_torchtpu.rope import minimax_h3_qk_norm_rope

        _minimax_h3_qk_norm_rope_fn = minimax_h3_qk_norm_rope
    return _minimax_h3_qk_norm_rope_fn


def _fused_h3_qk_norm_rope(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
    # torch_tpu and JAX are imported only on the TPU path. After the first
    # eager call (or _build_dit_ops_eagerly), Dynamo reads the bound function
    # from the module global without tracing an inline import.
    fn = _minimax_h3_qk_norm_rope_fn
    if fn is None:
        fn = _get_fused_h3_qk_norm_rope_fn()
    return fn(*args)


def patch_attention_fused_qk_norm_rope() -> bool:
    # -------------------------------------------------------------------------
    # TODO: Revisit this patch once vLLM-Omni's fused_qk_norm_rope supports TPU
    # or out-of-tree backend dispatch, or XLA fuses per-head RMSNorm and
    # partial half-split RoPE into a single pass at HBM bandwidth.
    #
    # Upstream: MiniMaxH3Attention._project_qkv normalizes and rotates q/k of
    # every DiT block with fused_qk_norm_rope(q, k, q_norm.weight,
    # k_norm.weight, rope_table, eps) (minimax_h3_blocks.py:478-506,
    # :498-505, called from forward at :508-584 in vllm-omni 0.34.0), with
    # q/k as [T, heads, 128] column views of the qkv_proj output. Its fused
    # paths are CUDA Triton (fused_qk_norm_rope.py:120-180, f32 math, one
    # rounding) and Ascend (:595-612). Every other device takes
    # _eager_qk_norm_rope (:542-561, via :1166-1254 and :771-814): F.rms_norm
    # per head on each of q and k, then _apply_rope_table (:62-115), which
    # slices lanes [0:48), [48:96) and [96:128) of every head, rotates in bf16
    # and concatenates the three pieces back.
    #
    # Problem on TPU: that runs separate XLA passes over q and k with 48-lane
    # slices and a concat that do not align to 128-lane vregs.
    #
    # Fix: on TPU, for bf16 inputs on upstream's fused geometry (head_dim 128,
    # rotary 96, NeoX half-split, no VDN branch or VSA gate), pass the
    # [T, 3 * heads * 128] qkv_proj output to the Pallas kernel
    # (kernels/diffusion_attention/qk_norm_rope.py, per_head_norm and
    # half_split_rotary_dim=96) that reads q/k once and writes them once:
    # f32 statistics per head, one bf16 rounding of the normalized value, an
    # f32 rotate through an exact +-1 permutation on the MXU and one final
    # rounding. The [T, 128] rotation tables are built once per rope_table
    # (h3_rope_tables). Token-refiner calls (rope_table=None) and unsupported
    # inputs keep the upstream forward.
    # -------------------------------------------------------------------------
    found_name: str | None = None
    cls = None
    searched: list[str] = []
    for module_name in (BLOCKS_MODULE, TRANSFORMER_MODULE):
        candidate_module = _loaded_module(module_name)
        if candidate_module is None:
            continue
        searched.append(module_name)
        candidate_cls = getattr(candidate_module, "MiniMaxH3Attention", None)
        if isinstance(candidate_cls, type):
            found_name = module_name
            cls = candidate_cls
            break
    if not isinstance(cls, type):
        if searched or _loaded_module(PIPELINE_MODULE) is not None:
            searched_desc = (
                ", ".join(searched)
                if searched
                else f"{BLOCKS_MODULE}, {TRANSFORMER_MODULE}"
            )
            logger.warning(
                "minimax_h3 patch skipped: patch_attention_fused_qk_norm_rope: "
                "MiniMaxH3Attention not found in %s",
                searched_desc,
            )
        else:
            logger.debug(
                "Skipping MiniMax-H3 fused q/k norm + RoPE TPU patch: "
                "%s and %s are not loaded.",
                BLOCKS_MODULE,
                TRANSFORMER_MODULE,
            )
        return False
    if "_tpu_orig_forward" in cls.__dict__:
        return False
    original = getattr(cls, "forward", None)
    if not callable(original):
        logger.warning(
            "minimax_h3 patch skipped: patch_attention_fused_qk_norm_rope: "
            "forward is not callable on %s.MiniMaxH3Attention",
            found_name,
        )
        return False

    @functools.wraps(original)
    def forward(
        self: Any, x: torch.Tensor, *, rope_table: Any, **kwargs: Any
    ) -> torch.Tensor:
        if not h3_fused_qk_norm_rope_supported(self, x, rope_table, kwargs):
            if (
                rope_table is not None
                and _is_tpu(x)
                and not torch.compiler.is_compiling()
            ):
                logger.warning_once(
                    "minimax_h3 patch skipped: "
                    "patch_attention_fused_qk_norm_rope: unsupported TPU "
                    "attention call; falling back to upstream forward"
                )
            return original(self, x, rope_table=rope_table, **kwargs)
        total = x.shape[0]
        qkv, _ = self.qkv_proj(x)
        q_size = self.num_heads * self.head_dim
        cos, sin = h3_rope_tables(rope_table, self.head_dim)
        q, k = _fused_h3_qk_norm_rope(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            cos,
            sin,
            self.q_norm.variance_epsilon,
            self.head_dim,
            self.rot_dim,
        )
        heads = (total, self.num_heads, self.head_dim)
        v = qkv[:, 2 * q_size :].view(heads)
        packed_total = kwargs.get("packed_total")
        packed_kwargs: dict[str, Any] = {
            "cu_seqlens": kwargs["cu_seqlens"],
            "max_seqlen": kwargs["max_seqlen"],
            "packed_total": packed_total if packed_total is not None else total,
            "num_requests": kwargs.get("num_requests", 1),
            "video_layout": kwargs.get("video_layout"),
            "vsa_prefix_segments": kwargs.get("vsa_prefix_segments", ()),
            "gate_compress": None,
            "vdn_window": None,
        }
        if "reference_kv_layer_index" in kwargs:
            packed_kwargs["reference_kv_state"] = None
            packed_kwargs["reference_kv_layer_index"] = kwargs[
                "reference_kv_layer_index"
            ]
            packed_kwargs["reference_kv_compact"] = False
        out = self._run_packed_attention(
            q.view(heads),
            k.view(heads),
            v,
            **packed_kwargs,
        )
        out = out.reshape(total, q_size)
        out, _ = self.out_proj(out)
        return out

    cls._tpu_orig_forward = original
    cls.forward = forward
    logger.info("minimax_h3 patch installed: patch_attention_fused_qk_norm_rope")
    return True
