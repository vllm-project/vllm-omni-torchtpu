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
"""Diffusion attention backends for TPU execution.

``TpuFlashAttentionBackend`` (the default) runs unmasked, non-causal
bf16 attention through a Pallas flash kernel tuned for diffusion
sequence lengths. Key-padded calls that declare a valid K/V prefix
(``extra["valid_kv_length"]``, either mask-free via
``supports_prefix_kv_slicing`` or paired with a ``[B, S_kv]`` boolean key
mask, as in MiniMax-H3's ``[real, pad]`` packing) run on the same kernel
with the padding keys masked in-kernel. Other masked, causal, or non-bf16
calls fall back with a one-time warning to ``TpuSDPAImpl`` (PyTorch SDPA).
``TpuSDPAImpl`` runs query-broadcast masked calls under
``sdpa_kernel(SDPBackend.MATH)``, which on torch_tpu selects the StableHLO
SDPA lowering.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import is_dataclass, replace
from types import SimpleNamespace
from typing import Any
from weakref import WeakSet

import jax
import numpy as np
import torch
from jax.sharding import PartitionSpec
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch_tpu._internal import pallas
from vllm.model_executor.models.utils import extract_layer_index
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl
from vllm_omni.diffusion.forward_context import get_ulysses_mode
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    LOG2_E,
    flash_attention_bshd,
    ring_ulysses_flash_attention_bshd,
)

logger = init_logger(__name__)


class RingCfgLaneMismatchError(RuntimeError):
    """Raised when ring attention partners do not belong to the same CFG lane."""


@functools.cache
def _validate_ring_mesh_ranks_cached(
    outer_size: int, ring_size: int, uly_size: int
) -> None:
    from vllm_omni.diffusion.distributed import parallel_state as ps

    rank = int(torch.distributed.get_rank())
    world = int(torch.distributed.get_world_size())
    if world != outer_size * ring_size * uly_size:
        raise RingCfgLaneMismatchError(
            f"World size {world} does not match ring mesh shape "
            f"({outer_size}, {ring_size}, {uly_size})."
        )
    sp_group = ps.get_sp_group()
    ring_ranks = [
        int(r) for r in torch.distributed.get_process_group_ranks(sp_group.ring_group)
    ]
    uly_ranks = [
        int(r)
        for r in torch.distributed.get_process_group_ranks(sp_group.ulysses_group)
    ]
    mesh = np.arange(world).reshape(outer_size, ring_size, uly_size)
    b_idx, r_idx, u_idx = np.unravel_index(rank, mesh.shape)
    ring_fiber = mesh[b_idx, :, u_idx].tolist()
    uly_fiber = mesh[b_idx, r_idx, :].tolist()
    if ps.is_cfg_group_initialized():
        cfg_ranks = [int(r) for r in ps.get_cfg_group().ranks]
        overlap = sorted(
            ((set(ring_ranks) | set(ring_fiber)) & set(cfg_ranks)) - {rank}
        )
        if overlap:
            raise RingCfgLaneMismatchError(
                f"Rank {rank} ring partners {ring_ranks} (mesh fiber {ring_fiber}) "
                f"span multiple CFG lanes (overlap CFG group {cfg_ranks} on {overlap})."
            )
    if ring_ranks != ring_fiber or uly_ranks != uly_fiber:
        raise RingCfgLaneMismatchError(
            f"Rank {rank} distributed SP groups (ring={ring_ranks}, uly={uly_ranks}) "
            f"do not match rank-aligned mesh ({outer_size}, {ring_size}, {uly_size}) "
            f"fibers (ring={ring_fiber}, uly={uly_fiber})."
        )


def validate_ring_mesh_groups(outer_size: int, ring_size: int, uly_size: int) -> None:
    """Checks that upstream ring/Ulysses/CFG groups match the rank-aligned mesh."""
    if ring_size <= 1 or not torch.distributed.is_initialized():
        return
    from vllm_omni.diffusion.distributed import parallel_state as ps

    if getattr(ps, "_SP", None) is None:
        return
    _validate_ring_mesh_ranks_cached(outer_size, ring_size, uly_size)


class TpuSDPAImpl(SDPAImpl):
    """TPU implementation of SDPA attention for diffusion models."""

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: Any | None = None,
    ) -> torch.Tensor:
        # ---------------------------------------------------------------------
        # TODO: Remove the math-backend pin, and its canary
        # test_torch_tpu_still_misreads_query_broadcast_attn_mask, once the
        # pinned torch_tpu release has the fix for
        # google-pytorch/torch_tpu#5677 (on torch_tpu main, not in 0.2.0).
        #
        # Problem: torch_tpu 0.2.0's default SDPA lowering, its flash kernel,
        #   misreads an attn_mask of size 1 along the query dim, such as a
        #   (B, 1, 1, K) or (B, H, 1, K) key-padding mask, bool or additive.
        #   The output is wrong even for a mask that keeps every key, and NaN
        #   for some shapes. A mask with a full query dim is read correctly.
        # Fix: (B, 1, 1, K) key-padding masks — along with 1D [K], 2D [B, K]
        #   (reshaped to [B, 1, 1, K]), and any 3D/4D mask with shape[-2] == 1
        #   — now take the SDPBackend.MATH path, which on torch_tpu selects
        #   the StableHLO SDPA lowering (not ATen math). This path materializes
        #   the full [B, H, Sq, Sk] scores, so an OOM or slowdown on long
        #   LTX-2/Wan sequences can be traced to this pin.
        # Effect: masked calls match a float64 reference. Before, LTX-2 under
        #   Ulysses, which pads the audio latents to a multiple of the SP size
        #   and sends a key-padding mask to audio self-attention and
        #   audio-to-video attention, got a NaN row from audio-to-video
        #   attention at per-rank batch >= 2 (LTX-2.3 multi-guidance at
        #   CFG-parallel 2): blank video and NaN audio. At batch 1 the audio
        #   was finite but wrong.
        # ---------------------------------------------------------------------
        mask = attn_metadata.attn_mask if attn_metadata is not None else None
        query_broadcast_mask = mask is not None and (
            mask.ndim < 3 or mask.shape[-2] == 1
        )
        with sdpa_kernel(SDPBackend.MATH) if query_broadcast_mask else nullcontext():
            return self._forward_impl(
                query, key, value, attn_metadata, mask_mode="broadcast_k"
            )


class TpuSDPABackend(SDPABackend):
    """TPU attention backend for diffusion models using PyTorch SDPA."""

    @staticmethod
    def get_name() -> str:
        return "TPU_SDPA"

    @staticmethod
    def get_impl_cls() -> type[TpuSDPAImpl]:
        return TpuSDPAImpl


_flash_attention: Any = None


def _flash_attention_op():
    """Builds the torch custom op wrapping the Pallas kernel (once).

    Not functools.cache: Dynamo ignores that wrapper and re-traces the op
    builder inside compiled DiT forwards (a graph break). After the first
    eager call, Dynamo reads the built op from this global.
    """
    global _flash_attention
    if _flash_attention is None:
        _flash_attention = _build_flash_attention_op()
    return _flash_attention


def _build_flash_attention_op():
    def diffusion_flash_attention(
        q: jax.Array, k: jax.Array, v: jax.Array, scale: float
    ) -> jax.Array:
        return flash_attention_bshd(q, k, v, scale=scale)

    op = pallas.jax_op("pallas::diffusion_flash_attention", diffusion_flash_attention)
    op.register_fake(lambda q, k, v, scale: q.new_empty((*q.shape[:3], v.shape[-1])))
    return op


_flash_attention_kv_len: Any = None


def _flash_attention_kv_len_op():
    """Builds the key-padded variant of the Pallas op (once).

    Not functools.cache: Dynamo ignores that wrapper and re-traces the op
    builder inside compiled DiT forwards (a graph break). After the first
    eager call, Dynamo reads the built op from this global.
    """
    global _flash_attention_kv_len
    if _flash_attention_kv_len is None:
        _flash_attention_kv_len = _build_flash_attention_kv_len_op()
    return _flash_attention_kv_len


def _build_flash_attention_kv_len_op():
    def diffusion_flash_attention_kv_len(
        q: jax.Array, k: jax.Array, v: jax.Array, kv_len: jax.Array, scale: float
    ) -> jax.Array:
        return flash_attention_bshd(q, k, v, scale=scale, kv_len=kv_len)

    op = pallas.jax_op(
        "pallas::diffusion_flash_attention_kv_len", diffusion_flash_attention_kv_len
    )
    op.register_fake(
        lambda q, k, v, kv_len, scale: q.new_empty((*q.shape[:3], v.shape[-1]))
    )
    return op


# AttentionMetadata.extra flag signaling that query already carries
# softmax_scale * log2(e); only TpuFlashAttentionImpl.forward honours it.
Q_PRESCALED_LOG2_KEY = "_tpu_q_prescaled_log2"


class TpuFlashAttentionImpl(TpuSDPAImpl):
    """Pallas flash attention for diffusion transformers on TPU."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Build the ops outside any compiled region.
        self._op = _flash_attention_op()
        self._kv_len_op = _flash_attention_kv_len_op()

    def _key_padding_kv_len(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        attn_metadata: Any | None,
    ) -> torch.Tensor | None:
        """Per-row count of leading real keys for a prefix key-padded call.

        Returns a ``(B,)`` int32 device tensor for non-causal bf16 calls whose
        metadata has ``extra["valid_kv_length"]`` (vLLM-Omni's contiguous valid
        K/V prefix):

        - With ``attn_mask=None`` (``supports_prefix_kv_slicing=True``):
          - Python ``int``: returns ``torch.full((B,), valid_kv_length, int32)``
            when ``valid_kv_length < S_kv`` (and ``None`` when all keys are
            valid so the unmasked Pallas op runs).
          - 1-D ``int32``/``int64`` tensor of shape ``(1,)`` or ``(B,)``:
            returns the clamped ``(B,)`` int32 device tensor directly without
            host synchronization or TorchDynamo int specialization.
        - With a matching ``(B, S_kv)`` boolean ``attn_mask``: returns
          ``attn_mask.sum(-1, dtype=torch.int32)``.

        Returns ``None`` for every other call, which keeps its existing path.
        """
        # ---------------------------------------------------------------------
        # TODO: Revisit this key-padding route once torch_tpu SDPA runs a flash
        # kernel with masks.
        #
        # Upstream: MiniMaxH3Attention._run_packed_attention packs [real, pad]
        # rows (minimax_h3_blocks.py:390-430 at vllm-omni 0.34.0).
        # Setting supports_prefix_kv_slicing=True lets upstream omit the dense
        # [1, S] boolean mask and pass extra["valid_kv_length"] = used only.
        #
        # Problem on TPU: slicing K/V to ``:used`` produces arbitrary unaligned
        # lengths (e.g. used=37737 on row 221, odd) and recompiles across
        # prompt lengths, while falling back to SDPA materializes (S, S)
        # scores (~4 GB/layer).
        #
        # Fix: keep K/V at its static aligned shape and pass valid_kv_length
        # as a scalar-prefetched (B,) int32 tensor to
        # pallas::diffusion_flash_attention_kv_len, masking padding keys
        # in-kernel. Mask+valid_kv_length callers remain supported.
        # ---------------------------------------------------------------------
        if attn_metadata is None:
            return None
        attn_mask = getattr(attn_metadata, "attn_mask", None)
        extra = getattr(attn_metadata, "extra", None)
        if not isinstance(extra, dict) or "valid_kv_length" not in extra:
            return None
        valid_kv_length = extra.get("valid_kv_length")
        batch, kv_seq_len = key.shape[0], key.shape[1]
        if attn_mask is None:
            if valid_kv_length is None:
                return None
            if isinstance(valid_kv_length, torch.Tensor):
                if (
                    valid_kv_length.ndim != 1
                    or valid_kv_length.shape[0] not in (1, batch)
                    or valid_kv_length.dtype not in (torch.int32, torch.int64)
                ):
                    raise ValueError(
                        "valid_kv_length tensor must be 1-D int32/int64 with "
                        f"shape (1,) or ({batch},), got {tuple(valid_kv_length.shape)} "
                        f"({valid_kv_length.dtype})"
                    )
                if self.causal:
                    reason = "causal=True"
                elif query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
                    reason = (
                        f"query.dtype={query.dtype}, key.dtype={key.dtype} "
                        "(requires torch.bfloat16)"
                    )
                else:
                    kv_len = valid_kv_length.to(
                        dtype=torch.int32, device=query.device
                    ).clamp(1, kv_seq_len)
                    if kv_len.shape[0] == 1 and batch > 1:
                        kv_len = kv_len.expand(batch)
                    return kv_len
            elif (
                type(valid_kv_length) is not int
                or not 0 < valid_kv_length <= kv_seq_len
            ):
                raise ValueError(
                    "valid_kv_length must be a Python int within the K/V sequence "
                    "or a 1-D int32/int64 tensor, "
                    f"got {valid_kv_length!r} for kv_seq_len={kv_seq_len}"
                )
            elif self.causal:
                reason = "causal=True"
            elif query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
                reason = (
                    f"query.dtype={query.dtype}, key.dtype={key.dtype} "
                    "(requires torch.bfloat16)"
                )
            elif valid_kv_length == kv_seq_len:
                return None
            else:
                return torch.full(
                    (batch,), valid_kv_length, dtype=torch.int32, device=query.device
                )
        else:
            if not isinstance(attn_mask, torch.Tensor):
                return None
            if self.causal:
                reason = "causal=True"
            elif (
                type(valid_kv_length) is not int
                or not 0 < valid_kv_length <= kv_seq_len
            ):
                reason = (
                    f"invalid valid_kv_length={valid_kv_length!r} "
                    f"(kv_seq_len={kv_seq_len})"
                )
            elif attn_mask.dtype != torch.bool:
                reason = f"attn_mask.dtype={attn_mask.dtype} (requires torch.bool)"
            elif tuple(attn_mask.shape) != (batch, kv_seq_len):
                reason = (
                    f"attn_mask.shape={tuple(attn_mask.shape)} "
                    f"(expected {(batch, kv_seq_len)})"
                )
            elif query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16:
                reason = (
                    f"query.dtype={query.dtype}, key.dtype={key.dtype} "
                    "(requires torch.bfloat16)"
                )
            else:
                return attn_mask.sum(dim=-1, dtype=torch.int32)
        if not torch.compiler.is_compiling():
            logger.warning_once(
                "minimax_h3 patch skipped: flash_attention_kv_len: %s",
                reason,
            )
        return None

    def _slice_prefix_kv_for_sdpa(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: Any | None,
    ) -> tuple[torch.Tensor, torch.Tensor, Any | None]:
        """Honor mask-free ``extra["valid_kv_length"]`` before an SDPA fallback."""
        if self.causal or attn_metadata is None:
            return key, value, attn_metadata
        if getattr(attn_metadata, "attn_mask", None) is not None:
            return key, value, attn_metadata
        extra = getattr(attn_metadata, "extra", None)
        if not isinstance(extra, dict):
            return key, value, attn_metadata
        valid_kv_length = extra.get("valid_kv_length")
        if type(valid_kv_length) is int and 0 < valid_kv_length < key.shape[1]:
            return key[:, :valid_kv_length], value[:, :valid_kv_length], attn_metadata
        if (
            isinstance(valid_kv_length, torch.Tensor)
            and valid_kv_length.ndim == 1
            and valid_kv_length.shape[0] in (1, key.shape[0])
        ):
            kv_len = valid_kv_length.to(dtype=torch.int32, device=key.device).clamp(
                1, key.shape[1]
            )
            if kv_len.shape[0] == 1 and key.shape[0] > 1:
                kv_len = kv_len.expand(key.shape[0])
            key_mask = (
                torch.arange(key.shape[1], device=key.device)[None, :] < kv_len[:, None]
            )
            if is_dataclass(attn_metadata) and not isinstance(attn_metadata, type):
                updated_meta = replace(attn_metadata, attn_mask=key_mask)
            else:
                updated_meta = SimpleNamespace(
                    **{
                        **vars(attn_metadata),
                        "attn_mask": key_mask,
                    }
                )
            return key, value, updated_meta
        return key, value, attn_metadata

    def _sdpa_fallback_reason(
        self,
        dtype: torch.dtype,
        attn_metadata: Any | None,
    ) -> str | None:
        attn_mask = attn_metadata.attn_mask if attn_metadata is not None else None
        # TODO: Revisit this fallback once torch_tpu SDPA lets callers select its
        # flash kernel and supports masks; until then masked, causal and non-bf16
        # calls take PyTorch SDPA.
        if self.causal:
            return "causal=True"
        if attn_mask is not None:
            return "attn_mask is not None"
        if dtype != torch.bfloat16:
            return f"query.dtype={dtype} (requires torch.bfloat16)"
        return None

    def _needs_sdpa_fallback(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        attn_metadata: Any | None,
    ) -> bool:
        reason = self._sdpa_fallback_reason(query.dtype, attn_metadata)
        if reason is None:
            return False
        # Logging inside a compiled DiT forward is a graph break.
        if not torch.compiler.is_compiling():
            logger.warning_once(
                "TpuFlashAttentionImpl falling back to PyTorch SDPA (%s).",
                reason,
            )
        return True

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: Any | None = None,
    ) -> torch.Tensor:
        if query.shape[2] % key.shape[2] != 0:
            # Neither path supports it: vLLM-Omni's SDPA raises the same way.
            raise ValueError(
                f"num_heads ({query.shape[2]}) must be a multiple of "
                f"num_kv_heads ({key.shape[2]})"
            )
        extra = (
            getattr(attn_metadata, "extra", None) if attn_metadata is not None else None
        )
        prescaled = isinstance(extra, dict) and bool(extra.get(Q_PRESCALED_LOG2_KEY))
        eff_scale = 1.0 / LOG2_E if prescaled else self.softmax_scale
        kv_len = self._key_padding_kv_len(query, key, attn_metadata)
        if kv_len is not None:
            if not torch.compiler.is_compiling():
                logger.info_once("minimax_h3 patch installed: flash_attention_kv_len")
            return self._kv_len_op(query, key, value, kv_len, eff_scale)
        if self._needs_sdpa_fallback(query, key, attn_metadata):
            if prescaled:
                raise RuntimeError(
                    "Q_PRESCALED_LOG2_KEY was set on a call that fell back to "
                    "SDPA; keep rope._q_prescale_factor in sync with "
                    "_needs_sdpa_fallback."
                )
            key, value, attn_metadata = self._slice_prefix_kv_for_sdpa(
                key, value, attn_metadata
            )
            return super().forward(query, key, value, attn_metadata)
        return self._op(query, key, value, eff_scale)


class TpuFlashAttentionBackend(SDPABackend):
    """TPU diffusion attention backend using a Pallas flash kernel."""

    supports_prefix_kv_slicing: bool = True

    @staticmethod
    def get_name() -> str:
        return "TPU_FLASH_ATTN"

    @staticmethod
    def get_impl_cls() -> type[TpuFlashAttentionImpl]:
        return TpuFlashAttentionImpl


_NON_TPU_FLASH_BACKEND_PREFS = frozenset(
    {"sdpa", "tpu_sdpa", "torch_sdpa", "rainfusion_attn"}
)


def uses_tpu_flash_diffusion_backend(backend_name: str | None) -> bool:
    """Whether ``backend_name`` selects the TPU Pallas flash attention path."""
    return (
        backend_name is None
        or str(backend_name).lower() not in _NON_TPU_FLASH_BACKEND_PREFS
    )


@functools.cache
def _ring_ulysses_attention_op(
    outer_size: int,
    ring_size: int,
    uly_size: int,
    fuse_ulysses: bool,
):
    """Builds the torch custom op wrapping the 2D Ring-Ulysses Pallas kernel."""
    validate_ring_mesh_groups(outer_size, ring_size, uly_size)
    mesh = pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec = PartitionSpec("batch", "ring", "uly", None, None, None, None)
    uly_axis = "uly" if fuse_ulysses else None

    def _body(q: jax.Array, k: jax.Array, v: jax.Array, scale: float) -> jax.Array:
        out = ring_ulysses_flash_attention_bshd(
            q[0, 0, 0],
            k[0, 0, 0],
            v[0, 0, 0],
            ring_axis="ring",
            uly_axis=uly_axis,
            scale=scale,
        )
        return out[None, None, None]

    def _fn(q: jax.Array, k: jax.Array, v: jax.Array, scale: float) -> jax.Array:
        return jax.shard_map(
            functools.partial(_body, scale=scale),
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )(q, k, v)

    mode = "ring_ulysses" if fuse_ulysses else "ring"
    op_name = f"pallas::diffusion_{mode}_attn_{outer_size}_{ring_size}_{uly_size}"
    # jax_op's stub types partition specs as tuple[tuple[str, ...], ...].
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        op_name,
        _fn,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec, None),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda q, k, v, scale: q.new_empty((*q.shape[:6], v.shape[-1])))
    return op


def tpu_ring_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None,
    *,
    ring_size: int,
    uly_size: int = 1,
    outer_size: int | None = None,
    fuse_ulysses: bool = False,
) -> torch.Tensor:
    """Runs 1D ring or fused 2D Ring-Ulysses flash attention on TPU."""
    if query.shape[2] % key.shape[2] != 0:
        raise ValueError(
            f"num_heads ({query.shape[2]}) must be a multiple of "
            f"num_kv_heads ({key.shape[2]})"
        )
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    if outer_size is None:
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else ring_size * uly_size
        )
        outer_size = max(1, world_size // (ring_size * uly_size))
    fuse = bool(fuse_ulysses and uly_size > 1)
    op = _ring_ulysses_attention_op(outer_size, ring_size, uly_size, fuse)
    q = query.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    k = key.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    v = value.contiguous().unsqueeze(0).unsqueeze(0).unsqueeze(0)
    out = op(q, k, v, float(scale))
    return out.reshape(*query.shape[:3], value.shape[-1])


def can_run_tpu_ring_attention(
    ring_runner: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_metadata: Any | None,
    *,
    causal: bool = False,
) -> bool:
    """Whether a RingParallelAttention call fits the TPU Pallas ring kernel."""
    pref = getattr(ring_runner, "attn_backend_pref", None)
    if not uses_tpu_flash_diffusion_backend(pref):
        return False
    if (
        causal
        or query.dtype != torch.bfloat16
        or key.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
        or query.ndim != 4
        or key.ndim != 4
        or value.ndim != 4
    ):
        return False
    if (
        key.shape[2] <= 0
        or query.shape[2] % key.shape[2] != 0
        or key.shape[2] != value.shape[2]
        or query.shape[-1] != key.shape[-1]
        or value.shape[-1] % 8 != 0
    ):
        return False
    if attn_metadata is not None:
        if (
            getattr(attn_metadata, "attn_mask", None) is not None
            or getattr(attn_metadata, "joint_query", None) is not None
            or getattr(attn_metadata, "joint_key", None) is not None
            or getattr(attn_metadata, "joint_value", None) is not None
        ):
            return False
        extra = getattr(attn_metadata, "extra", None) or {}
        if (
            extra.get("valid_kv_length") is not None
            or extra.get("gate_compress") is not None
            or extra.get("kv_cache_dtype") not in (None, "float")
        ):
            return False
    sp_group = getattr(ring_runner, "_sp_group", None)
    return int(getattr(sp_group, "ring_world_size", 0)) >= 1


def can_fuse_tpu_ring_ulysses(
    attn_layer: Any,
    strategy: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_metadata: Any | None,
) -> bool:
    """Whether an Attention forward call can fuse Ulysses all-to-all with Ring."""
    ring_runner = getattr(attn_layer, "ring_runner", None)
    if not getattr(attn_layer, "use_ring", False) or ring_runner is None:
        return False
    if get_ulysses_mode(default="strict") != "strict":
        return False
    if (
        strategy is getattr(attn_layer, "_no_parallel_strategy", None)
        or getattr(strategy, "name", None) != "ulysses"
        or getattr(attn_layer, "_explicit_cross_contract", False)
        or attn_layer.is_paged_kv_active()
    ):
        return False
    skip = getattr(getattr(attn_layer, "attention", None), "skip", None)
    if skip is not None and getattr(skip, "configured", False):
        return False
    if (
        getattr(strategy, "_scatter_idx", 2) != 2
        or getattr(strategy, "_gather_idx", 1) != 1
    ):
        return False
    sp_group = getattr(ring_runner, "_sp_group", None)
    uly_size = int(getattr(sp_group, "ulysses_world_size", 1))
    if (
        uly_size <= 1
        or query.shape[2] % uly_size != 0
        or key.shape[2] % uly_size != 0
        or value.shape[2] % uly_size != 0
        or (query.shape[2] // uly_size) % (key.shape[2] // uly_size) != 0
    ):
        return False
    return can_run_tpu_ring_attention(
        ring_runner,
        query,
        key,
        value,
        attn_metadata,
        causal=bool(getattr(attn_layer, "causal", False)),
    )


_SPARSE_LANES = 128
_block_sparse_attention: Any = None


def _block_sparse_attention_op():
    """Builds the torch custom op wrapping the Pallas block-sparse kernel (once).

    Not functools.cache: Dynamo ignores that wrapper and re-traces the op
    builder inside compiled DiT forwards (a graph break). After the first
    eager call, Dynamo reads the built op from this global.
    """
    global _block_sparse_attention
    if _block_sparse_attention is None:
        _block_sparse_attention = _build_block_sparse_attention_op()
    return _block_sparse_attention


def _build_block_sparse_attention_op():
    from vllm_omni_torchtpu.kernels.diffusion_attention.block_sparse import (
        block_sparse_attention_bshd,
    )

    def diffusion_block_sparse_attention(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        kv_len: jax.Array,
        scale: float,
        prefix_blocks: int,
        block: int,
        max_density: float,
        tau: float,
        sink_stride: int,
    ) -> jax.Array:
        return block_sparse_attention_bshd(
            q,
            k,
            v,
            scale=scale,
            valid_len=kv_len,
            prefix_tokens=prefix_blocks * block,
            block=block,
            max_density=max_density,
            tau=tau,
            sink_stride=sink_stride,
        )

    op = pallas.jax_op(
        "pallas::diffusion_block_sparse_attention",
        diffusion_block_sparse_attention,
    )
    op.register_fake(
        lambda q, k, v, kv_len, *_args: q.new_empty((*q.shape[:3], v.shape[-1]))
    )
    return op


_ACTIVE_BLOCK_SPARSE_IMPLS: WeakSet[TpuBlockSparseAttentionImpl] = WeakSet()


def _try_extract_layer_index(prefix: str) -> int | None:
    if not prefix:
        return None
    try:
        return extract_layer_index(prefix)
    except (AssertionError, ValueError):
        return None


def _extract_prefix_tokens(video_layout: Any) -> int:
    """Return the leading dense prefix length from a VideoTokenLayout."""
    if video_layout is None:
        return 0
    spans = getattr(video_layout, "video_spans", None)
    if spans:
        for span in reversed(spans):
            if getattr(span, "role", None) == "target":
                return int(span.start)
        return 0
    prefix_len = getattr(video_layout, "prefix_len", None)
    return int(prefix_len) if prefix_len is not None else 0


def refresh_block_sparse_step_gates(
    step_idx: int | None,
    total_steps: int | None,
) -> None:
    """Update per-layer boolean step gates outside ``torch.compile`` regions."""
    for impl in tuple(_ACTIVE_BLOCK_SPARSE_IMPLS):
        impl._update_step_gate(step_idx, total_steps)


class TpuBlockSparseAttentionImpl(TpuFlashAttentionImpl):
    """Opt-in Pallas block-sparse FlashAttention for diffusion DiTs on TPU."""

    sparse_call_count: int = 0
    dense_call_count: int = 0

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: Mapping[str, Any] | None = None,
        role: str = "self",
        **extra_impl_args: Any,
    ) -> None:
        from vllm_omni.diffusion.data import (
            BlockSparseSpec,
            parse_kv_cache_skip_selector,
        )

        super().__init__(
            num_heads=num_heads,
            head_size=head_size,
            softmax_scale=softmax_scale,
            causal=causal,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
            qkv_layout=qkv_layout,
            backend_kwargs=None,
            role=role,
            **extra_impl_args,
        )
        bk = dict(backend_kwargs or {})
        default_spec = BlockSparseSpec()
        self.prefix = prefix
        self.role = role
        self.layer_index = _try_extract_layer_index(prefix)

        raw_sparsity = bk.get("sparsity")
        self.sparsity = (
            float(raw_sparsity)
            if raw_sparsity is not None
            else float(default_spec.sparsity)
        )
        if not 0.0 <= self.sparsity < 1.0:
            raise ValueError(
                "TpuBlockSparseAttention sparsity must be in [0, 1), "
                f"got {self.sparsity}"
            )
        self.max_density = 1.0 - self.sparsity

        raw_start_step = bk.get("start_step")
        self.start_step = (
            int(raw_start_step)
            if raw_start_step is not None
            else int(default_spec.start_step)
        )
        if self.start_step < 0:
            raise ValueError(
                f"TpuBlockSparseAttention start_step must be >= 0, "
                f"got {self.start_step}"
            )

        raw_end_step = bk.get("end_step")
        self.end_step = (
            int(raw_end_step)
            if raw_end_step is not None
            else int(default_spec.end_step)
        )
        if self.end_step < 0:
            raise ValueError(
                f"TpuBlockSparseAttention end_step must be >= 0, got {self.end_step}"
            )

        raw_precision = bk.get("precision")
        if raw_precision is not None and str(raw_precision) != default_spec.precision:
            logger.warning_once(
                "TpuBlockSparseAttentionImpl runs in %s; ignoring requested "
                "block_sparse precision=%r.",
                default_spec.precision,
                raw_precision,
            )

        parsed_skip = parse_kv_cache_skip_selector(bk.get("skip_layers"))
        self.skip_layers: frozenset[int] = frozenset(parsed_skip or ())

        raw_block = bk.get("block_size")
        self._explicit_block_size = raw_block is not None
        self.block_size = int(raw_block) if raw_block is not None else 1024
        if self.block_size <= 0 or self.block_size % _SPARSE_LANES != 0:
            raise ValueError(
                f"block_size must be a positive multiple of {_SPARSE_LANES}, "
                f"got {self.block_size}"
            )
        self.tau = float(bk.get("tau", 1.0))
        raw_stride = bk.get("sink_stride")
        self._explicit_sink_stride = raw_stride is not None
        self.sink_stride = (
            int(raw_stride)
            if raw_stride is not None
            else max(4, 8192 // self.block_size)
        )

        self._layer_permanently_dense = (
            self.causal
            or self.sparsity <= 0.0
            or (self.role != "self")
            or (self.layer_index is not None and self.layer_index in self.skip_layers)
        )
        self._sparse_step_active = (
            not self._layer_permanently_dense
            and self.start_step == 0
            and self.end_step == 0
        )
        # Build the op outside any compiled region.
        self._sparse_op = _block_sparse_attention_op()
        _ACTIVE_BLOCK_SPARSE_IMPLS.add(self)

    def _update_step_gate(
        self,
        step_idx: int | None,
        total_steps: int | None,
    ) -> None:
        if self._layer_permanently_dense:
            self._sparse_step_active = False
            return
        if step_idx is None:
            self._sparse_step_active = self.start_step == 0 and self.end_step == 0
            return
        if step_idx < self.start_step:
            self._sparse_step_active = False
            return
        if self.end_step > 0 and (
            total_steps is None or step_idx >= total_steps - self.end_step
        ):
            self._sparse_step_active = False
            return
        self._sparse_step_active = True

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: Any | None = None,
    ) -> torch.Tensor:
        raw_extra = (
            getattr(attn_metadata, "extra", None) if attn_metadata is not None else None
        )
        if isinstance(raw_extra, dict) and raw_extra.get(Q_PRESCALED_LOG2_KEY):
            raise RuntimeError(
                "Q_PRESCALED_LOG2_KEY is not supported by TpuBlockSparseAttentionImpl"
            )
        if query.shape[2] % key.shape[2] != 0:
            raise ValueError(
                f"num_heads ({query.shape[2]}) must be a multiple of "
                f"num_kv_heads ({key.shape[2]})"
            )
        attn_mask = attn_metadata.attn_mask if attn_metadata is not None else None
        extra = raw_extra if raw_extra else None
        batch, seq_len = query.shape[0], query.shape[1]
        valid_len_int: int | None = seq_len
        kv_len_tensor: torch.Tensor | None = None
        prefix_tokens = 0
        eff_max_density = self.max_density
        if extra is not None:
            raw_valid = extra.get("valid_kv_length")
            if raw_valid is not None:
                if isinstance(raw_valid, torch.Tensor):
                    if (
                        raw_valid.ndim != 1
                        or raw_valid.shape[0] not in (1, batch)
                        or raw_valid.dtype not in (torch.int32, torch.int64)
                    ):
                        raise ValueError(
                            "valid_kv_length tensor must be 1-D int32/int64 with "
                            f"shape (1,) or ({batch},), got {tuple(raw_valid.shape)} "
                            f"({raw_valid.dtype})"
                        )
                    valid_len_int = None
                    kv_len_tensor = raw_valid.to(
                        dtype=torch.int32, device=query.device
                    ).clamp(1, key.shape[1])
                    if kv_len_tensor.shape[0] == 1 and batch > 1:
                        kv_len_tensor = kv_len_tensor.expand(batch)
                elif type(raw_valid) is int:
                    if not 0 < raw_valid <= key.shape[1]:
                        raise ValueError(
                            "valid_kv_length must be within the K/V sequence, "
                            f"got {raw_valid} for length {key.shape[1]}"
                        )
                    valid_len_int = raw_valid
                else:
                    raise ValueError(
                        "valid_kv_length must be a Python integer or 1-D int32 tensor"
                    )
            prefix_cap = valid_len_int if valid_len_int is not None else seq_len
            raw_prefix = extra.get("prefix_tokens")
            if type(raw_prefix) is int:
                prefix_tokens = max(0, min(raw_prefix, prefix_cap))
            else:
                video_layout = (
                    getattr(attn_metadata, "video_layout", None)
                    if attn_metadata is not None
                    else None
                )
                prefix_tokens = max(
                    0, min(_extract_prefix_tokens(video_layout), prefix_cap)
                )
            h3_sparsity = extra.get("vsa_h3_sparsity")
            if h3_sparsity is not None:
                eff_max_density = 1.0 - float(h3_sparsity)
        elif attn_metadata is not None:
            video_layout = getattr(attn_metadata, "video_layout", None)
            prefix_tokens = max(0, min(_extract_prefix_tokens(video_layout), seq_len))

        eff_block = (
            self.block_size
            if self._explicit_block_size
            else (2048 if seq_len >= 16384 else 1024)
        )
        eff_stride = (
            self.sink_stride
            if self._explicit_sink_stride
            else (8 if eff_block >= 1024 else max(4, 8192 // eff_block))
        )
        len_for_gate = valid_len_int if valid_len_int is not None else seq_len

        can_sparse = (
            self._sparse_step_active
            and not self._layer_permanently_dense
            and attn_mask is None
            and query.dtype == torch.bfloat16
            and key.dtype == torch.bfloat16
            and value.dtype == torch.bfloat16
            and query.shape[1] == key.shape[1]
            and query.shape[-1] % _SPARSE_LANES == 0
            and len_for_gate > 3 * eff_block
            and eff_max_density < 1.0
        )
        if not can_sparse:
            if not torch.compiler.is_compiling():
                TpuBlockSparseAttentionImpl.dense_call_count += 1
            return super().forward(query, key, value, attn_metadata)

        if kv_len_tensor is None:
            assert valid_len_int is not None
            kv_len_tensor = torch.full(
                (batch,), valid_len_int, dtype=torch.int32, device=query.device
            )
        prefix_blocks = (
            (prefix_tokens + eff_block - 1) // eff_block if prefix_tokens > 0 else 0
        )

        if not torch.compiler.is_compiling():
            TpuBlockSparseAttentionImpl.sparse_call_count += 1
        return self._sparse_op(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            kv_len_tensor,
            float(self.softmax_scale),
            int(prefix_blocks),
            int(eff_block),
            float(eff_max_density),
            float(self.tau),
            int(eff_stride),
        )


class TpuBlockSparseAttentionBackend(SDPABackend):
    """TPU diffusion block-sparse attention backend using Pallas (opt-in)."""

    supports_prefix_kv_slicing: bool = True

    @staticmethod
    def get_name() -> str:
        return "TPU_BLOCK_SPARSE"

    @staticmethod
    def get_impl_cls() -> type[TpuBlockSparseAttentionImpl]:
        return TpuBlockSparseAttentionImpl
