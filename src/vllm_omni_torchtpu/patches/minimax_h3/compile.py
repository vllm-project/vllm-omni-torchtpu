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
"""Regional torch.compile TPU patches for vLLM-Omni MiniMax-H3."""

from __future__ import annotations

from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.patches.minimax_h3.compat import (
    PIPELINE_MODULE,
    _is_tpu,
    _loaded_module,
)

logger = init_logger(__name__)

BLOCKS_MODULE = "vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks"
TRANSFORMER_MODULE = "vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer"


def disable_tpu_adaln_cache(model: Any) -> list[tuple[Any, str, Any]]:
    """Detach ``ExactProjectionCache`` on a TPU DiT before ``torch.compile``.

    When AdaLN weight offload and prebuilt offline sidecars are inactive,
    clearing ``adaln_cache`` lets ``MiniMaxH3AdalnProj.forward`` run
    ``self._project(t_emb)`` directly instead of crossing the
    ``@torch.compiler.disable`` ``_project_cached`` boundary in every block
    (``minimax_h3_blocks.py:736-751`` at vllm-omni 0.34.0).

    Returns ``(obj, attr_name, previous_value)`` entries so callers can restore
    them atomically if compile setup fails.
    """
    adaln_cache = getattr(model, "adaln_cache", None)
    if (
        adaln_cache is None
        or getattr(model, "_adaln_offload", False)
        or getattr(adaln_cache, "sidecar", None) is not None
    ):
        return []
    saved: list[tuple[Any, str, Any]] = [(model, "adaln_cache", adaln_cache)]
    model.adaln_cache = None
    modules_fn = getattr(model, "modules", None)
    if callable(modules_fn):
        for submod in modules_fn():
            if getattr(submod, "_adaln_cache", None) is adaln_cache:
                saved.append((submod, "_adaln_cache", adaln_cache))
                submod._adaln_cache = None
    return saved


def restore_tpu_adaln_cache(saved: list[tuple[Any, str, Any]]) -> None:
    """Restore ``adaln_cache`` attributes cleared by ``disable_tpu_adaln_cache``."""
    for obj, attr, value in reversed(saved):
        setattr(obj, attr, value)


def _resolve_attention_metadata_cls(module: Any) -> Any:
    cls = getattr(module, "AttentionMetadata", None)
    if cls is not None:
        return cls
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

    return AttentionMetadata


def patch_packed_attention_compile_through() -> bool:
    """Wrap ``MiniMaxH3Attention._run_packed_attention`` without ``compiler.disable``.

    Upstream decorates ``_run_packed_attention`` with
    ``@torch.compiler.disable`` (``minimax_h3_blocks.py:340-476`` at
    vllm-omni 0.34.0) because GPU/NPU varlen and slicing attention kernels
    are intentionally opaque eager islands. Under TorchTPU's
    ``VLLM_OMNI_COMPILE=regional`` SPMD-safe compile, crossing
    ``@torch.compiler.disable`` inside an ``spmd_safe`` region fails with a
    graph break and falls back to eager. When compiling on TPU for
    single-request local or Ulysses attention with a
    ``supports_prefix_kv_slicing`` backend (``TpuFlashAttentionBackend`` or
    ``TpuBlockSparseAttentionBackend``), this wrapper reads the valid K/V
    prefix length from ``cu_seqlens[1:2]`` as a 1-D ``int32`` device tensor
    (so TorchDynamo ``dynamic=False`` never specializes on the host
    ``max_seqlen`` integer and distinct prompt lengths sharing ``packed_total``
    reuse one compiled graph), builds mask-free
    ``AttentionMetadata(extra={"valid_kv_length": valid_kv_len},
    video_layout=video_layout)``, and calls ``self.attention(...)`` directly
    inside the traced graph so ``pallas::diffusion_flash_attention_kv_len`` (or
    the block-sparse op) and Ulysses collectives compile as one block region.

    Eager calls and all non-matching paths (multi-request batches, ring
    attention, VDN/VSA, non-TPU devices) delegate unchanged to the original
    method.
    """
    # -------------------------------------------------------------------------
    # TODO: Revisit this TPU-only compile-through wrapper if vLLM-Omni adds a
    # backend capability for compiled packed attention with device-tensor
    # prefix lengths.
    #
    # Why this stays TPU-only (no paired vllm-omni PR): upstream intentionally
    # marks MiniMaxH3Attention._run_packed_attention with @torch.compiler.disable
    # for CUDA/NPU varlen/slicing backends that consume host ints and opaque
    # C++ kernels. Only TorchTPU's static-shape spmd_safe regional compiler
    # requires 0 graph breaks across attention + Ulysses collectives and
    # consumes valid_kv_length as a (1,) int32 device tensor sliced from
    # cu_seqlens[1:2].
    # -------------------------------------------------------------------------
    module = None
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
            module = candidate_module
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
                "minimax_h3 patch skipped: patch_packed_attention_compile_through: "
                "MiniMaxH3Attention not found in %s",
                searched_desc,
            )
        else:
            logger.debug(
                "Skipping MiniMax-H3 packed-attention compile patch: "
                "%s and %s are not loaded.",
                BLOCKS_MODULE,
                TRANSFORMER_MODULE,
            )
        return False
    if "_tpu_orig_run_packed_attention" in cls.__dict__:
        return False
    orig_run_packed_attention = getattr(cls, "_run_packed_attention", None)
    if not callable(orig_run_packed_attention):
        logger.warning(
            "minimax_h3 patch skipped: patch_packed_attention_compile_through: "
            "_run_packed_attention is not callable on %s.MiniMaxH3Attention",
            found_name,
        )
        return False

    attn_metadata_cls = _resolve_attention_metadata_cls(module)
    ring_is_active = getattr(module, "_ring_sequence_parallel_is_active", None)
    if not callable(ring_is_active):
        other_name = (
            TRANSFORMER_MODULE if found_name == BLOCKS_MODULE else BLOCKS_MODULE
        )
        other_mod = _loaded_module(other_name)
        ring_is_active = getattr(other_mod, "_ring_sequence_parallel_is_active", None)

    # Intentionally omit @functools.wraps(orig_run_packed_attention): the
    # upstream method carries @torch.compiler.disable, and copying its
    # __dict__ would disable Dynamo tracing on this wrapper too.
    def _run_packed_attention(
        self: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int,
        num_requests: int = 1,
        video_layout: Any = None,
        vsa_prefix_segments: tuple[int, ...] = (),
        gate_compress: torch.Tensor | None = None,
        vdn_window: Any = None,
        **extra_kwargs: Any,
    ) -> torch.Tensor:
        if torch.compiler.is_compiling():
            attn_layer = getattr(self, "attention", None)
            effective_fn = getattr(attn_layer, "effective_attention", None)
            if callable(effective_fn):
                attn_backend = effective_fn()[1]
            else:
                attn_backend = getattr(attn_layer, "attn_backend", None)
            use_ring = (
                bool(ring_is_active(attn_layer))
                if callable(ring_is_active) and attn_layer is not None
                else False
            )
            if (
                _is_tpu(q)
                and attn_layer is not None
                and num_requests == 1
                and extra_kwargs.get("reference_kv_state") is None
                and not extra_kwargs.get("reference_kv_compact", False)
                and gate_compress is None
                and vdn_window is None
                and not use_ring
                and attn_backend is not None
                and getattr(attn_backend, "supports_prefix_kv_slicing", False)
                and isinstance(packed_total, int)
                and packed_total > 0
                and isinstance(cu_seqlens, torch.Tensor)
                and cu_seqlens.ndim == 1
                and cu_seqlens.shape[0] >= 2
            ):
                # Slice valid K/V length from cu_seqlens as a device int32
                # tensor without reading host max_seqlen so Dynamo dynamic=False
                # reuses one compiled graph across prompt lengths.
                valid_kv_len = (
                    cu_seqlens[1:2]
                    .to(device=q.device, dtype=torch.int32)
                    .clamp(1, packed_total)
                )
                extra: dict[str, Any] = {"valid_kv_length": valid_kv_len}
                vsa_sparsity = getattr(self, "vsa_sparsity", None)
                if vsa_sparsity is not None:
                    extra["vsa_h3_sparsity"] = vsa_sparsity
                metadata = attn_metadata_cls(
                    attn_mask=None,
                    packed_padding=None,
                    extra=extra,
                    video_layout=video_layout,
                )
                return attn_layer(
                    q.unsqueeze(0),
                    k.unsqueeze(0),
                    v.unsqueeze(0),
                    metadata,
                ).squeeze(0)
        return orig_run_packed_attention(
            self,
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            packed_total=packed_total,
            num_requests=num_requests,
            video_layout=video_layout,
            vsa_prefix_segments=vsa_prefix_segments,
            gate_compress=gate_compress,
            vdn_window=vdn_window,
            **extra_kwargs,
        )

    cls._tpu_orig_run_packed_attention = orig_run_packed_attention
    cls._run_packed_attention = _run_packed_attention
    logger.info("minimax_h3 patch installed: patch_packed_attention_compile_through")
    return True
