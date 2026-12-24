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
"""Opt-in Wan2.2 DiT HLO glue eliminations.

Enabled via ``VLLM_OMNI_TPU_WAN_HLO_GLUE=1`` (SP frame-sliced
``patch_embedding``, contiguous shard output, packed ring stats all-reduce)
and ``VLLM_OMNI_TPU_WAN_E2_GAPS_OPT=1`` (persistent RoPE cache and pre-block
flush); both default OFF.
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import os
from typing import Any

import torch
from torch import nn
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

WAN_HLO_GLUE_ENV = "VLLM_OMNI_TPU_WAN_HLO_GLUE"
WAN_E2_GAPS_OPT_ENV = "VLLM_OMNI_TPU_WAN_E2_GAPS_OPT"

_PATCHED = "_tpu_wan_hlo_glue_patched"
_SP_SHARD_PATCHED = "_tpu_wan_hlo_glue_sp_shard_patched"
_ROPE_FIX_META_ATTR = "_tpu_rope_cache_meta"
_PREBLOCK_FLUSH_HOOKED_ATTR = "_tpu_preblock_flush_hooked"


def _e2_gaps_opt_enabled() -> bool:
    raw = os.environ.get(WAN_E2_GAPS_OPT_ENV)
    if raw is None or raw.strip() == "":
        return False
    return raw.strip().lower() not in ("0", "false", "no", "off")


@dataclasses.dataclass(slots=True)
class _PendingPatchEmbed:
    x: torch.Tensor
    orig_conv_forward: Any
    batch: int
    total_tokens: int
    f_dim: int
    h_out: int
    w_out: int
    out_channels: int
    tokens_per_frame: int


_DEFER_MODEL: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "_tpu_wan_hlo_glue_defer_model", default=None
)
_PENDING_PATCH_EMBED: contextvars.ContextVar[_PendingPatchEmbed | None] = (
    contextvars.ContextVar("_tpu_wan_hlo_glue_pending_patch_embed", default=None)
)


def _env_enabled(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def wan_hlo_glue_enabled() -> bool:
    return _env_enabled(WAN_HLO_GLUE_ENV, False)


def _clear_hlo_glue_caches(model: Any) -> None:
    if model is None:
        return
    if hasattr(model, _ROPE_FIX_META_ATTR):
        setattr(model, _ROPE_FIX_META_ATTR, None)
    if getattr(model, "_cached_rope_resolution", None) is not None:
        model._cached_rope_resolution = None
    if getattr(model, "_cached_rope_emb", None) is not None:
        model._cached_rope_emb = None


def _is_patch_conv3d(conv: Any) -> bool:
    if isinstance(conv, nn.Conv3d):
        return True
    return (
        getattr(conv, "num_dim", None) == 3
        and hasattr(conv, "in_channels")
        and hasattr(conv, "out_channels")
        and hasattr(conv, "kernel_size")
        and hasattr(conv, "stride")
        and hasattr(conv, "padding")
        and hasattr(conv, "dilation")
        and hasattr(conv, "groups")
    )


def _can_slice_patch_embed_frames(
    conv: Any, x: torch.Tensor, *, require_tpu: bool = True
) -> bool:
    if not _is_patch_conv3d(conv):
        return False
    if require_tpu and x.device.type != "tpu":
        return False
    if x.ndim != 5 or conv.training or torch.compiler.is_compiling():
        return False
    if conv.groups != 1 or conv.padding != (0, 0, 0) or conv.dilation != (1, 1, 1):
        return False
    kt, kh, kw = conv.kernel_size
    if kt != 1 or tuple(conv.stride) != (1, kh, kw):
        return False
    if kh <= 0 or kw <= 0 or conv.out_channels <= 1:
        return False
    if x.shape[1] != conv.in_channels:
        return False
    return x.shape[3] % kh == 0 and x.shape[4] % kw == 0


def _compute_sp_patch_slice_params(
    total_tokens: int,
) -> tuple[int, int, int, int, int, int, int] | None:
    """Return ring/ulysses slice bounds for global ``total_tokens``."""
    from vllm_omni.diffusion.distributed.parallel_state import (
        get_ring_parallel_rank,
        get_ring_parallel_world_size,
        get_sequence_parallel_world_size,
        get_ulysses_parallel_rank,
        get_ulysses_parallel_world_size,
    )
    from vllm_omni.diffusion.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    from vllm_omni_torchtpu.kernels.megakernels.wan.wan_lane_pad import (
        ring_lane_pad_spec,
        wan_lane_pad_enabled,
    )

    if not is_forward_context_available():
        return None
    world_size = get_sequence_parallel_world_size()
    ring_size = get_ring_parallel_world_size()
    uly_size = get_ulysses_parallel_world_size()
    if (
        world_size <= 1
        or ring_size <= 0
        or uly_size <= 0
        or world_size != ring_size * uly_size
        or total_tokens % ring_size != 0
    ):
        return None

    pad_per_ring = 0
    if wan_lane_pad_enabled():
        _, pad_per_ring = ring_lane_pad_spec(total_tokens, ring_size, uly_size)
    if pad_per_ring == 0 and total_tokens % world_size != 0:
        return None

    ctx = get_forward_context()
    if pad_per_ring > 0 and ctx.sp_original_seq_len not in (None, total_tokens):
        return None

    ring_real = total_tokens // ring_size
    uly_len = (ring_real + pad_per_ring) // uly_size
    r_off = get_ring_parallel_rank() * ring_real
    g_start = r_off + get_ulysses_parallel_rank() * uly_len
    g_end = min(r_off + ring_real, g_start + uly_len)
    valid_len = max(0, g_end - g_start)
    pad_after = uly_len - valid_len
    return ring_size, pad_per_ring, uly_len, g_start, g_end, valid_len, pad_after


def _has_sp_split_hook(model: Any) -> bool:
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    if not getattr(
        sp_hooks.SequenceParallelSplitHook._shard_with_auto_pad,
        _SP_SHARD_PATCHED,
        False,
    ):
        return False
    sp_point = getattr(model, "_sp_shard_point", None)
    registry = getattr(sp_point, "_hook_registry", None)
    hooks = getattr(registry, "_hooks", None)
    if not isinstance(hooks, dict):
        return False
    return any(
        isinstance(h, sp_hooks.SequenceParallelSplitHook) for h in hooks.values()
    )


def _patch_sp_split_hook() -> None:
    from vllm_omni.diffusion.forward_context import get_forward_context
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    split_cls = sp_hooks.SequenceParallelSplitHook
    orig_shard = split_cls._shard_with_auto_pad
    if getattr(orig_shard, _SP_SHARD_PATCHED, False):
        return

    def _hlo_glue_shard_with_auto_pad(
        self: Any, x: torch.Tensor, dim: int, shard_group: str | None
    ) -> torch.Tensor:
        pending = _PENDING_PATCH_EMBED.get()
        if (
            pending is not None
            and dim == 1
            and x.ndim == 3
            and x.shape[0] == pending.batch
            and x.shape[1] == pending.total_tokens
            and x.shape[2] == 1
        ):
            _PENDING_PATCH_EMBED.set(None)
            params = (
                _compute_sp_patch_slice_params(pending.total_tokens)
                if shard_group is None
                else None
            )
            if params is None:
                full = pending.orig_conv_forward(pending.x).flatten(2).transpose(1, 2)
                return orig_shard(self, full, dim, shard_group)

            (
                ring_size,
                pad_per_ring,
                uly_len,
                g_start,
                g_end,
                valid_len,
                pad_after,
            ) = params
            if pad_per_ring > 0:
                ctx = get_forward_context()
                if ctx.sp_original_seq_len is None:
                    ctx.sp_padding_size = pad_per_ring * ring_size
                    ctx.sp_original_seq_len = pending.total_tokens
                    if ring_size > 1:
                        ctx.sp_ring_shard_padded = True

            if valid_len == 0:
                sh = pending.x.new_zeros((pending.batch, uly_len, pending.out_channels))
            else:
                tpf = pending.tokens_per_frame
                f0 = g_start // tpf
                f1 = (g_end + tpf - 1) // tpf
                loc0 = g_start - f0 * tpf
                loc1 = loc0 + valid_len
                sub = pending.x[:, :, f0:f1, :, :].contiguous()
                conv_out = pending.orig_conv_forward(sub)
                tokens = conv_out.flatten(2).transpose(1, 2)
                sh = tokens[:, loc0:loc1, :]
                if pad_after > 0:
                    pad = sh.new_zeros((pending.batch, pad_after, pending.out_channels))
                    sh = torch.cat([sh, pad], dim=1)
                else:
                    # contiguous() is a no-op on batch=1 sequence slices;
                    # clone so LazyTensor/XLA receives a zero-offset standalone
                    # buffer instead of a sliced multi-frame backing tensor.
                    sh = sh.clone(memory_format=torch.contiguous_format)
            return sh.contiguous() if wan_hlo_glue_enabled() else sh
        return orig_shard(self, x, dim, shard_group)

    setattr(_hlo_glue_shard_with_auto_pad, _SP_SHARD_PATCHED, True)
    split_cls._tpu_hlo_glue_orig_shard = orig_shard
    split_cls._shard_with_auto_pad = _hlo_glue_shard_with_auto_pad


def _maybe_wrap_patch_embedding(model: Any) -> None:
    conv = getattr(model, "patch_embedding", None)
    if conv is None or getattr(conv.forward, _PATCHED, False):
        return
    if not _is_patch_conv3d(conv):
        return
    orig_conv_forward = conv.forward

    @functools.wraps(orig_conv_forward)
    def _linear_patch_forward(x: torch.Tensor) -> torch.Tensor:
        if (
            _DEFER_MODEL.get() is model
            and _can_slice_patch_embed_frames(conv, x)
            and _has_sp_split_hook(model)
        ):
            _, kh, kw = conv.kernel_size
            b_sz, _, f_dim, h_dim, w_dim = x.shape
            h_out = h_dim // kh
            w_out = w_dim // kw
            tpf = h_out * w_out
            total_tokens = f_dim * tpf
            if _compute_sp_patch_slice_params(total_tokens) is not None:
                _PENDING_PATCH_EMBED.set(
                    _PendingPatchEmbed(
                        x=x,
                        orig_conv_forward=orig_conv_forward,
                        batch=b_sz,
                        total_tokens=total_tokens,
                        f_dim=f_dim,
                        h_out=h_out,
                        w_out=w_out,
                        out_channels=conv.out_channels,
                        tokens_per_frame=tpf,
                    )
                )
                return x.new_empty((b_sz, 1, f_dim, h_out, w_out))
        return orig_conv_forward(x)

    setattr(_linear_patch_forward, _PATCHED, True)
    conv._tpu_orig_hlo_glue_forward = orig_conv_forward
    conv.forward = _linear_patch_forward


def _rope_resolution_for_hidden_states(
    model: Any, hidden_states: Any
) -> tuple[int, int, int] | None:
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 5:
        return None
    cfg = getattr(model, "config", None)
    patch_size = getattr(cfg, "patch_size", None)
    if patch_size is None or len(patch_size) != 3:
        return None
    p_t, p_h, p_w = int(patch_size[0]), int(patch_size[1]), int(patch_size[2])
    if p_t <= 0 or p_h <= 0 or p_w <= 0:
        return None
    return (
        hidden_states.shape[2] // p_t,
        hidden_states.shape[3] // p_h,
        hidden_states.shape[4] // p_w,
    )


def _maybe_wrap_preblock_flush(model: Any) -> None:
    blocks = getattr(model, "blocks", None)
    start_layer = int(getattr(model, "start_layer", 0))
    if blocks is None or start_layer < 0 or start_layer >= len(blocks):
        return
    first_block = blocks[start_layer]
    if getattr(first_block, _PREBLOCK_FLUSH_HOOKED_ATTR, False):
        return

    def _preblock_flush_hook(_mod: Any, hook_args: tuple[Any, ...]) -> None:
        if not _e2_gaps_opt_enabled() or torch.compiler.is_compiling():
            return
        to_sync = [
            t
            for t in hook_args[:3]
            if isinstance(t, torch.Tensor) and t.device.type == "tpu"
        ]
        if to_sync:
            synchronize_tensors(to_sync, wait=False)

    first_block.register_forward_pre_hook(_preblock_flush_hook)
    setattr(first_block, _PREBLOCK_FLUSH_HOOKED_ATTR, True)


def patch_wan_hlo_glue() -> None:
    """Install opt-in Wan2.2 DiT HLO glue cleanups and SP-local slicing."""
    use_patch_embed = wan_hlo_glue_enabled()
    use_e2_gaps = _e2_gaps_opt_enabled()
    if not (use_patch_embed or use_e2_gaps):
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )

    if use_patch_embed:
        _patch_sp_split_hook()

    if not getattr(WanTransformer3DModel.forward, _PATCHED, False):
        orig_model_forward = WanTransformer3DModel.forward

        @functools.wraps(orig_model_forward)
        def _hlo_glue_model_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            defer = False
            rope_meta: tuple[Any, ...] | None = None
            rope_hit = False
            active_e2_gaps = _e2_gaps_opt_enabled()
            if (
                type(self) is WanTransformer3DModel
                and not self.training
                and not torch.compiler.is_compiling()
            ):
                if use_patch_embed:
                    _maybe_wrap_patch_embedding(self)
                    defer = True
                if active_e2_gaps:
                    res = _rope_resolution_for_hidden_states(self, hidden_states)
                    if res is not None:
                        rope_meta = (
                            res,
                            hidden_states.dtype,
                            str(hidden_states.device),
                        )
                        prev_meta = getattr(self, _ROPE_FIX_META_ATTR, None)
                        if prev_meta is not None and prev_meta != rope_meta:
                            self._cached_rope_resolution = None
                            self._cached_rope_emb = None
                        rope_hit = (
                            getattr(self, "_cached_rope_resolution", None) == res
                            and getattr(self, "_cached_rope_emb", None) is not None
                        )
                    _maybe_wrap_preblock_flush(self)
                elif getattr(self, _ROPE_FIX_META_ATTR, None) is not None:
                    self._cached_rope_resolution = None
                    setattr(self, _ROPE_FIX_META_ATTR, None)

            if not defer:
                out = orig_model_forward(self, *args, **kwargs)
            else:
                tok_model = _DEFER_MODEL.set(self)
                tok_pending = _PENDING_PATCH_EMBED.set(None)
                try:
                    out = orig_model_forward(self, *args, **kwargs)
                finally:
                    _PENDING_PATCH_EMBED.reset(tok_pending)
                    _DEFER_MODEL.reset(tok_model)

            if rope_meta is not None and not rope_hit:
                emb = getattr(self, "_cached_rope_emb", None)
                if emb is not None:
                    self._cached_rope_resolution = rope_meta[0]
                    setattr(self, _ROPE_FIX_META_ATTR, rope_meta)
                    to_sync = [
                        t
                        for t in emb
                        if isinstance(t, torch.Tensor) and t.device.type == "tpu"
                    ]
                    if to_sync:
                        synchronize_tensors(to_sync, wait=False)
            return out

        setattr(_hlo_glue_model_forward, _PATCHED, True)
        WanTransformer3DModel._tpu_orig_hlo_glue_forward = orig_model_forward
        WanTransformer3DModel.forward = _hlo_glue_model_forward  # type: ignore[method-assign]

    if not getattr(WanTransformer3DModel.load_weights, _PATCHED, False):
        orig_load_weights = WanTransformer3DModel.load_weights

        @functools.wraps(orig_load_weights)
        def _clearing_load_weights(self: Any, *args: Any, **kwargs: Any) -> Any:
            res = orig_load_weights(self, *args, **kwargs)
            _clear_hlo_glue_caches(self)
            return res

        setattr(_clearing_load_weights, _PATCHED, True)
        WanTransformer3DModel.load_weights = _clearing_load_weights  # type: ignore[method-assign]

    logger.info(
        "Applied TPU patch: Wan2.2 HLO glue (patch_embed=%s, "
        "rope_cache_fix=%s, preblock_flush=%s).",
        use_patch_embed,
        "persistent" if use_e2_gaps else "off",
        use_e2_gaps,
    )
