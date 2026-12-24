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
"""TPU patch: batched Qwen2.5-VL vision window attention with host lengths."""

from __future__ import annotations

import functools
import hashlib
import inspect
import textwrap
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_QWEN2_5_VL_WINDOW_ATTN_PATCHED = "_tpu_qwen2_5_vl_window_attn_patched"
# Python tuple of window lengths attached to the device cu_window_seqlens.
_HOST_LENGTHS_ATTR = "_tpu_host_window_lengths"
_ATTN_FORWARD_PARAMS = (
    "self",
    "hidden_states",
    "cu_seqlens",
    "position_embeddings",
    "max_seqlen",
    "kwargs",
)
_WINDOW_INDEX_PARAMS = (
    "grid_thw",
    "spatial_merge_size",
    "window_size",
    "patch_size",
    "kwargs",
)
# SHA-256 of dedented transformers Qwen2_5_VLVisionAttention.forward source
# (verified identical across transformers 5.19.0 and 5.22.2).
_ATTN_FORWARD_SOURCE_SHA256 = (
    "a125083356db88e3784f943b0b17dab0c8ce579f9f4bd492d31b05eba35e57d0"
)


@functools.lru_cache(maxsize=8)
def _window_groups(
    lengths: tuple[int, ...], device: torch.device
) -> tuple[list[tuple[int, int, Any]], torch.Tensor | None]:
    """Group windows by length.

    Returns one (length, num_windows, tokens) entry per distinct length, in
    order of first appearance, where tokens is either the (start, stop) range
    of the group's tokens when they are contiguous or a device index tensor,
    and the device permutation that restores the window order of the
    concatenated group outputs (None when it is the identity).
    """
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    by_length: dict[int, list[int]] = {}
    for window, length in enumerate(lengths):
        by_length.setdefault(length, []).append(window)
    groups = []
    order: list[int] = []
    for length, windows in by_length.items():
        tokens = [t for w in windows for t in range(starts[w], starts[w] + length)]
        if tokens == list(range(tokens[0], tokens[0] + len(tokens))):
            group_tokens: Any = (tokens[0], tokens[0] + len(tokens))
        else:
            group_tokens = torch.tensor(tokens, dtype=torch.long, device=device)
        groups.append((length, len(windows), group_tokens))
        order.extend(tokens)
    if order == list(range(len(order))):
        return groups, None
    inverse = [0] * len(order)
    for position, token in enumerate(order):
        inverse[token] = position
    return groups, torch.tensor(inverse, dtype=torch.long, device=device)


def _take_windows(
    x: torch.Tensor, tokens: Any, num_windows: int, length: int
) -> torch.Tensor:
    """(seq, heads, head_dim) -> (windows, heads, length, head_dim) for one
    group, i.e. upstream's per-window (1, heads, length, head_dim) splits
    stacked along the batch dimension."""
    if isinstance(tokens, tuple):
        x = x[tokens[0] : tokens[1]]
    else:
        x = x.index_select(0, tokens)
    return x.view(num_windows, length, x.shape[1], x.shape[2]).transpose(1, 2)


def _grouped_window_attention(
    module: Any,
    attention_interface: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lengths: tuple[int, ...],
    **kwargs: Any,
) -> torch.Tensor:
    """Attention within each window, one batched call per window length.

    query/key/value are (seq, heads, head_dim); returns (seq, heads, head_dim)
    in token order, like upstream's per-window loop.
    """
    _, num_heads, head_dim = query.shape
    groups, inverse = _window_groups(tuple(lengths), query.device)
    outputs = []
    for length, num_windows, tokens in groups:
        q, k, v = (
            _take_windows(x, tokens, num_windows, length) for x in (query, key, value)
        )
        out = attention_interface(
            module,
            q,
            k,
            v,
            attention_mask=None,
            scaling=module.scaling,
            dropout=0.0 if not module.training else module.attention_dropout,
            is_causal=False,
            **kwargs,
        )[0]
        outputs.append(out.reshape(num_windows * length, num_heads, head_dim))
    out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
    return out if inverse is None else out.index_select(0, inverse)


def _patch_qwen2_5_vl_vision_window_attention() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once transformers' Qwen2_5_VLVisionAttention (transformers
    # 5.19, models/qwen2_5_vl/modeling_qwen2_5_vl.py:314-335) gets the window
    # lengths without a device-to-host sync and batches equal-length windows.
    #
    # Problem: For non-flash attention, every windowed vision block computes
    #   cu_seqlens[1:] - cu_seqlens[:-1] on the device and calls .tolist()
    #   (a device-to-host sync in each of the 28 windowed blocks), then runs
    #   one small attention call per window (~100 windows for a 1024x1024
    #   Qwen-Image-Edit prompt image). The TPU sits idle most of the
    #   text-encoder time.
    # Fix: get_vision_window_index (as called by the Qwen2.5-VL vision tower)
    #   runs on a host copy of grid_thw, which replaces upstream's
    #   grid_thw.tolist() transfer, attaches the host window lengths to the
    #   device cu_window_seqlens and moves it to the device. The vision
    #   attention uses those lengths and runs one batched attention call per
    #   distinct window length (no padding, no mask), gathering and scattering
    #   tokens with host-built indices. Calls without host lengths (the
    #   full-attention blocks, precomputed cu_window_seqlens) and flash
    #   attention run upstream unchanged.
    # -------------------------------------------------------------------------
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as mod

    attn_cls = mod.Qwen2_5_VLVisionAttention
    if getattr(attn_cls.forward, _QWEN2_5_VL_WINDOW_ATTN_PATCHED, False):
        return
    orig_forward = attn_cls.forward
    orig_window_index = mod.get_vision_window_index
    try:
        attn_params = tuple(inspect.signature(orig_forward).parameters)
        index_params = tuple(inspect.signature(orig_window_index).parameters)
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Skipping TPU patch _patch_qwen2_5_vl_vision_window_attention: "
            "could not inspect upstream functions (%s).",
            exc,
        )
        return
    if attn_params != _ATTN_FORWARD_PARAMS or index_params != _WINDOW_INDEX_PARAMS:
        logger.warning(
            "Skipping TPU patch _patch_qwen2_5_vl_vision_window_attention: "
            "signature drifted (attention=%s, window_index=%s).",
            attn_params,
            index_params,
        )
        return
    try:
        forward_src = textwrap.dedent(inspect.getsource(orig_forward))
    except (OSError, TypeError) as exc:
        logger.warning(
            "Skipping TPU patch _patch_qwen2_5_vl_vision_window_attention: "
            "could not read upstream forward source (%s).",
            exc,
        )
        return
    forward_sha256 = hashlib.sha256(forward_src.encode("utf-8")).hexdigest()
    if forward_sha256 != _ATTN_FORWARD_SOURCE_SHA256:
        logger.warning(
            "Skipping TPU patch _patch_qwen2_5_vl_vision_window_attention: "
            "upstream Qwen2_5_VLVisionAttention.forward body drifted "
            "(sha256=%s, expected=%s).",
            forward_sha256,
            _ATTN_FORWARD_SOURCE_SHA256,
        )
        return

    def _get_vision_window_index(
        grid_thw: torch.Tensor,
        spatial_merge_size: int,
        window_size: int,
        patch_size: int,
        kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            kwargs is not None
            and kwargs.get("window_index") is not None
            and kwargs.get("cu_window_seqlens") is not None
        ):
            return orig_window_index(
                grid_thw, spatial_merge_size, window_size, patch_size, kwargs=kwargs
            )
        window_index, cu_window_seqlens = orig_window_index(
            grid_thw.cpu(), spatial_merge_size, window_size, patch_size, kwargs=kwargs
        )
        lengths = tuple((cu_window_seqlens[1:] - cu_window_seqlens[:-1]).tolist())
        cu_window_seqlens = cu_window_seqlens.to(grid_thw.device)
        setattr(cu_window_seqlens, _HOST_LENGTHS_ATTR, lengths)
        return window_index, cu_window_seqlens

    def _forward(
        self: Any,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        lengths = getattr(cu_seqlens, _HOST_LENGTHS_ATTR, None)
        if lengths is None or mod.is_flash_attention_requested(self.config):
            return orig_forward(
                self,
                hidden_states,
                cu_seqlens,
                position_embeddings=position_embeddings,
                max_seqlen=max_seqlen,
                **kwargs,
            )
        # Same projections and rotary embedding as upstream forward.
        seq_length = hidden_states.shape[0]
        query, key, value = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        query, key = mod.apply_rotary_pos_emb_vision(query, key, cos, sin)
        attention_interface = mod.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, mod.eager_attention_forward
        )
        attn_output = _grouped_window_attention(
            self, attention_interface, query, key, value, lengths, **kwargs
        )
        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)

    setattr(_forward, _QWEN2_5_VL_WINDOW_ATTN_PATCHED, True)
    mod.get_vision_window_index = _get_vision_window_index
    attn_cls.forward = _forward
    logger.info(
        "Applied TPU patch: Qwen2.5-VL vision window attention batched by "
        "window length with host-side lengths."
    )
