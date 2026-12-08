# Copyright 2026 Google LLC
# Copyright 2025 The Qwen team.
# Copyright 2023 The vLLM team.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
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
"""TPU static-shape bucketing patches for Qwen3-Omni Thinker audio and vision encoders.

1. **Audio encoder (``Qwen3OmniMoeAudioEncoder``)**:
   Hooks ``forward_with_encoder_metadata`` using host ``chunk_lengths`` and
   ``aftercnn_lens`` from ``prepare_encoder_metadata`` so both
   ``_process_audio_input`` and ``forward`` split along 128-window boundaries,
   pack into power-of-2 buckets ``(8, 16, 32, 64, 128)``, and execute one
   ``torch.compile(backend="tpu", fullgraph=True, dynamic=False)`` graph each.
2. **Vision encoder (``Qwen3Omni_VisionTransformer``)**:
   Packs consecutive image/video items into ViT passes of at most ``16,384``
   patches, splits larger videos along the frame axis, and pads each pass and
   its ``cu_seqlens`` to a static ``(2048, 4096, 8192, 16384)``-patch bucket.

TODO(https://github.com/vllm-project/vllm-omni/issues/12465): remove once
Omni models expose TPU-compatible audio encoding via ``SupportsEncoderCudaGraph``
and ``MMEncoderManager`` supports native TPU audio and vision bucketing (also
tracked in vllm-project/vllm-omni#7452 and vllm-project/vllm-omni#9566).
"""

from __future__ import annotations

import functools
import itertools
import math
import types
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from vllm.utils.math_utils import cdiv
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

_QWEN3_OMNI_ARCHS = frozenset(
    {
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen3OmniMoeThinkerForConditionalGeneration",
    }
)
# 128 100-frame windows = 1,664 (13 * 128) post-CNN tokens: Pallas FlashAttention
# 128-token block multiple before quadratic 2D masked-tile overhead grows at 256+.
_AUDIO_CHUNK_BUCKETS: tuple[int, ...] = (8, 16, 32, 64, 128)
# Fixed 128-entry int32 buffer (512 B); reserves leading 0 + trailing sentinel.
_CU_SEQLENS_BLOCK_SIZE = 128
_CU_SEQLENS_RESERVED_ENTRIES = 2
_AUDIO_BUCKET_FN_IDS = itertools.count()
# Static ViT patch buckets (512, 1024, 2048, 4096 merged tokens at
# spatial_merge_size=2). In vllm-omni@0.34.0, MMEncoderManager pads/chunks on
# CUDA, but _enable_image_encoder_cudagraph requires _FLASH_BACKENDS, video
# still routes through embed_multimodal -> self.visual, and the default auto
# budget caps at 256 tokens.
_VISION_PATCH_BUCKETS: tuple[int, ...] = (2048, 4096, 8192, 16384)


class _AudioSlice(NamedTuple):
    """Contiguous frame range of an audio clip fitting within one bucket."""

    frame_start: int
    frame_len: int
    num_chunks: int
    valid_tokens: int


def _select_bucket(val: int, buckets: tuple[int, ...], align: int) -> int:
    for b in buckets:
        if val <= b:
            return b
    return cdiv(val, align) * align


def _pad_rows(x: torch.Tensor, target_rows: int) -> torch.Tensor:
    pad = target_rows - x.shape[0]
    if pad <= 0:
        return x
    return F.pad(x, (0, 0, 0, pad))


def _pad_cu_seqlens(
    cu_cpu: list[int], padded_total: int, device: torch.device
) -> torch.Tensor:
    """Pad ``cu_seqlens`` to ``_CU_SEQLENS_BLOCK_SIZE`` with ``padded_total``."""
    pad_len = _CU_SEQLENS_BLOCK_SIZE - len(cu_cpu)
    assert pad_len > 0 or (pad_len == 0 and cu_cpu[-1] == padded_total), (
        f"cu_seqlens length ({len(cu_cpu)}) exceeds {_CU_SEQLENS_BLOCK_SIZE}."
    )
    return torch.tensor(cu_cpu + [padded_total] * pad_len, dtype=torch.int32).to(
        device=device
    )


@functools.cache
def _chunks_per_attn_window(
    n_window_infer: int, window_size: int, max_bucket: int
) -> int:
    """Return CNN chunks per attention window, rejecting misaligned geometries."""
    if n_window_infer <= 0 or n_window_infer % window_size != 0:
        raise ValueError(
            f"n_window_infer ({n_window_infer}) must be a positive multiple "
            f"of 2 * n_window ({window_size})."
        )
    chunks = n_window_infer // window_size
    if max_bucket % chunks != 0:
        raise ValueError(
            f"max_bucket ({max_bucket}) must be divisible by {chunks} "
            "to preserve attention window boundaries."
        )
    max_entries = max_bucket // chunks + _CU_SEQLENS_RESERVED_ENTRIES
    if max_entries > _CU_SEQLENS_BLOCK_SIZE:
        raise ValueError(
            f"{max_bucket}-window clip needs {max_entries} cu_seqlens entries, "
            f"exceeding _CU_SEQLENS_BLOCK_SIZE ({_CU_SEQLENS_BLOCK_SIZE})."
        )
    return chunks


def _tokens_per_chunk(encoder: Any, window_size: int) -> int:
    """Return cached post-CNN token count for one full ``window_size`` chunk."""
    cache = encoder.__dict__.setdefault("_tpu_tokens_per_chunk", {})
    if window_size not in cache:
        cache[window_size] = int(encoder._get_cnn_output_lengths(window_size))
    return cache[window_size]


def _extract_audio_slices(
    chunk_lengths: Sequence[int],
    aftercnn_lens: Sequence[int],
    window_size: int,
    tokens_per_chunk: int,
    max_bucket: int,
) -> tuple[list[_AudioSlice], int]:
    """Validate host metadata and split clips into ``<= max_bucket`` frame slices."""
    chunk_lens = [int(c) for c in chunk_lengths]
    aftercnn_list = [int(a) for a in aftercnn_lens]
    if any(c <= 0 or c > window_size for c in chunk_lens):
        raise ValueError(
            f"chunk_lengths entries must be in [1, {window_size}], got {chunk_lens}."
        )
    if any(a < 0 for a in aftercnn_list):
        raise ValueError(
            f"aftercnn_lens entries must be non-negative, got {aftercnn_list}."
        )

    slices: list[_AudioSlice] = []
    chunk_offset = 0
    frame_offset = 0
    for clip_tokens in aftercnn_list:
        if clip_tokens == 0:
            continue
        num_chunks = cdiv(clip_tokens, tokens_per_chunk)
        clip_chunks = chunk_lens[chunk_offset : chunk_offset + num_chunks]
        if len(clip_chunks) != num_chunks:
            raise ValueError(
                f"chunk_lengths has {len(chunk_lens)} chunks, but aftercnn_lens "
                f"requires at least {chunk_offset + num_chunks} chunks."
            )
        if any(c != window_size for c in clip_chunks[:-1]):
            raise ValueError(
                f"Non-final chunks in clip must equal window_size ({window_size}), "
                f"got {clip_chunks}."
            )
        clip_len = sum(clip_chunks)
        for chunk_start in range(0, num_chunks, max_bucket):
            slice_chunks = min(max_bucket, num_chunks - chunk_start)
            clip_frame_offset = chunk_start * window_size
            clip_token_offset = chunk_start * tokens_per_chunk
            slices.append(
                _AudioSlice(
                    frame_start=frame_offset + clip_frame_offset,
                    frame_len=min(
                        slice_chunks * window_size, clip_len - clip_frame_offset
                    ),
                    num_chunks=slice_chunks,
                    valid_tokens=min(
                        slice_chunks * tokens_per_chunk,
                        clip_tokens - clip_token_offset,
                    ),
                )
            )
        chunk_offset += num_chunks
        frame_offset += clip_len

    if chunk_offset != len(chunk_lens):
        raise ValueError(
            f"chunk_lengths has {len(chunk_lens)} chunks, but aftercnn_lens "
            f"accounted for {chunk_offset} chunks."
        )
    return slices, frame_offset


def _group_slices(
    slices: Sequence[Any], costs: Sequence[tuple[int, int]], max_bucket: int
) -> list[list[Any]]:
    """Greedily pack slices fitting ``max_bucket`` and ``cu_seqlens``."""
    groups: list[list[Any]] = []
    current_group: list[Any] = []
    current_units = 0
    current_cu_entries = _CU_SEQLENS_RESERVED_ENTRIES
    for item, (units, cu_entries) in zip(slices, costs, strict=True):
        if current_group and (
            current_units + units > max_bucket
            or current_cu_entries + cu_entries > _CU_SEQLENS_BLOCK_SIZE
        ):
            groups.append(current_group)
            current_group = []
            current_units = 0
            current_cu_entries = _CU_SEQLENS_RESERVED_ENTRIES
        current_group.append(item)
        current_units += units
        current_cu_entries += cu_entries
    if current_group:
        groups.append(current_group)
    return groups


def _build_bucket_inputs(
    feats_u8_np: np.ndarray,
    dtype: torch.dtype,
    group: Sequence[_AudioSlice],
    window_size: int,
    tokens_per_chunk: int,
    window_aftercnn: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], int]:
    """Pack one slice group into a static bucket tensor and ``cu_seqlens``."""
    mel_bins = feats_u8_np.shape[0]
    elem_size = dtype.itemsize
    row_bytes = window_size * elem_size
    group_chunks = sum(item.num_chunks for item in group)
    bucket_chunks = next(b for b in _AUDIO_CHUNK_BUCKETS if group_chunks <= b)
    # Single-threaded NumPy packing avoids PyTorch OpenMP overhead on small copies.
    # TODO(vllm-project/vllm-omni-torchtpu#72): revisit host-buffer reuse once
    # input_audio_features stays on host (fresh buffers avoid aliasing across
    # async multi-pass uploads).
    padded_np = np.zeros((bucket_chunks, 1, mel_bins, row_bytes), dtype=np.uint8)
    cu_list = [0]
    valid_spans: list[tuple[int, int]] = []
    chunk_offset = 0
    for idx, item in enumerate(group):
        full_chunks, tail_frames = divmod(item.frame_len, window_size)
        if full_chunks:
            start_byte = item.frame_start * elem_size
            padded_np[chunk_offset : chunk_offset + full_chunks, 0] = (
                feats_u8_np[:, start_byte : start_byte + full_chunks * row_bytes]
                .reshape(mel_bins, full_chunks, row_bytes)
                .transpose(1, 0, 2)
            )
        if tail_frames:
            tail_bytes = tail_frames * elem_size
            tail_start_byte = (item.frame_start + full_chunks * window_size) * elem_size
            padded_np[chunk_offset + full_chunks, 0, :, :tail_bytes] = feats_u8_np[
                :, tail_start_byte : tail_start_byte + tail_bytes
            ]
        row_start = chunk_offset * tokens_per_chunk
        row_valid_end = row_start + item.valid_tokens
        row_chunk_end = (chunk_offset + item.num_chunks) * tokens_per_chunk
        if valid_spans and valid_spans[-1][1] == row_start:
            valid_spans[-1] = (valid_spans[-1][0], row_valid_end)
        else:
            valid_spans.append((row_start, row_valid_end))
        cu_list.extend(
            range(row_start + window_aftercnn, row_valid_end, window_aftercnn)
        )
        cu_list.append(row_valid_end)
        # Fence dead tail tokens of a partial chunk before the next packed slice.
        if idx + 1 < len(group) and row_valid_end < row_chunk_end:
            cu_list.append(row_chunk_end)
        chunk_offset += item.num_chunks

    padded_tensor = torch.from_numpy(padded_np).view(dtype).to(device=device)
    cu_seqlens = _pad_cu_seqlens(cu_list, bucket_chunks * tokens_per_chunk, device)
    return padded_tensor, cu_seqlens, valid_spans, bucket_chunks


def _run_static_bucket_pass(
    encoder: Any, padded_feature: torch.Tensor, cu_seqlens: torch.Tensor
) -> torch.Tensor:
    """Execute one static-shape Conv2d + Transformer + MLP pass.

    Copied from upstream ``vllm-omni@0.34.0``
    (``Qwen3OmniMoeAudioEncoder.forward_chunks``) with TPU edits noted inline.
    """
    # TPU: caller passes 4D [batch, 1, freq, time] directly with batch <= max_bucket.
    padded_embed = F.gelu(encoder.conv2d1(padded_feature))
    padded_embed = F.gelu(encoder.conv2d2(padded_embed))
    padded_embed = F.gelu(encoder.conv2d3(padded_embed))
    batch_size, channels, freq_bins, time_steps = padded_embed.size()
    padded_embed = (
        padded_embed.permute(0, 3, 1, 2)
        .contiguous()
        .view(batch_size, time_steps, channels * freq_bins)
    )
    padded_embed, _ = encoder.conv_out(padded_embed)
    # TPU: move positional_embedding explicitly to padded_embed.device and dtype.
    pos_embed = (
        encoder.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
        .unsqueeze(0)
        .to(device=padded_embed.device, dtype=padded_embed.dtype)
    )
    # TPU: flatten static [batch * time, dim] instead of dynamic index_select.
    hidden = (padded_embed + pos_embed).reshape(batch_size * time_steps, -1)
    # TPU: pass max_seqlen=None to avoid host sync inside fullgraph torch.compile.
    for layer in encoder.layers:
        hidden = layer(hidden, cu_seqlens, None)
    hidden, _ = encoder.proj1(encoder.ln_post(hidden))
    hidden, _ = encoder.proj2(encoder.act(hidden))
    return hidden


def _get_compiled_bucket_fn(
    encoder: Any, bucket_chunks: int
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Cache one ``torch.compile(backend="tpu")`` callable with a unique CodeType.

    ``vllm-omni@0.34.0`` gates ``_enable_audio_encoder_cudagraph`` on CUDA with
    a 1-window cap (104 tokens at ``n_window_infer=800``; 52 at ``400``),
    blocking direct ``MMEncoderManager`` reuse.
    """
    cache: dict[
        tuple[int, torch.dtype], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = encoder.__dict__.setdefault("_tpu_compiled_buckets", {})
    key = (bucket_chunks, encoder.dtype)
    compiled_fn = cache.get(key)
    if compiled_fn is None:

        def _bucket_forward(x_in: torch.Tensor, cu_in: torch.Tensor) -> torch.Tensor:
            return _run_static_bucket_pass(encoder, x_in, cu_in)

        fn_id = next(_AUDIO_BUCKET_FN_IDS)
        unique_fn = types.FunctionType(
            _bucket_forward.__code__.replace(
                co_name=f"_audio_bucket_{bucket_chunks}_{fn_id}"
            ),
            _bucket_forward.__globals__,
            name=f"_audio_bucket_{bucket_chunks}",
            closure=_bucket_forward.__closure__,
        )
        compiled_fn = torch.compile(
            unique_fn, backend="tpu", fullgraph=True, dynamic=False
        )
        cache[key] = compiled_fn
    return compiled_fn


def _prepare_audio_encoder_metadata(
    self: Any, feature_lens: Sequence[int] | torch.Tensor
) -> dict[str, list[int]]:
    # Upstream prepare_encoder_metadata also builds valid_index and cu_seqlens
    # and copies both from CPU to TPU via async_tensor_h2d. Our bucketed forward
    # path builds its own fixed-size padded cu_seqlens and slices valid outputs
    # directly, so only compute chunk_lengths and aftercnn_lens on CPU here.
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        _get_feat_extract_output_lengths,
    )

    chunk_size = self.n_window * 2
    chunk_lengths: list[int] = []
    aftercnn_lens: list[int] = []
    for raw_len in torch.as_tensor(feature_lens).tolist():
        length = int(raw_len)
        if length < 0:
            raise ValueError(
                f"feature_lens entries must be non-negative, got {length}."
            )
        if length == 0:
            aftercnn_lens.append(0)
            continue
        num_chunks = cdiv(length, chunk_size)
        chunk_lengths.extend([chunk_size] * (num_chunks - 1))
        chunk_lengths.append(length - chunk_size * (num_chunks - 1))
        aftercnn_lens.append(int(_get_feat_extract_output_lengths(length)))
    return {"chunk_lengths": chunk_lengths, "aftercnn_lens": aftercnn_lens}


def _padded_audio_forward_with_encoder_metadata(
    self: Any, input_features: torch.Tensor, metadata: Mapping[str, Any]
) -> torch.Tensor:
    """Run ``Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata`` in buckets."""
    window_size = self.n_window * 2
    max_bucket = _AUDIO_CHUNK_BUCKETS[-1]
    conv_chunksize = getattr(self, "conv_chunksize", None)
    if conv_chunksize is not None and max_bucket > conv_chunksize:
        raise ValueError(
            f"max_bucket ({max_bucket}) exceeds conv_chunksize ({conv_chunksize})."
        )
    chunks_per_window = _chunks_per_attn_window(
        self.n_window_infer, window_size, max_bucket
    )
    tokens_per_chunk = _tokens_per_chunk(self, window_size)
    slices, total_frames = _extract_audio_slices(
        metadata["chunk_lengths"],
        metadata["aftercnn_lens"],
        window_size,
        tokens_per_chunk,
        max_bucket,
    )
    device = self.device
    dtype = self.dtype
    if not slices:
        return torch.empty((0, self.proj2.output_size), device=device, dtype=dtype)
    if input_features.ndim != 2 or input_features.shape[1] < total_frames:
        raise ValueError(
            f"Expected 2D input_features with >= {total_frames} frames, "
            f"got shape {tuple(input_features.shape)}."
        )

    # TODO(vllm-project/vllm-omni-torchtpu#72): keep input_audio_features on
    # host before audio encoding to eliminate the D2H round-trip.
    cpu_features = input_features.to(device="cpu", dtype=dtype).detach().contiguous()
    feats_u8_np = cpu_features.view(torch.uint8).numpy()
    window_aftercnn = tokens_per_chunk * chunks_per_window
    groups = _group_slices(
        slices,
        [(s.num_chunks, cdiv(s.valid_tokens, window_aftercnn) + 1) for s in slices],
        max_bucket,
    )
    is_tpu = device.type == "tpu"
    use_compiled = is_tpu and not self._tpu_enforce_eager
    outputs: list[torch.Tensor] = []
    for group in groups:
        padded_features, cu_seqlens, valid_spans, bucket_chunks = _build_bucket_inputs(
            feats_u8_np,
            dtype,
            group,
            window_size,
            tokens_per_chunk,
            window_aftercnn,
            device,
        )
        hidden = (
            _get_compiled_bucket_fn(self, bucket_chunks)(padded_features, cu_seqlens)
            if use_compiled
            else _run_static_bucket_pass(self, padded_features, cu_seqlens)
        )
        if is_tpu:
            synchronize_tensors(hidden, wait=False)
        outputs.extend(hidden[start:end] for start, end in valid_spans)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def _patch_audio_encoder(
    encoder_cls: type[Any], *, enforce_eager: bool = False
) -> bool:
    """Install static-bucketed ``forward_with_encoder_metadata`` on audio encoder."""
    encoder_cls._tpu_enforce_eager = enforce_eager
    if (
        encoder_cls.forward_with_encoder_metadata
        is _padded_audio_forward_with_encoder_metadata
        and encoder_cls.prepare_encoder_metadata is _prepare_audio_encoder_metadata
    ):
        return False
    encoder_cls.prepare_encoder_metadata = _prepare_audio_encoder_metadata
    encoder_cls.forward_with_encoder_metadata = (
        _padded_audio_forward_with_encoder_metadata
    )
    return True


def _padded_vit_forward(
    self: Any,
    x: torch.Tensor,
    grid_thw: torch.Tensor | list[list[int]] | None,
    *,
    encoder_metadata: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run ``Qwen3Omni_VisionTransformer.forward`` over static patch buckets.

    Upstream ``prepare_encoder_metadata`` and ``forward_with_encoder_metadata``
    still do all the encoding (and explicit ``encoder_metadata`` bypasses
    bucketing, matching ``vllm-omni@0.34.0``). Follows the audio forward:
    - Splits each item along the frame axis into pieces that fit the largest
      bucket and the ``cu_seqlens`` budget (exact: each frame is its own
      attention segment), then packs consecutive pieces with ``_group_slices``.
    - Pads each pass's patches, ``grid_thw``, and host-built ``cu_seqlens`` to
      a ``_VISION_PATCH_BUCKETS`` shape and slices the valid tokens afterwards.
    """
    if encoder_metadata is not None:
        return self.forward_with_encoder_metadata(x, encoder_metadata)
    if grid_thw is None:
        raise ValueError("grid_thw is required when encoder_metadata is None.")
    grid_tensor = (
        grid_thw
        if isinstance(grid_thw, torch.Tensor)
        else torch.as_tensor(grid_thw, dtype=torch.int32)
    )

    x_dev = x.to(device=self.device, dtype=self.dtype)
    merge_size = self.spatial_merge_size
    merge_unit = merge_size**2
    max_bucket = _VISION_PATCH_BUCKETS[-1]
    max_frames = _CU_SEQLENS_BLOCK_SIZE - _CU_SEQLENS_RESERVED_ENTRIES

    pieces: list[list[int]] = []
    covered = 0
    for raw_t, raw_h, raw_w in (
        grid_tensor.detach().to(device="cpu", dtype=torch.int64).tolist()
    ):
        frames, height, width = int(raw_t), int(raw_h), int(raw_w)
        frame_tokens = height * width
        if frames <= 0 or frame_tokens <= 0:
            continue
        covered += frames * frame_tokens
        chunk_t = min(max(1, max_bucket // frame_tokens), max_frames)
        pieces.extend(
            [min(chunk_t, frames - t0), height, width]
            for t0 in range(0, frames, chunk_t)
        )
    if covered != x.shape[0]:
        raise RuntimeError(
            f"vision grid covers {covered} patches, input has {x.shape[0]}"
        )
    groups = _group_slices(pieces, [(t * h * w, t) for t, h, w in pieces], max_bucket)
    if not groups:
        num_levels = 1 + len(self.deepstack_visual_indexes or ())
        out_dim = self.merger.mlp[-1].output_size * num_levels
        return torch.empty((0, out_dim), device=x_dev.device, dtype=x_dev.dtype)

    outputs: list[torch.Tensor] = []
    px = 0
    for group in groups:
        valid_tokens = sum(t * h * w for t, h, w in group)
        # The processor's max_pixels keeps one frame <= 16384 patches; align=512
        # is a bounded fallback if a caller overrides max_pixels.
        target_tokens = _select_bucket(
            valid_tokens, _VISION_PATCH_BUCKETS, align=max(512, merge_unit)
        )
        pad_tokens = target_tokens - valid_tokens
        if valid_tokens % merge_unit != 0 or pad_tokens % merge_unit != 0:
            raise ValueError(
                f"Vision pass tokens (valid={valid_tokens}, pad={pad_tokens}) "
                f"must be divisible by spatial_merge_size**2 ({merge_unit})."
            )
        pad_grid = [[pad_tokens // merge_unit, merge_size, merge_size]]
        metadata = self.prepare_encoder_metadata(
            torch.tensor(group + pad_grid * (pad_tokens > 0), dtype=torch.int32)
        )
        # Build cu_seqlens directly from the host group instead of pulling
        # metadata["cu_seqlens"] back from TPU (blocking D2H sync).
        cu_list = [0]
        running = 0
        for t, h, w in group:
            frame_tokens = h * w
            for _ in range(t):
                running += frame_tokens
                cu_list.append(running)
        metadata["cu_seqlens"] = _pad_cu_seqlens(cu_list, target_tokens, x_dev.device)
        metadata["max_seqlen"] = None

        x_pass = _pad_rows(x_dev[px : px + valid_tokens], target_tokens)
        # TPU: fence padded inputs before ViT forward and output before slicing
        # so deferred TorchTPU traces stay keyed on static target_tokens rather
        # than the upstream valid_tokens slice shape.
        if x_pass.device.type == "tpu":
            sync_inputs = [
                x_pass,
                metadata["cu_seqlens"],
                metadata["rotary_pos_emb_cos"],
                metadata["rotary_pos_emb_sin"],
            ]
            if "pos_embeds" in metadata:
                sync_inputs.append(metadata["pos_embeds"])
            synchronize_tensors(sync_inputs, wait=False)
        merged_all = self.forward_with_encoder_metadata(x_pass, metadata)
        if merged_all.device.type == "tpu":
            synchronize_tensors(merged_all, wait=False)
        outputs.append(merged_all[: valid_tokens // merge_unit])
        px += valid_tokens

    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def _patch_vision_encoder(vit_cls: type[Any]) -> bool:
    """Install frame chunking and static bucketing on Qwen3Omni_VisionTransformer."""
    if vit_cls.forward is _padded_vit_forward:
        return False
    vit_cls.forward = _padded_vit_forward
    return True


def maybe_patch_qwen3_omni_thinker(
    architectures: Sequence[str] | None = None, *, enforce_eager: bool = False
) -> bool:
    """Apply TPU patches when a Qwen3-Omni Thinker architecture is loaded.

    Args:
        architectures: Architecture names, or ``None`` to skip patching.
        enforce_eager: Whether patched bucket passes stay eager on TPU.

    Returns:
        ``True`` if newly patched, ``False`` if skipped or already patched.
    """
    if not architectures or not _QWEN3_OMNI_ARCHS.intersection(architectures):
        return False
    from vllm_omni.model_executor.models.qwen3_omni import (
        qwen3_omni_moe_thinker as thinker_mod,
    )

    patched = _patch_audio_encoder(
        thinker_mod.Qwen3OmniMoeAudioEncoder, enforce_eager=enforce_eager
    )
    patched = _patch_vision_encoder(thinker_mod.Qwen3Omni_VisionTransformer) or patched
    if patched:
        logger.info("Applied TPU patch: Qwen3-Omni Thinker audio and vision encoders.")
    return patched


def _reachable_buckets(buckets: tuple[int, ...], max_units: int) -> tuple[int, ...]:
    """Return all buckets up to the smallest bucket covering ``max_units``."""
    if max_units <= 0:
        return ()
    last_bucket = next((b for b in buckets if max_units <= b), buckets[-1])
    return tuple(b for b in buckets if b <= last_bucket)


def _reachable_audio_buckets(
    audio_tower: Any, max_audio_tokens: int
) -> tuple[int, ...]:
    """Return audio buckets reachable within ``max_audio_tokens`` (multi-clip safe)."""
    if max_audio_tokens <= 0:
        return ()
    tokens_per_chunk = _tokens_per_chunk(audio_tower, audio_tower.n_window * 2)
    max_partial_clips = (_CU_SEQLENS_BLOCK_SIZE - _CU_SEQLENS_RESERVED_ENTRIES) // 2
    partial_clips = min(max_audio_tokens, max_partial_clips)
    max_chunks = partial_clips + (max_audio_tokens - partial_clips) // tokens_per_chunk
    return _reachable_buckets(_AUDIO_CHUNK_BUCKETS, max_chunks)


def _reachable_vision_buckets(visual: Any, max_vision_tokens: int) -> tuple[int, ...]:
    """Return static vision patch buckets reachable within ``max_vision_tokens``."""
    if max_vision_tokens <= 0:
        return ()
    merge_unit = int(visual.spatial_merge_size) ** 2
    return _reachable_buckets(_VISION_PATCH_BUCKETS, max_vision_tokens * merge_unit)


def _vision_dummy_grid_hw(bucket_patches: int, merge_size: int) -> tuple[int, int]:
    """Factor ``bucket_patches`` into near-square multiples of ``merge_size``."""
    if merge_size <= 0 or bucket_patches <= 0:
        raise ValueError(
            f"Expected positive bucket_patches ({bucket_patches}) and "
            f"merge_size ({merge_size})."
        )
    max_height = (math.isqrt(bucket_patches) // merge_size) * merge_size
    for height in range(max_height, 0, -merge_size):
        if bucket_patches % height == 0:
            width = bucket_patches // height
            if width % merge_size == 0:
                return height, width
    raise ValueError(
        f"Cannot factor vision bucket_patches={bucket_patches} into "
        f"(h, w) multiples of spatial_merge_size={merge_size}."
    )


@torch.no_grad()
def maybe_precompile_qwen3_omni_vision_encoder(
    model: Any,
    max_vision_tokens: int,
    *,
    timed: Callable[[str], AbstractContextManager[Any]] | None = None,
) -> tuple[int, ...]:
    """Precompile reachable static vision buckets if a patched encoder is loaded.

    Args:
        model: Loaded stage model exposing ``visual`` directly or via
            ``model.thinker``.
        max_vision_tokens: Per-step vision token budget; values ``<= 0`` skip
            warmup.
        timed: Optional context-manager factory labeling the warmup timer; when
            ``None``, warmup runs without timing instrumentation.

    Returns:
        Tuple of bucket patch counts warmed, or ``()`` when warmup is skipped.
    """
    visual = getattr(getattr(model, "thinker", None) or model, "visual", None)
    if visual is None:
        return ()
    forward_fn = getattr(visual.forward, "__func__", visual.forward)
    if forward_fn is not _padded_vit_forward:
        return ()
    buckets = _reachable_vision_buckets(visual, max_vision_tokens)
    if not buckets:
        return ()
    patch_embed = visual.patch_embed
    patch_dim = (
        patch_embed.proj.in_channels
        * patch_embed.temporal_patch_size
        * patch_embed.patch_size**2
    )
    dtype = patch_embed.proj.weight.dtype
    merge_size = int(visual.spatial_merge_size)
    timer = timed("multimodal vision encoder") if timed is not None else nullcontext()
    with timer:
        for bucket_patches in buckets:
            height, width = _vision_dummy_grid_hw(bucket_patches, merge_size)
            dummy_pixels = torch.zeros(
                (bucket_patches, patch_dim),
                device="cpu",
                dtype=dtype,
            )
            dummy_grid = torch.tensor([[1, height, width]], dtype=torch.int32)
            output = visual(dummy_pixels, dummy_grid)
            if output.device.type == "tpu":
                synchronize_tensors(output)
    return buckets


@torch.no_grad()
def maybe_precompile_qwen3_omni_audio_encoder(
    model: Any,
    max_audio_tokens: int,
    *,
    timed: Callable[[str], AbstractContextManager[Any]] | None = None,
) -> tuple[int, ...]:
    """Precompile reachable static audio buckets if a patched encoder is loaded.

    Args:
        model: Stage model exposing ``audio_tower`` directly or via ``thinker``.
        max_audio_tokens: Per-step audio token budget (``<= 0`` skips warmup).
        timed: Optional timer context factory (``None`` disables timing).

    Returns:
        Warmed bucket chunk counts, or ``()`` when warmup is skipped.
    """
    audio_tower = getattr(getattr(model, "thinker", None) or model, "audio_tower", None)
    if audio_tower is None or getattr(audio_tower, "_tpu_enforce_eager", False):
        return ()
    forward_with_metadata = getattr(audio_tower, "forward_with_encoder_metadata", None)
    if (
        getattr(forward_with_metadata, "__func__", forward_with_metadata)
        is not _padded_audio_forward_with_encoder_metadata
    ):
        logger.warning_once(
            "Skipping Qwen3-Omni audio encoder warmup: %s is not patched with "
            "static bucketing.",
            type(audio_tower).__name__,
        )
        return ()
    buckets = _reachable_audio_buckets(audio_tower, max_audio_tokens)
    if not buckets:
        return ()
    dtype = audio_tower.dtype
    window_size = audio_tower.n_window * 2
    tokens_per_chunk = _tokens_per_chunk(audio_tower, window_size)
    timer = timed("multimodal audio encoder") if timed is not None else nullcontext()
    with timer:
        for bucket in buckets:
            num_frames = bucket * window_size
            features = torch.zeros((audio_tower.num_mel_bins, num_frames), dtype=dtype)
            metadata = {
                "chunk_lengths": [window_size] * bucket,
                "aftercnn_lens": [bucket * tokens_per_chunk],
            }
            output = audio_tower.forward_with_encoder_metadata(features, metadata)
            if output.device.type == "tpu":
                synchronize_tensors(output)
    return buckets
