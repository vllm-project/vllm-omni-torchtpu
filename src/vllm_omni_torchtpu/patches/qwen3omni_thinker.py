# Copyright 2026 Google LLC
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
"""TPU static-shape bucketing patch for ``Qwen3OmniMoeAudioEncoder``.

Hooks ``Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata`` using the host
``metadata["chunk_lengths"]`` and ``metadata["aftercnn_lens"]`` produced by
``prepare_encoder_metadata``:

1. Splits clips longer than 128 windows along 128-window (``16 * n_window_infer``)
   boundaries, packs consecutive clips into power-of-2 window buckets
   ``(8, 16, 32, 64, 128)``, and compiles one fused TPU graph per bucket via
   ``torch.compile(..., backend="tpu", fullgraph=True, dynamic=False)``.
2. Avoids per-clip-length XLA recompilation on TPU while keeping both
   ``_process_audio_input`` and ``Qwen3OmniMoeAudioEncoder.forward`` on the
   same static-bucketed code path.

Limitations:
    Batches where every clip is shorter than one full chunk (``< 2 * n_window``
    = 100 frames, i.e. ``< 1 s``) are zero-padded to 100 frames before
    ``conv2d1..conv2d3``, whereas upstream keeps the conv input width equal to
    the longest clip. Non-zero conv biases at padded positions leak into the
    trailing conv receptive field for most sub-100 lengths (e.g. 0.5 s / 50
    frames on ``Qwen3-Omni-30B-A3B-Instruct`` gives ``max_abs=4.24e-2``,
    ``rel_l2=0.358`` vs. upstream; 79, 99, and all ``>= 100``-frame batches
    match bit-exact because upstream also pads partial chunks to 100 frames).
    TPU keeps static 100-frame chunks for ``< 1 s`` clips to avoid per-length
    XLA recompiles.

TODO(vllm-project/vllm-omni-torchtpu#73): remove this module once upstream
supports native TPU audio bucketing in ``MMEncoderManager`` (tracked upstream
in vllm-project/vllm-omni#7452 and vllm-project/vllm-omni#9566).
"""

from __future__ import annotations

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
# Cap at 128 100-frame windows (1,664 = 13 * 128 post-CNN tokens): exact
# multiple of Pallas FlashAttention's 128-token block size at minimum
# per-window latency before quadratic 2D masked-tile overhead grows at 256+.
_AUDIO_CHUNK_BUCKETS: tuple[int, ...] = (8, 16, 32, 64, 128)
# Uniform 128-entry int32 buffer across all buckets: negligible H2D/broadcast
# cost (512 B) and keeps a single grouping budget across every bucket size.
_CU_SEQLENS_BLOCK_SIZE = 128
# Reserve 1 leading ``0`` entry plus up to 1 trailing ``padded_total`` sentinel.
_CU_SEQLENS_RESERVED_ENTRIES = 2


class _AudioSlice(NamedTuple):
    """Frame range and chunk/token counts for one ``<= max_bucket`` audio slice."""

    frame_start: int
    frame_len: int
    num_chunks: int
    valid_tokens: int


def _pad_cu_seqlens(
    cu_cpu: list[int],
    padded_total: int,
    device: torch.device,
) -> torch.Tensor:
    """Pad ``cu_seqlens`` to fixed ``_CU_SEQLENS_BLOCK_SIZE`` with ``padded_total``.

    Padding with ``padded_total`` keeps trailing segments zero-length for
    ``torch.split`` (CPU/native SDPA) while assigning all FlashAttention
    block-padding positions (``t >= padded_total``) to their own isolated
    segment id in ``TpuMMEncoderAttention``.
    """
    pad_len = _CU_SEQLENS_BLOCK_SIZE - len(cu_cpu)
    assert pad_len > 0 or (pad_len == 0 and cu_cpu[-1] == padded_total), (
        f"cu_seqlens length ({len(cu_cpu)}) exceeds fixed "
        f"_CU_SEQLENS_BLOCK_SIZE ({_CU_SEQLENS_BLOCK_SIZE})."
    )
    return torch.tensor(
        cu_cpu + [padded_total] * pad_len, dtype=torch.int32, device="cpu"
    ).to(device=device)


def _chunks_per_attn_window(
    n_window_infer: int, window_size: int, max_bucket: int
) -> int:
    """Return CNN chunks per attention window, rejecting misaligned geometries."""
    if n_window_infer <= 0 or n_window_infer % window_size != 0:
        raise ValueError(
            f"n_window_infer ({n_window_infer}) must be a positive multiple "
            f"of 2 * n_window ({window_size})."
        )
    chunks_per_attn_window = n_window_infer // window_size
    if max_bucket % chunks_per_attn_window != 0:
        raise ValueError(
            f"max_bucket ({max_bucket}) must be divisible by "
            f"n_window_infer // (2 * n_window) ({chunks_per_attn_window}) "
            "so multi-pass splits preserve attention window boundaries."
        )
    return chunks_per_attn_window


def _extract_clip_layouts(
    chunk_lengths: Sequence[int],
    aftercnn_lens: Sequence[int],
    window_size: int,
    tokens_per_chunk: int,
) -> tuple[list[int], list[int], list[int]]:
    """Reconstruct per-clip frame lengths and chunk counts from host metadata."""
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

    feature_lens: list[int] = []
    chunk_nums: list[int] = []
    chunk_off = 0
    for clip_tokens in aftercnn_list:
        if clip_tokens == 0:
            feature_lens.append(0)
            chunk_nums.append(0)
            continue
        n_chunks = cdiv(clip_tokens, tokens_per_chunk)
        clip_chunks = chunk_lens[chunk_off : chunk_off + n_chunks]
        if len(clip_chunks) != n_chunks:
            raise ValueError(
                f"metadata['chunk_lengths'] has {len(chunk_lens)} chunks, but "
                f"metadata['aftercnn_lens'] ({aftercnn_list}) requires at least "
                f"{chunk_off + n_chunks} chunks."
            )
        feature_lens.append(sum(clip_chunks))
        chunk_nums.append(n_chunks)
        chunk_off += n_chunks

    if chunk_off != len(chunk_lens):
        raise ValueError(
            f"metadata['chunk_lengths'] has {len(chunk_lens)} chunks, but "
            f"metadata['aftercnn_lens'] ({aftercnn_list}) accounted for "
            f"{chunk_off} chunks."
        )
    return feature_lens, chunk_nums, aftercnn_list


def _split_audio_clips(
    feature_lens: list[int],
    chunk_nums: list[int],
    aftercnn_lens: list[int],
    window_size: int,
    max_bucket: int,
    tokens_per_chunk: int,
) -> list[_AudioSlice]:
    """Split mel clips into ``<= max_bucket`` frame ranges without copying tensors."""
    max_frames = max_bucket * window_size
    max_tokens = max_bucket * tokens_per_chunk
    slices: list[_AudioSlice] = []
    col_off = 0
    for clip_len, n_chunks, clip_tokens in zip(
        feature_lens, chunk_nums, aftercnn_lens, strict=True
    ):
        if clip_len > 0:
            full_splits = (n_chunks - 1) // max_bucket
            slices.extend(
                _AudioSlice(
                    frame_start=col_off + i * max_frames,
                    frame_len=max_frames,
                    num_chunks=max_bucket,
                    valid_tokens=max_tokens,
                )
                for i in range(full_splits)
            )
            tail_frame_off = full_splits * max_frames
            slices.append(
                _AudioSlice(
                    frame_start=col_off + tail_frame_off,
                    frame_len=clip_len - tail_frame_off,
                    num_chunks=n_chunks - full_splits * max_bucket,
                    valid_tokens=clip_tokens - full_splits * max_tokens,
                )
            )
        col_off += clip_len
    return slices


def _group_audio_slices(
    slices: list[_AudioSlice],
    max_bucket: int,
    window_aftercnn: int,
) -> list[list[_AudioSlice]]:
    """Greedily pack slices into groups fitting ``max_bucket`` and ``cu_seqlens``."""
    groups: list[list[_AudioSlice]] = []
    cur_group: list[_AudioSlice] = []
    cur_chunks = 0
    cur_cu_entries = _CU_SEQLENS_RESERVED_ENTRIES
    for item in slices:
        item_cu_entries = cdiv(item.valid_tokens, window_aftercnn) + 1
        if (
            cur_chunks + item.num_chunks > max_bucket
            or cur_cu_entries + item_cu_entries > _CU_SEQLENS_BLOCK_SIZE
        ) and cur_group:
            groups.append(cur_group)
            cur_group = []
            cur_chunks = 0
            cur_cu_entries = _CU_SEQLENS_RESERVED_ENTRIES
        cur_group.append(item)
        cur_chunks += item.num_chunks
        cur_cu_entries += item_cu_entries
    if cur_group:
        groups.append(cur_group)
    return groups


def _build_bucket_inputs(
    feats_u8_np: np.ndarray,
    dtype: torch.dtype,
    group: list[_AudioSlice],
    window_size: int,
    tokens_per_chunk: int,
    window_aftercnn: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], int]:
    """Pack one slice group into a single static bucket tensor and ``cu_seqlens``."""
    mel_bins = feats_u8_np.shape[0]
    elem_size = dtype.itemsize
    row_bytes = window_size * elem_size
    group_chunks = sum(item.num_chunks for item in group)
    bucket_chunks = next(b for b in _AUDIO_CHUNK_BUCKETS if group_chunks <= b)
    # Single-threaded NumPy packing avoids PyTorch's multi-thread OpenMP
    # overhead on small host copies.
    x_np = np.zeros((bucket_chunks, 1, mel_bins, row_bytes), dtype=np.uint8)
    cu_list = [0]
    valid_spans: list[tuple[int, int]] = []
    chunk_off = 0
    for idx, item in enumerate(group):
        full_chunks, tail_frames = divmod(item.frame_len, window_size)
        if full_chunks > 0:
            start_b = item.frame_start * elem_size
            end_b = start_b + full_chunks * row_bytes
            x_np[chunk_off : chunk_off + full_chunks, 0] = (
                feats_u8_np[:, start_b:end_b]
                .reshape(mel_bins, full_chunks, row_bytes)
                .transpose(1, 0, 2)
            )
        if tail_frames > 0:
            tail_start_b = (item.frame_start + full_chunks * window_size) * elem_size
            tail_bytes = tail_frames * elem_size
            x_np[chunk_off + full_chunks, 0, :, :tail_bytes] = feats_u8_np[
                :, tail_start_b : tail_start_b + tail_bytes
            ]

        row_start = chunk_off * tokens_per_chunk
        row_valid_end = row_start + item.valid_tokens
        row_chunk_end = (chunk_off + item.num_chunks) * tokens_per_chunk
        if valid_spans and valid_spans[-1][1] == row_start:
            valid_spans[-1] = (valid_spans[-1][0], row_valid_end)
        else:
            valid_spans.append((row_start, row_valid_end))

        cu_list.extend(
            range(row_start + window_aftercnn, row_valid_end, window_aftercnn)
        )
        cu_list.append(row_valid_end)
        # Fence off dead tail tokens of a partial chunk into their own
        # isolated attention segment before the next packed slice starts.
        if idx + 1 < len(group) and row_valid_end < row_chunk_end:
            cu_list.append(row_chunk_end)
        chunk_off += item.num_chunks

    padded_feature = torch.from_numpy(x_np).view(dtype).to(device=device)
    cu_seqlens = _pad_cu_seqlens(
        cu_list, bucket_chunks * tokens_per_chunk, device=device
    )
    return padded_feature, cu_seqlens, valid_spans, bucket_chunks


def _run_static_bucket_pass(
    encoder: Any,
    padded_feature: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Execute one static-shape Conv2d + Transformer + MLP pass.

    Copied from upstream ``vllm-omni@0.34.0``
    (``vllm_omni/model_executor/models/qwen3_omni/qwen3_omni_moe_thinker.py``,
    ``Qwen3OmniMoeAudioEncoder.forward_chunks``) with TPU static-shape edits
    noted inline.
    """
    # TPU: skip conv_chunksize split; callers cap batch size <= max_bucket (128).
    padded_embed = F.gelu(encoder.conv2d1(padded_feature))
    padded_embed = F.gelu(encoder.conv2d2(padded_embed))
    padded_embed = F.gelu(encoder.conv2d3(padded_embed))

    b, c, f, t = padded_embed.size()
    padded_embed, _ = encoder.conv_out(
        padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
    )

    positional_embedding = (
        encoder.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
        .unsqueeze(0)
        .to(device=padded_embed.device, dtype=padded_embed.dtype)
    )
    padded_embed = padded_embed + positional_embedding

    # TPU: flatten static [b * t, d] instead of dynamic index_select(valid_index).
    hidden_states = padded_embed.reshape(b * t, -1)

    # TPU: pass max_seqlen=None to avoid host sync inside fullgraph torch.compile.
    for encoder_layer in encoder.layers:
        hidden_states = encoder_layer(
            hidden_states,
            cu_seqlens,
            None,
        )

    hidden_states = encoder.ln_post(hidden_states)
    hidden_states, _ = encoder.proj1(hidden_states)
    hidden_states = encoder.act(hidden_states)
    hidden_states, _ = encoder.proj2(hidden_states)

    return hidden_states


def _get_compiled_bucket_fn(
    encoder: Any, bucket_chunks: int
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Cache one ``torch.compile(backend="tpu")`` callable with a distinct CodeType."""
    cache: dict[int, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] | None = (
        getattr(encoder, "_tpu_compiled_buckets", None)
    )
    if cache is None:
        cache = {}
        encoder._tpu_compiled_buckets = cache
    compiled_fn = cache.get(bucket_chunks)
    if compiled_fn is None:

        def _bucket_forward(x_in: torch.Tensor, cu_in: torch.Tensor) -> torch.Tensor:
            return _run_static_bucket_pass(encoder, x_in, cu_in)

        unique_fn = types.FunctionType(
            _bucket_forward.__code__.replace(
                co_name=f"_audio_bucket_{bucket_chunks}_{id(encoder)}"
            ),
            _bucket_forward.__globals__,
            name=f"_audio_bucket_{bucket_chunks}",
            closure=_bucket_forward.__closure__,
        )
        compiled_fn = torch.compile(
            unique_fn, backend="tpu", fullgraph=True, dynamic=False
        )
        cache[bucket_chunks] = compiled_fn
    return compiled_fn


def _padded_audio_forward_with_encoder_metadata(
    self: Any,
    input_features: torch.Tensor,
    metadata: Mapping[str, Any],
) -> torch.Tensor:
    """Run ``Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata`` in static buckets.

    Uses host ``metadata["chunk_lengths"]`` and ``metadata["aftercnn_lens"]``
    produced by ``prepare_encoder_metadata`` so neither ``_process_audio_input``
    nor ``forward`` triggers per-clip-length XLA recompilations on TPU.
    """
    window_size = self.n_window * 2
    max_bucket = _AUDIO_CHUNK_BUCKETS[-1]
    chunks_per_attn_window = _chunks_per_attn_window(
        self.n_window_infer, window_size, max_bucket
    )

    tokens_per_chunk = int(self._get_cnn_output_lengths(window_size))
    feature_lens_list, chunk_nums, aftercnn_lens_list = _extract_clip_layouts(
        metadata["chunk_lengths"],
        metadata["aftercnn_lens"],
        window_size,
        tokens_per_chunk,
    )
    device = self.conv2d1.weight.device
    dtype = self.conv2d1.weight.dtype
    if sum(aftercnn_lens_list) == 0:
        return torch.empty((0, self.proj2.output_size), device=device, dtype=dtype)

    total_frames = sum(feature_lens_list)
    if input_features.ndim != 2 or input_features.shape[1] < total_frames:
        raise ValueError(
            f"Expected 2D input_features with >= {total_frames} frames, "
            f"got shape {tuple(input_features.shape)}."
        )

    # Upstream stages input_audio_features on TPU; moving to host once here lets
    # us pack static bucket tensors on CPU instead of keying TPU graphs on raw
    # mel frame counts.
    # TODO(vllm-project/vllm-omni-torchtpu#72): keep input_audio_features on
    # host before audio encoding to eliminate the D2H round-trip.
    feats_cpu = input_features.to(device="cpu", dtype=dtype)
    feats_u8_np = feats_cpu.detach().contiguous().view(torch.uint8).numpy()
    window_aftercnn = tokens_per_chunk * chunks_per_attn_window
    slices = _split_audio_clips(
        feature_lens_list,
        chunk_nums,
        aftercnn_lens_list,
        window_size,
        max_bucket,
        tokens_per_chunk,
    )
    groups = _group_audio_slices(slices, max_bucket, window_aftercnn)

    is_tpu = device.type == "tpu"
    use_compiled = is_tpu and not self._tpu_enforce_eager
    outputs: list[torch.Tensor] = []
    for group in groups:
        x, cu_seqlens, valid_spans, bucket_chunks = _build_bucket_inputs(
            feats_u8_np,
            dtype,
            group,
            window_size,
            tokens_per_chunk,
            window_aftercnn,
            device,
        )
        if use_compiled:
            hidden_states = _get_compiled_bucket_fn(self, bucket_chunks)(x, cu_seqlens)
        else:
            hidden_states = _run_static_bucket_pass(self, x, cu_seqlens)
        if is_tpu:
            # Flush each bucket asynchronously so multi-pass uploads overlap
            # with TPU execution in both compiled and eager modes.
            synchronize_tensors(hidden_states, wait=False)

        outputs.extend(hidden_states[start:end] for start, end in valid_spans)

    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def maybe_patch_qwen3_omni_thinker(
    architectures: list[str] | None = None,
    *,
    enforce_eager: bool = False,
) -> bool:
    """Apply TPU patches when a Qwen3-Omni Thinker architecture is loaded."""
    if not architectures or not _QWEN3_OMNI_ARCHS.intersection(architectures):
        return False

    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeAudioEncoder,
    )

    Qwen3OmniMoeAudioEncoder._tpu_enforce_eager = enforce_eager
    if (
        Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
        is _padded_audio_forward_with_encoder_metadata
    ):
        return False
    Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata = (
        _padded_audio_forward_with_encoder_metadata
    )
    logger.info("Applied TPU patch: Qwen3-Omni Thinker audio encoder static bucketing.")
    return True


def _reachable_audio_buckets(
    audio_tower: Any, max_audio_tokens: int
) -> tuple[int, ...]:
    """Return static audio buckets reachable within ``max_audio_tokens``."""
    if max_audio_tokens <= 0:
        return ()
    window_size = audio_tower.n_window * 2
    tokens_per_chunk = int(audio_tower._get_cnn_output_lengths(window_size))
    max_chunks = cdiv(max_audio_tokens, tokens_per_chunk)
    last_bucket = next(
        (b for b in _AUDIO_CHUNK_BUCKETS if max_chunks <= b),
        _AUDIO_CHUNK_BUCKETS[-1],
    )
    return tuple(b for b in _AUDIO_CHUNK_BUCKETS if b <= last_bucket)


@torch.no_grad()
def maybe_precompile_qwen3_omni_audio_encoder(
    model: Any,
    max_audio_tokens: int,
    *,
    timed: Callable[[str], AbstractContextManager[Any]] | None = None,
) -> tuple[int, ...]:
    """Precompile reachable static audio buckets if a patched encoder is loaded."""
    thinker = getattr(model, "thinker", None)
    audio_tower = getattr(
        thinker if thinker is not None else model, "audio_tower", None
    )
    if audio_tower is None or getattr(audio_tower, "_tpu_enforce_eager", False):
        return ()
    forward_with_metadata = getattr(audio_tower, "forward_with_encoder_metadata", None)
    forward_fn = getattr(forward_with_metadata, "__func__", forward_with_metadata)
    if forward_fn is not _padded_audio_forward_with_encoder_metadata:
        return ()
    buckets = _reachable_audio_buckets(audio_tower, max_audio_tokens)
    if not buckets:
        return ()
    dtype = audio_tower.conv2d1.weight.dtype
    window_size = audio_tower.n_window * 2
    with timed("multimodal audio encoder") if timed is not None else nullcontext():
        for bucket_chunks in buckets:
            num_frames = bucket_chunks * window_size
            dummy_feats = torch.zeros(
                (audio_tower.num_mel_bins, num_frames),
                device="cpu",
                dtype=dtype,
            )
            metadata = audio_tower.prepare_encoder_metadata([num_frames])
            out = audio_tower.forward_with_encoder_metadata(dummy_feats, metadata)
            if out.device.type == "tpu":
                synchronize_tensors(out)
    return buckets
