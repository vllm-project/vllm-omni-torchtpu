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
"""TPU runtime patches for Qwen2.5-Omni and shared BigVGAN vocoder helpers."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_KAISER_SINC_PATCHED = "_tpu_kaiser_sinc_cpu_patched"
_THINKER_EMBED_PATCHED = "_tpu_qwen2_5_omni_embed_patched"
_AUDIO_CHUNK_PATCHED = "_tpu_qwen2_5_omni_audio_chunk_patched"
_BLOCK_SPARSE_ATTN_PATCHED = "_tpu_qwen2_5_omni_block_sparse_attn_patched"
_ENGINE_ARGS_PATCHED = "_tpu_qwen2_5_omni_thinker_only_patched"
_QWEN2_5_THINKER2TALKER = (
    "vllm_omni.model_executor.stage_input_processors."
    "qwen2_5_omni.thinker2talker_full_payload"
)

_QWEN2_5_OMNI_ARCHITECTURES = frozenset(
    {
        "Qwen2_5OmniModel",
        "Qwen2_5OmniForConditionalGeneration",
        "Qwen2_5OmniThinkerForConditionalGeneration",
        "Qwen2_5OmniThinkerModel",
        "Qwen2_5OmniTalkerModel",
        "Qwen2_5OmniToken2WavModel",
    }
)


def patch_kaiser_sinc_filter1d_cpu() -> None:
    """Compute ``alias_free_activation.kaiser_sinc_filter1d`` on CPU for TPU.

    TODO: Remove once ``torch_tpu`` implements ``torch.kaiser_window`` and
    ``aten::sinc.out``, or upstream ``vllm-omni`` adds a TPU CPU-fallback branch
    alongside its NPU/XPU branches in ``alias_free_activation.py``.

    Problem: ``model_loader.load_model`` builds BigVGAN's
    ``AliasFreeActivation1d`` (``UpSample1d`` / ``LowPassFilter1d``) inside
    ``with torch.device("tpu"):``. ``kaiser_sinc_filter1d`` calls
    ``torch.kaiser_window`` and ``torch.sinc`` on the active default device,
    both of which lack TPU kernels (same gap as ``_patch_ltx2_vocoder_cpu_init``).
    Fix: When the active default device is TPU, build the 1-D filter buffer on
    CPU and move it to that TPU device. Both callers in
    ``alias_free_activation.py`` resolve ``kaiser_sinc_filter1d`` as a module
    global at call time.
    """
    from vllm_omni.model_executor.models.common import alias_free_activation

    orig = alias_free_activation.kaiser_sinc_filter1d
    if getattr(orig, _KAISER_SINC_PATCHED, False):
        return

    @functools.wraps(orig)
    def _cpu_kaiser_sinc_filter1d(
        cutoff: float, half_width: float, kernel_size: int
    ) -> torch.Tensor:
        target = torch.get_default_device()
        if target.type != "tpu":
            return orig(cutoff, half_width, kernel_size)
        with torch.device("cpu"):
            filt = orig(cutoff, half_width, kernel_size)
        return filt.to(target)

    setattr(_cpu_kaiser_sinc_filter1d, _KAISER_SINC_PATCHED, True)
    alias_free_activation.kaiser_sinc_filter1d = _cpu_kaiser_sinc_filter1d
    logger.info("Applied TPU patch: CPU kaiser_sinc_filter1d for AliasFreeActivation.")


def _patch_thinker_embed_input_ids() -> None:
    """Align ``is_multimodal`` device in Qwen2.5-Omni Thinker ``embed_input_ids``.

    TODO: Remove once ``vllm-omni`` converts ``is_multimodal`` to CPU before
    combining it with ``input_ids.cpu()`` (matching ``qwen3_omni_moe_thinker``),
    or ``TPUModelRunner._get_model_inputs`` stops moving ``is_multimodal`` to
    TPU while ``static_merge_multimodal_embeddings`` accepts a CPU mask.

    Problem: ``vllm-omni@0.34.0`` ``Qwen2_5OmniThinkerForConditionalGeneration``
    computes ``is_multimodal & (input_ids.cpu() == video_token_id)``, assuming
    MRv2 passes ``is_multimodal`` on CPU. ``TPUModelRunner._get_model_inputs``
    passes ``is_multimodal`` on TPU (which ``vllm_torchtpu``'s
    ``static_merge_multimodal_embeddings`` requires), causing a CPU/TPU device
    mismatch on every multimodal request.
    Fix: Compute the ``is_video`` / ``is_audio`` checks on CPU and keep
    ``is_multimodal`` (and the masks passed to ``merge_interleaved_embeddings``)
    on ``input_ids.device``.
    """
    from vllm.model_executor.models.qwen2_5_omni_thinker import (
        merge_interleaved_embeddings,
    )
    from vllm_omni.model_executor.models.common.audio_in_video import (
        check_interleaved_audio_video,
    )
    from vllm_omni.model_executor.models.qwen2_5_omni import (
        qwen2_5_omni_thinker as mod,
    )

    cls = mod.Qwen2_5OmniThinkerForConditionalGeneration
    orig = cls.embed_input_ids
    if getattr(orig, _THINKER_EMBED_PATCHED, False):
        return

    @functools.wraps(orig)
    def _embed_input_ids(
        self: Any,
        input_ids: torch.Tensor,
        multimodal_embeddings: Any = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            multimodal_embeddings is None
            or is_multimodal is None
            or len(multimodal_embeddings) == 0
            or is_multimodal.device.type == "cpu"
        ):
            return orig(
                self,
                input_ids,
                multimodal_embeddings=multimodal_embeddings,
                is_multimodal=is_multimodal,
            )

        input_ids_cpu = input_ids.cpu()
        is_mm_cpu = is_multimodal.cpu()
        is_video_cpu = is_mm_cpu & (input_ids_cpu == self.config.video_token_index)
        is_audio_cpu = is_mm_cpu & (input_ids_cpu == self.config.audio_token_index)
        num_video = int(is_video_cpu.sum().item())
        num_audio = int(is_audio_cpu.sum().item())

        if check_interleaved_audio_video(
            is_video_cpu, is_audio_cpu, num_video, num_audio
        ):
            inputs_embeds = self._embed_text_input_ids(
                input_ids,
                self.get_language_model().embed_input_ids,
                is_multimodal=is_multimodal,
            )
            dev = inputs_embeds.device
            return merge_interleaved_embeddings(
                inputs_embeds,
                multimodal_embeddings,
                is_video_cpu.to(dev),
                is_audio_cpu.to(dev),
                is_multimodal.to(dev),
            )

        return super(cls, self).embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    setattr(_embed_input_ids, _THINKER_EMBED_PATCHED, True)
    cls.embed_input_ids = _embed_input_ids
    logger.info(
        "Applied TPU patch: Qwen2.5-Omni Thinker embed_input_ids mask device alignment."
    )


def _patch_audio_chunk_and_pad() -> None:
    """Use exact integer ceiling division on CPU in ``chunk_and_pad_features``.

    TODO: Remove once ``transformers`` replaces
    ``torch.ceil(feature_lens / (n_window * 2))`` with integer ceiling division
    in ``modeling_qwen2_5_omni.chunk_and_pad_features``.

    Problem: On TPU, float32 division of exact multiples (e.g. ``800 / 200``)
    can overshoot by 1 ULP, causing ``torch.ceil`` to produce an extra chunk
    and ``input_features.T.split(chunk_lengths.tolist(), dim=0)`` to fail on
    whole-window audio lengths.
    Fix: Compute ``chunk_lengths`` on CPU with exact integer arithmetic, then
    move the small 1-D tensor back to ``feature_lens.device``.
    """
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as hf_mod

    orig = hf_mod.chunk_and_pad_features
    if getattr(orig, _AUDIO_CHUNK_PATCHED, False):
        return

    @functools.wraps(orig)
    def _chunk_and_pad_features(
        input_features: torch.Tensor,
        feature_lens: torch.Tensor,
        n_window: int,
        kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if kwargs is not None:
            padded_feature = kwargs.pop("padded_feature", None)
            chunk_lengths = kwargs.pop("chunk_lengths", None)
            if padded_feature is not None and chunk_lengths is not None:
                return padded_feature, chunk_lengths

        window = n_window * 2
        lens_list: list[int] = []
        for raw_len in feature_lens.detach().cpu().tolist():
            length = int(raw_len)
            full, rem = divmod(length, window)
            lens_list.extend([window] * full)
            if rem:
                lens_list.append(rem)

        chunk_list = input_features.T.split(lens_list, dim=0)
        padded_feature = nn.utils.rnn.pad_sequence(
            chunk_list, batch_first=True
        ).transpose(1, 2)
        chunk_lengths = torch.tensor(
            lens_list, dtype=torch.long, device=feature_lens.device
        )
        return padded_feature, chunk_lengths

    setattr(_chunk_and_pad_features, _AUDIO_CHUNK_PATCHED, True)
    hf_mod.chunk_and_pad_features = _chunk_and_pad_features
    logger.info(
        "Applied TPU patch: exact CPU chunk lengths in Qwen2.5-Omni audio encoder."
    )


def patch_qwen2_5_omni_thinker_only_pipeline() -> None:
    """Clear the unused downstream hook on ``qwen2_5_omni_thinker_only``.

    TODO: Remove once upstream ``vllm-omni`` drops
    ``custom_process_next_stage_input_func`` and sets
    ``engine_output_type="text"`` on ``QWEN2_5_OMNI_THINKER_ONLY_PIPELINE``
    (matching ``QWEN3_OMNI_THINKER_ONLY_PIPELINE``).

    Problem: ``QWEN2_5_OMNI_THINKER_ONLY_PIPELINE`` has only Stage 0 (no
    downstream stage) and leaves ``supports_native_mrv2_data_plane=False``, yet
    retains ``engine_output_type="latent"`` and
    ``custom_process_next_stage_input_func="...thinker2talker_full_payload"``.
    ``needs_omni_connector`` therefore returns True for a standalone
    single-stage run, and ``VllmOmniConfig`` rejects overriding those two
    fields through deploy-YAML ``engine_extras``.
    Fix: Replace Stage 0 in ``OMNI_PIPELINES["qwen2_5_omni_thinker_only"]``
    with ``engine_output_type="text"`` and
    ``custom_process_next_stage_input_func=None`` (covers ``vllm serve --omni``,
    which loads general plugins before resolving configs), and also clear the
    same two fields in ``OmniEngineArgs.create_model_config`` when no connector
    edge is configured and ``supports_native_mrv2_data_plane`` is False (covers
    offline ``Omni(...)``, which resolves configs before loading general
    plugins).
    """
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
    from vllm_omni.config.stage_config import PipelineConfig
    from vllm_omni.engine.arg_utils import OmniEngineArgs

    cfg = OMNI_PIPELINES.get("qwen2_5_omni_thinker_only")
    if isinstance(cfg, PipelineConfig) and len(cfg.stages) == 1:
        stage0 = cfg.stages[0]
        if (
            stage0.custom_process_next_stage_input_func is not None
            or stage0.engine_output_type != "text"
        ):
            OMNI_PIPELINES["qwen2_5_omni_thinker_only"] = dataclasses.replace(
                cfg,
                stages=(
                    dataclasses.replace(
                        stage0,
                        engine_output_type="text",
                        custom_process_next_stage_input_func=None,
                    ),
                ),
            )
            logger.info(
                "Applied TPU patch: cleared unused downstream hook on "
                "qwen2_5_omni_thinker_only pipeline."
            )

    orig_create = OmniEngineArgs.create_model_config
    if not getattr(orig_create, _ENGINE_ARGS_PATCHED, False):

        @functools.wraps(orig_create)
        def _create_model_config(self: Any, *args: Any, **kwargs: Any) -> Any:
            if (
                self.custom_process_next_stage_input_func == _QWEN2_5_THINKER2TALKER
                and not self.supports_native_mrv2_data_plane
                and not self.stage_connector_spec
            ):
                self.custom_process_next_stage_input_func = None
                self.engine_output_type = "text"
            return orig_create(self, *args, **kwargs)

        setattr(_create_model_config, _ENGINE_ARGS_PATCHED, True)
        OmniEngineArgs.create_model_config = _create_model_config


def _block_sparse_attention_math(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_size: int,
    look_backward_block: int = 0,
    look_ahead_block: int = 0,
) -> torch.Tensor:
    """Explicit-math equivalent of ``qwen2_5_omni_token2wav.block_sparse_attention``."""
    batch_size, num_heads, seq_len, head_dim = query.shape
    num_blocks = -(-seq_len // block_size)
    pad = num_blocks * block_size - seq_len
    if pad:
        query, key, value = (F.pad(t, (0, 0, 0, pad)) for t in (query, key, value))
    blocked_shape = (batch_size, num_heads, num_blocks, block_size, head_dim)
    query = query.view(blocked_shape)
    key = key.view(blocked_shape)
    value = value.view(blocked_shape)

    has_neighbours = look_backward_block > 0 or look_ahead_block > 0
    key_valid: torch.Tensor | None = None
    if pad or has_neighbours:
        pos = torch.arange(num_blocks * block_size, device=query.device)
        key_valid = (pos < seq_len).view(num_blocks, block_size)

    if not has_neighbours:
        keys, values, valid = key, value, key_valid
    else:
        assert key_valid is not None
        keys_list, values_list, valids_list = [], [], []
        for offset in range(-look_backward_block, look_ahead_block + 1):
            if offset == 0:
                keys_list.append(key)
                values_list.append(value)
                valids_list.append(key_valid)
                continue
            shifted_key = torch.zeros_like(key)
            shifted_value = torch.zeros_like(value)
            shifted_valid = torch.zeros_like(key_valid)
            if offset > 0 and offset < num_blocks:
                shifted_key[:, :, : num_blocks - offset] = key[:, :, offset:]
                shifted_value[:, :, : num_blocks - offset] = value[:, :, offset:]
                shifted_valid[: num_blocks - offset] = key_valid[offset:]
            elif offset < 0 and -offset < num_blocks:
                shifted_key[:, :, -offset:] = key[:, :, : num_blocks + offset]
                shifted_value[:, :, -offset:] = value[:, :, : num_blocks + offset]
                shifted_valid[-offset:] = key_valid[: num_blocks + offset]
            keys_list.append(shifted_key)
            values_list.append(shifted_value)
            valids_list.append(shifted_valid)
        keys = torch.cat(keys_list, dim=3)
        values = torch.cat(values_list, dim=3)
        valid = torch.cat(valids_list, dim=1)

    scores = torch.matmul(query.float(), keys.float().transpose(-2, -1)) * (
        head_dim**-0.5
    )
    if valid is not None:
        scores = scores.masked_fill(~valid.view(1, 1, num_blocks, 1, -1), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, values.float()).to(query.dtype)
    return out.reshape(batch_size, num_heads, num_blocks * block_size, head_dim)[
        :, :, :seq_len
    ]


def _patch_token2wav_block_sparse_attention() -> None:
    """Replace 5-D masked SDPA in Token2Wav ``block_sparse_attention`` on TPU.

    TODO: Remove once the pinned ``torch_tpu`` release supports 5-D Q/K/V with
    a query-broadcast boolean mask in ``F.scaled_dot_product_attention``
    (see ``google-pytorch/torch_tpu#5677``).

    Problem: ``block_sparse_attention`` passes 5-D
    ``(B, H, num_blocks, block_size, D)`` Q/K/V and a ``(1, 1, num_blocks, 1, K)``
    boolean mask to ``F.scaled_dot_product_attention``. On ``torch_tpu`` 0.2.0
    both the default ``scaled_dot_product_cudnn_attention`` lowering and
    ``SDPBackend.MATH``'s ``scaled_dot_product_fused_attention_overrideable``
    fail with ``number of output elements (B*H*N) doesn't match expected (N)``.
    Fix: Compute the small per-block attention (e.g. 24-72 mel frames) with
    explicit FP32 ``matmul`` + ``masked_fill`` + ``softmax`` on TPU.
    """
    from vllm_omni.model_executor.models.qwen2_5_omni import (
        qwen2_5_omni_token2wav as t2w_mod,
    )

    orig = t2w_mod.block_sparse_attention
    if getattr(orig, _BLOCK_SPARSE_ATTN_PATCHED, False):
        return

    @functools.wraps(orig)
    def _math_block_sparse_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_size: int,
        look_backward_block: int = 0,
        look_ahead_block: int = 0,
    ) -> torch.Tensor:
        if query.device.type != "tpu":
            return orig(
                query,
                key,
                value,
                block_size,
                look_backward_block=look_backward_block,
                look_ahead_block=look_ahead_block,
            )
        return _block_sparse_attention_math(
            query,
            key,
            value,
            block_size,
            look_backward_block=look_backward_block,
            look_ahead_block=look_ahead_block,
        )

    setattr(_math_block_sparse_attention, _BLOCK_SPARSE_ATTN_PATCHED, True)
    t2w_mod.block_sparse_attention = _math_block_sparse_attention
    logger.info(
        "Applied TPU patch: explicit-math SDPA for Qwen2.5-Omni Token2Wav "
        "block_sparse_attention."
    )


def maybe_patch_qwen2_5_omni(architectures: Sequence[str] | None) -> bool:
    """Install Qwen2.5-Omni TPU patches when loading a Qwen2.5-Omni stage."""
    if not architectures or not _QWEN2_5_OMNI_ARCHITECTURES.intersection(architectures):
        return False
    _patch_thinker_embed_input_ids()
    _patch_audio_chunk_and_pad()
    _patch_token2wav_block_sparse_attention()
    patch_kaiser_sinc_filter1d_cpu()
    return True
