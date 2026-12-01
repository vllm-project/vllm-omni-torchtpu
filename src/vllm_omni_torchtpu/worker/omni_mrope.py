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
"""Precomputed decode M-RoPE position support for vLLM-Omni AR models on TPU.

Models that generate discrete 2D spatial image tokens in AR stages (such as
GLM-Image's ``GlmImageForConditionalGeneration``) declare
``precomputed_mrope_decode = True`` and return positions covering both prefill
and decode tokens (preview grid + target grid + terminal EOS) from
``get_mrope_input_positions``. Upstream ``GPUModelRunner`` only reads the
prefill slice of ``req.mrope_positions`` and uses linear 1D increments for
decode; ``OmniGPUModelRunner`` overwrites the decode slice with the
precomputed 2D spatial positions and forwards ``target_h``/``target_w`` from
``sampling_params.extra_args``.

Detection is structural so the TPU runner does not import ``vllm_omni``.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

from vllm.model_executor.models.interfaces import supports_mrope
from vllm.utils import length_from_prompt_token_ids_or_embeds


def _filter_mrope_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    allowed = set(sig.parameters)
    return {k: v for k, v in kwargs.items() if k in allowed}


def init_precomputed_mrope_positions(runner: Any, req_state: Any) -> bool:
    """Initialize M-RoPE positions for ``precomputed_mrope_decode`` models.

    Returns ``True`` when handled, ``False`` when the model does not opt into
    ``precomputed_mrope_decode`` so the caller runs standard upstream logic.
    """
    model = runner.get_model()
    if not getattr(model, "precomputed_mrope_decode", False):
        return False

    assert supports_mrope(model), "M-RoPE support is not implemented."
    mrope_features = [f for f in req_state.mm_features if f.modality != "prompt_embeds"]

    if req_state.prompt_token_ids is not None:
        input_tokens = req_state.prompt_token_ids
    elif req_state.prompt_embeds is not None:
        input_tokens = list(range(int(req_state.prompt_embeds.shape[0])))
    else:
        raise ValueError("M-RoPE requires either prompt_token_ids or prompt_embeds.")

    image_grid_thw: list[Any] = []
    for mm_feature in mrope_features:
        mm_item = getattr(mm_feature, "data", None)
        if mm_item is None:
            continue
        mm_input = mm_item.get_data()
        if (grid := mm_input.get("image_grid_thw")) is not None:
            image_grid_thw.append(grid.tolist())

    sp = getattr(req_state, "sampling_params", None)
    sp_extra_args = getattr(sp, "extra_args", None) if sp is not None else None
    kwargs: dict[str, Any] = {
        "mm_features": mrope_features,
        "hf_config": runner.model_config.hf_config,
    }
    if image_grid_thw:
        kwargs["image_grid_thw"] = image_grid_thw
    if isinstance(sp_extra_args, Mapping):
        if (target_h := sp_extra_args.get("target_h")) is not None:
            kwargs["target_h"] = target_h
        if (target_w := sp_extra_args.get("target_w")) is not None:
            kwargs["target_w"] = target_w

    fn = model.get_mrope_input_positions
    req_state.mrope_positions, req_state.mrope_position_delta = fn(
        input_tokens,
        **_filter_mrope_kwargs(fn, kwargs),
    )
    return True


def fixup_precomputed_mrope_decode_positions(
    runner: Any, scheduler_output: Any
) -> None:
    """Overwrite linear decode M-RoPE positions with precomputed 2D positions."""
    if not getattr(runner.get_model(), "precomputed_mrope_decode", False):
        return

    mrope_pos_ptr = 0
    for index, req_id in enumerate(runner.input_batch.req_ids):
        if req_id is None:
            continue
        req = runner.requests[req_id]
        assert req.mrope_positions is not None

        num_computed_tokens = int(runner.input_batch.num_computed_tokens_cpu[index])
        num_scheduled_tokens = int(scheduler_output.num_scheduled_tokens[req_id])
        num_prompt_tokens = length_from_prompt_token_ids_or_embeds(
            req.prompt_token_ids, req.prompt_embeds
        )

        if num_computed_tokens + num_scheduled_tokens > num_prompt_tokens:
            prompt_part_len = max(0, num_prompt_tokens - num_computed_tokens)
            completion_part_len = max(0, num_scheduled_tokens - prompt_part_len)
        else:
            prompt_part_len = num_scheduled_tokens
            completion_part_len = 0

        mrope_pos_ptr += prompt_part_len

        if completion_part_len > 0:
            dst_start = mrope_pos_ptr
            decode_start = num_computed_tokens + prompt_part_len
            decode_end = decode_start + completion_part_len
            total_precomputed = int(req.mrope_positions.shape[1])

            if decode_end <= total_precomputed:
                runner.mrope_positions.cpu[
                    :, dst_start : dst_start + completion_part_len
                ] = req.mrope_positions[:, decode_start:decode_end]

            mrope_pos_ptr += completion_part_len
