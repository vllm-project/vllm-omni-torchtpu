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
"""Stateless inter-stage payload decoding, slicing, and chunk-merging helpers."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
from vllm_omni.data_entry_keys import unflatten_payload
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class ChunkReqSpan(NamedTuple):
    """Token slice ``[tok_start, tok_end)`` for one request inside a runner chunk."""

    req_id: str
    batch_idx: int
    tok_start: int
    tok_end: int


def detach_to_cpu(value: Any) -> Any:
    """Recursively detach and move tensors to CPU."""
    if isinstance(value, torch.Tensor):
        t = value.detach()
        return t.cpu() if t.device.type != "cpu" else t
    if isinstance(value, dict):
        return {k: detach_to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [detach_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(detach_to_cpu(item) for item in value)
    return value


def decode_additional_info(info: Any) -> dict[str, Any]:
    """Deserialize and unflatten an Omni ``additional_information`` payload.

    Mirrors ``_resolve_additional_information`` in ``vllm-omni@0.34.0``
    (``vllm_omni/worker_v2/model_states/intermediate_buffer.py``) without
    importing CUDA-only GPU ``InputBatch`` modules.
    """
    if not info:
        return {}
    decoded = deserialize_additional_information(info)
    if not isinstance(decoded, dict):
        return {}
    if any(isinstance(key, str) and "." in key for key in decoded):
        return unflatten_payload(decoded)
    return decoded


def slice_inter_stage_payload(
    raw_mm: dict[str, Any],
    req_idx: int,
    tok_start: int | None,
    tok_end: int | None,
) -> dict[str, Any]:
    """Slice a chunk's ``multimodal_outputs`` for one request and copy to CPU.

    Follows ``unwrap_combined_payload_value`` in ``vllm-omni@0.34.0``
    (``vllm_omni/worker/output/payload_build.py``) for ``embed`` lists:
    singleton lists are shared across the batch, aligned lists index by
    ``req_idx``, and misaligned non-singleton lists are logged and dropped.
    Callers on the async TPU scheduling path invoke this lazily inside
    ``get_output()`` so D2H copies do not block ``sample_tokens()``.
    """
    payload: dict[str, Any] = {}
    for key, val in raw_mm.items():
        if key == "hidden_states" and isinstance(val, dict) and "layers" in val:
            layers = {}
            for lk, lt in val["layers"].items():
                if isinstance(lt, torch.Tensor):
                    sliced = (
                        lt[tok_start:tok_end]
                        if tok_start is not None and tok_end is not None
                        else lt
                    )
                    layers[lk] = detach_to_cpu(sliced)
                else:
                    layers[lk] = detach_to_cpu(lt)
            payload["hidden_states"] = {"layers": layers}
        elif key == "codes" and isinstance(val, dict):
            codes = {}
            for ck, cv in val.items():
                if isinstance(cv, torch.Tensor):
                    if tok_start is not None and tok_end is not None:
                        if cv.shape[0] < tok_end:
                            raise ValueError(
                                f"Inter-stage codes[{ck!r}] has {cv.shape[0]} rows, "
                                f"smaller than slice end {tok_end}."
                            )
                        sliced = cv[tok_start:tok_end]
                    else:
                        sliced = cv
                    codes[ck] = detach_to_cpu(sliced)
                else:
                    codes[ck] = detach_to_cpu(cv)
            payload["codes"] = codes
        elif key == "embed" and isinstance(val, dict):
            embed = {}
            for ek, ev in val.items():
                if isinstance(ev, list):
                    if len(ev) == 1:
                        item = ev[0]
                    elif req_idx < len(ev):
                        item = ev[req_idx]
                    else:
                        logger.error(
                            "Misaligned embed[%r] list of length %d for req_idx %d; "
                            "dropping key.",
                            ek,
                            len(ev),
                            req_idx,
                        )
                        continue
                else:
                    item = ev
                embed[ek] = detach_to_cpu(item)
            payload["embed"] = embed
        else:
            payload[key] = detach_to_cpu(val)
    return payload


def merge_chunk_payload(
    existing: dict[str, Any], new_payload: dict[str, Any]
) -> dict[str, Any]:
    """Concatenate per-token payload tensors when a request spans multiple chunks."""
    merged = dict(existing)
    for key, val in new_payload.items():
        if (
            key == "hidden_states"
            and isinstance(val, dict)
            and "layers" in val
            and isinstance(merged.get("hidden_states"), dict)
            and "layers" in merged["hidden_states"]
        ):
            layers = dict(merged["hidden_states"]["layers"])
            for lk, lt in val["layers"].items():
                prev = layers.get(lk)
                if isinstance(prev, torch.Tensor) and isinstance(lt, torch.Tensor):
                    layers[lk] = torch.cat([prev, lt], dim=0)
                else:
                    layers[lk] = lt
            merged["hidden_states"] = {"layers": layers}
        elif (
            key == "codes"
            and isinstance(val, dict)
            and isinstance(merged.get("codes"), dict)
        ):
            codes = dict(merged["codes"])
            for ck, cv in val.items():
                prev = codes.get(ck)
                if isinstance(prev, torch.Tensor) and isinstance(cv, torch.Tensor):
                    codes[ck] = torch.cat([prev, cv], dim=0)
                else:
                    codes[ck] = cv
            merged["codes"] = codes
        else:
            merged[key] = val
    return merged


def gather_talker_buffers(
    buffers: dict[str, dict[str, Any]],
    chunk_spans: list[ChunkReqSpan],
    num_code_groups: int | None,
) -> list[dict[str, Any]]:
    """Collect per-request intermediate buffers aligned to ``chunk_spans``.

    When a warmup or uninitialized request shares a chunk with real requests,
    zero-fill missing ``codes["audio"]`` rows on CPU to match
    ``_detach_talker_preprocess`` and avoid mixed CPU/TPU ``torch.cat`` inside
    ``Qwen3OmniMoeForConditionalGeneration._align_codes_to_spans``.
    """
    info_list: list[dict[str, Any]] = []
    for span in chunk_spans:
        buf = buffers.get(span.req_id, {})
        span_len = max(0, span.tok_end - span.tok_start)
        codes = buf.get("codes", {}).get("audio")
        has_valid_codes = (
            isinstance(codes, torch.Tensor)
            and codes.ndim == 2
            and codes.shape[0] == span_len
        )
        if (
            not has_valid_codes
            and isinstance(num_code_groups, int)
            and num_code_groups > 0
        ):
            buf = {
                **buf,
                "codes": {
                    **buf.get("codes", {}),
                    "audio": torch.zeros((span_len, num_code_groups), dtype=torch.long),
                },
            }
        info_list.append(buf)
    return info_list
