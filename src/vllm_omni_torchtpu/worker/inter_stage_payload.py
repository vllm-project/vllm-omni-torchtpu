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
"""Stateless inter-stage payload decoding, slicing, and output-promotion helpers."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from typing import Any, NamedTuple

import torch
from vllm.v1.outputs import ModelRunnerOutput
from vllm_omni.data_entry_keys import unflatten_payload
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

_MODEL_RUNNER_OUTPUT_FIELDS = tuple(f.name for f in dataclass_fields(ModelRunnerOutput))
_OMNI_EXTRA_OUTPUT_ATTRS = (
    "multimodal_outputs",
    "inter_stage_outputs",
    "omni_connector_output",
    "_duplex_perf_chunks",
    "full_payload_token_ranges",
    "full_payload_prefix_cache_keys",
    "kv_extracted_req_ids",
    "sampled_token_ids_materialized",
    "pending_generation_req_ids",
)


class ChunkReqSpan(NamedTuple):
    """Token slice ``[tok_start, tok_end)`` for one request inside a runner chunk."""

    req_id: str
    batch_idx: int
    tok_start: int
    tok_end: int


def to_omni_model_runner_output(output: ModelRunnerOutput) -> OmniModelRunnerOutput:
    """Promote a base ``ModelRunnerOutput`` to ``OmniModelRunnerOutput``.

    ``TpuMultiprocExecutor`` serializes worker replies across processes; using
    ``OmniModelRunnerOutput`` guarantees Omni fields such as
    ``omni_connector_output`` and ``multimodal_outputs`` survive IPC and avoids
    mutating shared singletons like ``EMPTY_MODEL_RUNNER_OUTPUT``.
    """
    if isinstance(output, OmniModelRunnerOutput):
        return output
    omni_out = OmniModelRunnerOutput(
        **{name: getattr(output, name) for name in _MODEL_RUNNER_OUTPUT_FIELDS}
    )
    for attr in _OMNI_EXTRA_OUTPUT_ATTRS:
        val = getattr(output, attr, None)
        if val is not None:
            setattr(omni_out, attr, val)
    return omni_out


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


def _collect_tpu_tensors(value: Any, out: list[torch.Tensor]) -> None:
    if isinstance(value, torch.Tensor):
        if value.device.type == "tpu":
            out.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_tpu_tensors(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_tpu_tensors(item, out)


def _stage_to_cpu_nonblocking(value: Any, device_refs: list[torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        t = value.detach()
        if t.device.type != "cpu":
            device_refs.append(t)
            return t.to("cpu", non_blocking=True)
        return t
    if isinstance(value, dict):
        return {k: _stage_to_cpu_nonblocking(v, device_refs) for k, v in value.items()}
    if isinstance(value, list):
        return [_stage_to_cpu_nonblocking(item, device_refs) for item in value]
    if isinstance(value, tuple):
        return tuple(_stage_to_cpu_nonblocking(item, device_refs) for item in value)
    return value


class StagedInterStageOutputs:
    """Non-blocking TPU->CPU copy state for inter-stage chunk payloads.

    Mirrors ``AsyncTPUCopyState`` in ``vllm_torchtpu``: deferred TPU graphs
    (including TP collectives such as ``VocabParallelEmbedding`` for Thinker
    ``tts_embeds``) are flushed on every TP rank on the main worker thread, and
    only the data-transfer rank enqueues non-blocking D2H copies of full
    bucketed tensors before recording a ``torch.tpu.Event``. ``wait()`` runs
    safely on ``MultiprocExecutor``'s background ``async_output_busy_loop``
    thread without issuing any TPU ops, then releases source device refs so
    subsequent per-request slicing runs purely on CPU tensors.
    """

    def __init__(
        self,
        chunks_cpu: list[tuple[list[ChunkReqSpan], dict[str, Any]]],
        device_refs: list[torch.Tensor],
        copy_event: Any | None,
    ) -> None:
        self._chunks_cpu = chunks_cpu
        self._device_refs: list[torch.Tensor] | None = device_refs
        self._copy_event = copy_event

    def wait(self) -> list[tuple[list[ChunkReqSpan], dict[str, Any]]]:
        if self._copy_event is not None:
            self._copy_event.synchronize()
            self._copy_event = None
        self._device_refs = None
        return self._chunks_cpu


def stage_chunk_outputs_d2h(
    chunk_outputs: list[tuple[list[ChunkReqSpan], dict[str, Any]]],
    *,
    needs_d2h: bool,
) -> StagedInterStageOutputs | None:
    """Flush deferred TPU inter-stage graphs in lockstep and stage async D2H."""
    if not chunk_outputs:
        return None
    tpu_tensors: list[torch.Tensor] = []
    for _, raw_mm in chunk_outputs:
        _collect_tpu_tensors(raw_mm, tpu_tensors)
    if tpu_tensors:
        synchronize_tensors(tpu_tensors, wait=False)
    if not needs_d2h:
        return None
    device_refs: list[torch.Tensor] = []
    staged_chunks = [
        (spans, _stage_to_cpu_nonblocking(raw_mm, device_refs))
        for spans, raw_mm in chunk_outputs
    ]
    copy_event = None
    if any(t.device.type == "tpu" for t in device_refs):
        copy_event = torch.tpu.Event()
        copy_event.record()
    return StagedInterStageOutputs(staged_chunks, device_refs, copy_event)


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
        if key == "hidden" and isinstance(val, torch.Tensor):
            sliced = (
                val[tok_start:tok_end]
                if tok_start is not None and tok_end is not None
                else val
            )
            cpu_val = detach_to_cpu(sliced)
            # Clone narrow CPU views so bucketed staging buffers can be freed.
            if val.device.type == "cpu" and cpu_val.shape[0] < val.shape[0]:
                cpu_val = cpu_val.clone()
            payload["hidden"] = cpu_val
        elif key == "hidden_states" and isinstance(val, dict) and "layers" in val:
            layers = {}
            for lk, lt in val["layers"].items():
                if isinstance(lt, torch.Tensor):
                    sliced = (
                        lt[tok_start:tok_end]
                        if tok_start is not None and tok_end is not None
                        else lt
                    )
                    cpu_val = detach_to_cpu(sliced)
                    # Clone narrow CPU views so bucketed staging buffers can be freed.
                    if lt.device.type == "cpu" and cpu_val.shape[0] < lt.shape[0]:
                        cpu_val = cpu_val.clone()
                    layers[lk] = cpu_val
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
                    cpu_val = detach_to_cpu(sliced)
                    if cv.device.type == "cpu" and cpu_val.shape[0] < cv.shape[0]:
                        cpu_val = cpu_val.clone()
                    codes[ck] = cpu_val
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
            key == "hidden"
            and isinstance(val, torch.Tensor)
            and isinstance(merged.get("hidden"), torch.Tensor)
        ):
            merged["hidden"] = torch.cat([merged["hidden"], val], dim=0)
        elif (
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
