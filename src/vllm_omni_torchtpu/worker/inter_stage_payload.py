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
"""Stateless inter-stage payload staging, cutting, splitting, and output helpers."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from typing import Any, NamedTuple

import torch
from vllm.v1.outputs import ModelRunnerOutput
from vllm_omni.data_entry_keys import flatten_payload, unflatten_payload
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.utils.mm_outputs import (
    partition_flat_payload,
    partition_payload_list,
)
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


def unwrap_model(model: Any) -> Any:
    """Return the underlying module beneath ``torch.compile`` wrappers."""
    return getattr(model, "_orig_mod", model)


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


def _unwrap_per_req_list(
    values: list[Any], req_idx: int, label: str
) -> tuple[bool, Any]:
    """Select one request's item from a singleton or batch-aligned list."""
    if len(values) == 1:
        return True, values[0]
    if 0 <= req_idx < len(values):
        return True, values[req_idx]
    logger.error(
        "Misaligned %s list of length %d for req_idx %d; dropping key.",
        label,
        len(values),
        req_idx,
    )
    return False, None


def _slice_token_tensor(
    tensor: torch.Tensor,
    tok_start: int | None,
    tok_end: int | None,
    *,
    label: str,
) -> torch.Tensor:
    if tok_start is not None and tok_end is not None:
        if tok_start < 0 or tok_end < tok_start:
            raise ValueError(
                f"Invalid token slice [{tok_start}, {tok_end}) for inter-stage {label}."
            )
        if tensor.shape[0] < tok_end:
            raise ValueError(
                f"Inter-stage {label} has {tensor.shape[0]} rows, "
                f"smaller than slice end {tok_end}."
            )
        sliced = tensor[tok_start:tok_end]
    else:
        sliced = tensor
    cpu_val = detach_to_cpu(sliced)
    # Clone narrow CPU views so padded XLA staging buffers can be freed.
    if tensor.device.type == "cpu" and cpu_val.shape[0] < tensor.shape[0]:
        cpu_val = cpu_val.clone()
    return cpu_val


def slice_inter_stage_payload(
    raw_mm: dict[str, Any],
    req_idx: int,
    tok_start: int | None,
    tok_end: int | None,
) -> dict[str, Any]:
    """Slice one chunk's ``multimodal_outputs`` for a single request onto CPU.

    Follows ``unwrap_combined_payload_value`` in ``vllm-omni@0.34.0``
    (``vllm_omni/worker/output/payload_build.py``) for per-request lists:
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
                    layers[lk] = _slice_token_tensor(
                        lt, tok_start, tok_end, label=f"hidden_states.layers[{lk!r}]"
                    )
                else:
                    layers[lk] = detach_to_cpu(lt)
            payload["hidden_states"] = {"layers": layers}
        elif key == "codes" and isinstance(val, dict):
            codes = {}
            for ck, cv in val.items():
                if isinstance(cv, torch.Tensor):
                    codes[ck] = _slice_token_tensor(
                        cv, tok_start, tok_end, label=f"codes[{ck!r}]"
                    )
                elif isinstance(cv, list):
                    keep, item = _unwrap_per_req_list(cv, req_idx, f"codes[{ck!r}]")
                    if keep:
                        codes[ck] = detach_to_cpu(item)
                else:
                    codes[ck] = detach_to_cpu(cv)
            payload["codes"] = codes
        elif key == "embed" and isinstance(val, dict):
            embed = {}
            for ek, ev in val.items():
                if isinstance(ev, list):
                    keep, item = _unwrap_per_req_list(ev, req_idx, f"embed[{ek!r}]")
                    if not keep:
                        continue
                else:
                    item = ev
                embed[ek] = detach_to_cpu(item)
            payload["embed"] = embed
        elif key == "meta" and isinstance(val, dict):
            meta = {}
            for mk, mv in val.items():
                if isinstance(mv, torch.Tensor) and mv.ndim >= 1:
                    meta[mk] = _slice_token_tensor(
                        mv, tok_start, tok_end, label=f"meta[{mk!r}]"
                    )
                elif isinstance(mv, list):
                    keep, item = _unwrap_per_req_list(mv, req_idx, f"meta[{mk!r}]")
                    if keep:
                        meta[mk] = detach_to_cpu(item)
                else:
                    meta[mk] = detach_to_cpu(mv)
            payload["meta"] = meta
        elif isinstance(val, list):
            keep, item = _unwrap_per_req_list(val, req_idx, repr(key))
            if keep:
                payload[key] = detach_to_cpu(item)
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
                # Only codes["audio"] is token-axis aligned; per-request tensors
                # like Qwen3-TTS codes["ref"] must not be duplicated across chunks.
                if (
                    ck == "audio"
                    and isinstance(prev, torch.Tensor)
                    and isinstance(cv, torch.Tensor)
                ):
                    codes[ck] = torch.cat([prev, cv], dim=0)
                elif prev is None or (
                    isinstance(prev, torch.Tensor) and prev.numel() == 0
                ):
                    codes[ck] = cv
            merged["codes"] = codes
        elif (
            key == "meta"
            and isinstance(val, dict)
            and isinstance(merged.get("meta"), dict)
        ):
            meta = dict(merged["meta"])
            for mk, mv in val.items():
                prev = meta.get(mk)
                if (
                    isinstance(prev, torch.Tensor)
                    and isinstance(mv, torch.Tensor)
                    and prev.ndim >= 1
                    and mv.ndim >= 1
                ):
                    meta[mk] = torch.cat([prev, mv], dim=0)
                else:
                    meta[mk] = mv
            merged["meta"] = meta
        else:
            merged[key] = val
    return merged


def cut_chunk_outputs_by_request(
    req_ids: list[str],
    chunk_outputs: list[tuple[list[ChunkReqSpan], dict[str, Any]]],
) -> list[dict[str, Any]] | None:
    """Cut multi-chunk stage ``multimodal_outputs`` into one payload per request.

    Requests spanning multiple runner chunks have their per-token tensors
    concatenated in chunk order via :func:`merge_chunk_payload`. Returns a list
    aligned to ``req_ids``, or ``None`` when no chunk produced outputs.
    """
    if not chunk_outputs or not req_ids:
        return None
    payload_by_req_id: dict[str, dict[str, Any]] = {}
    for chunk_spans, raw_mm in chunk_outputs:
        for local_idx, span in enumerate(chunk_spans):
            sliced = slice_inter_stage_payload(
                raw_mm, local_idx, span.tok_start, span.tok_end
            )
            if span.req_id in payload_by_req_id:
                payload_by_req_id[span.req_id] = merge_chunk_payload(
                    payload_by_req_id[span.req_id], sliced
                )
            else:
                payload_by_req_id[span.req_id] = sliced
    if not payload_by_req_id:
        return None
    return [payload_by_req_id.get(rid, {}) for rid in req_ids]


def has_client_payload_keys(raw_mm: dict[str, Any]) -> bool:
    """Return True when ``raw_mm`` contains any client-facing multimodal key."""
    if not raw_mm:
        return False
    _, client_mm = partition_flat_payload(flatten_payload(raw_mm))
    return bool(client_mm)


def split_stage_and_client_payloads(
    per_req_payloads: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any] | None] | None, list[dict[str, Any] | None] | None]:
    """Split per-request payloads into next-stage vs. client multimodal outputs.

    Reuses upstream ``flatten_payload`` and ``partition_payload_list`` from
    ``vllm-omni@0.34.0`` so inter-stage connector keys (e.g., ``codes.audio``,
    ``hidden_states.layer_*``, ``embed.*``) and client-facing keys (e.g.,
    ``audio``, ``sr``, ``codec_frames``, ``model_outputs``) follow the exact
    same routing contract as ``OmniARModelRunner``.
    """
    if not per_req_payloads:
        return None, None
    return partition_payload_list(
        [flatten_payload(payload) for payload in per_req_payloads]
    )
