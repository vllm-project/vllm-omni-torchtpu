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
"""Per-step hidden-state payloads for vLLM-Omni AR stages with latent output.

An AR stage with ``engine_output_type="latent"`` (MammothModa2) hands the
hidden states of every token it computes to the next stage. vLLM-Omni's
GPUARModelRunner attaches each request's rows for the step to
``ModelRunnerOutput.multimodal_outputs`` as ``{"hidden": <cpu tensor>}``.
OmniARScheduler.update_from_output reads that list by request index, and the
stage's MultimodalOutputProcessor concatenates the steps into
``completion.multimodal_output["latent"]``: prompt tokens plus generated
tokens, less the last token, which is sampled but never computed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from vllm.model_executor.models.interfaces import supports_mrope

HIDDEN_PAYLOAD_KEY = "hidden"
_HIDDEN_PAYLOAD_OUTPUT_TYPES = frozenset({"latent"})
_INNER_MODEL_ATTRS = ("model", "ar", "language_model")


def wants_hidden_payload(model_config: Any) -> bool:
    """True when the stage must emit per-token hidden states each step."""
    output_type = getattr(model_config, "engine_output_type", None) or ""
    return str(output_type).lower() in _HIDDEN_PAYLOAD_OUTPUT_TYPES


def delegate_wrapped_mrope(model: Any) -> None:
    """Forward ``SupportsMRoPE`` from an inner AR model to a wrapper model.

    vLLM-Omni stage wrappers (such as ``MammothModa2ForConditionalGeneration``)
    hold the M-RoPE-capable VL backbone on ``self.model`` / ``self.ar`` and
    forward ``embed_input_ids`` / ``forward`` / ``compute_logits``, while
    ``GPUModelRunner._init_mrope_positions`` checks ``supports_mrope`` on the
    outer wrapper.
    """
    if model is None or supports_mrope(model):
        return
    for attr in _INNER_MODEL_ATTRS:
        inner = getattr(model, attr, None)
        if inner is not None and supports_mrope(inner):
            model.supports_mrope = True
            model.get_mrope_input_positions = inner.get_mrope_input_positions
            if hasattr(inner, "recompute_mrope_positions") and not hasattr(
                model, "recompute_mrope_positions"
            ):
                model.recompute_mrope_positions = inner.recompute_mrope_positions
            return


def _decode_entry(entry: Any) -> Any:
    tensor_data = getattr(entry, "tensor_data", None)
    if tensor_data is not None:
        dtype_str = str(getattr(entry, "tensor_dtype", "float32")).removeprefix(
            "torch."
        )
        shape = tuple(int(d) for d in getattr(entry, "tensor_shape", ()))
        np_dtype = getattr(np, dtype_str)
        arr = np.frombuffer(tensor_data, dtype=np_dtype).copy().reshape(shape)
        return torch.from_numpy(arr)
    list_data = getattr(entry, "list_data", None)
    if list_data is not None:
        return list(list_data)
    return getattr(entry, "scalar_data", entry)


def _set_nested(target: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = target
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def decode_additional_information(payload: Any) -> dict[str, Any]:
    """Decode an ``AdditionalInformationPayload`` or mapping into a dict."""
    if payload is None:
        return {}
    entries = getattr(payload, "entries", None)
    if isinstance(entries, Mapping):
        decoded: dict[str, Any] = {}
        for key, entry in entries.items():
            _set_nested(decoded, str(key), _decode_entry(entry))
        return decoded
    if isinstance(payload, Mapping):
        decoded = {}
        for key, value in payload.items():
            _set_nested(decoded, str(key), value)
        return decoded
    return {}


def _find_constraints_owner(model: Any) -> Any | None:
    if model is None:
        return None
    if callable(getattr(model, "_apply_t2i_token_constraints", None)):
        return model
    for attr in _INNER_MODEL_ATTRS:
        inner = getattr(model, attr, None)
        if inner is not None and callable(
            getattr(inner, "_apply_t2i_token_constraints", None)
        ):
            return inner
    return None


class OmniRuntimeInfoTracker:
    """Per-request vLLM-Omni ``additional_information`` tracker for TPU runner.

    Keeps ``_last_runtime_additional_information`` as ``None`` while compiled
    ``compute_selected_logits`` / ``compute_logits_from_hidden_states`` graphs
    execute (avoiding TorchDynamo guards on ``generated_len``), then applies
    the model's ``_apply_t2i_token_constraints`` eagerly on the active request
    rows immediately afterward.
    """

    def __init__(self) -> None:
        self._by_req_id: dict[str, dict[str, Any]] = {}

    def __bool__(self) -> bool:
        return bool(self._by_req_id)

    def any_in(self, req_id_to_index: Mapping[str, int]) -> bool:
        return bool(self._by_req_id) and any(
            req_id in req_id_to_index for req_id in self._by_req_id
        )

    def update_from_scheduler_output(self, scheduler_output: Any) -> None:
        for req_id in getattr(scheduler_output, "finished_req_ids", None) or ():
            self._by_req_id.pop(req_id, None)
        for new_req in getattr(scheduler_output, "scheduled_new_reqs", None) or ():
            req_id = getattr(new_req, "req_id", None)
            if req_id is None:
                continue
            merged: dict[str, Any] = {}
            info = decode_additional_information(
                getattr(new_req, "additional_information", None)
            )
            if info:
                merged.update(info)
            buf = getattr(new_req, "model_intermediate_buffer", None)
            if isinstance(buf, Mapping) and buf:
                merged.update(buf)
            if merged:
                self._by_req_id[req_id] = merged
            else:
                self._by_req_id.pop(req_id, None)
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        cached_info = getattr(cached, "additional_information", None)
        if isinstance(cached_info, Mapping):
            for req_id, raw_info in cached_info.items():
                decoded = decode_additional_information(raw_info)
                if decoded:
                    self._by_req_id.setdefault(req_id, {}).update(decoded)

    def apply_logits_constraints(
        self,
        model: Any,
        logits: torch.Tensor,
        req_ids: Sequence[str],
        num_output_tokens: Callable[[str], int | None],
    ) -> torch.Tensor:
        if (
            not self._by_req_id
            or not req_ids
            or logits.ndim != 2
            or logits.shape[0] == 0
        ):
            return logits
        owner = _find_constraints_owner(model)
        if owner is None:
            return logits
        num_reqs = min(len(req_ids), int(logits.shape[0]))
        runtime_infos: list[dict[str, Any]] = []
        has_any = False
        for req_id in req_ids[:num_reqs]:
            base_info = self._by_req_id.get(req_id)
            if base_info:
                info = dict(base_info)
                info["generated_len"] = num_output_tokens(req_id) or 0
                runtime_infos.append(info)
                has_any = True
            else:
                runtime_infos.append({})
        if not has_any:
            return logits
        active = logits[:num_reqs].clone()
        owner._last_runtime_additional_information = runtime_infos
        try:
            constrained = owner._apply_t2i_token_constraints(active)
        finally:
            owner._last_runtime_additional_information = None
        if int(logits.shape[0]) > num_reqs:
            return torch.cat([constrained, logits[num_reqs:]], dim=0)
        return constrained


class HiddenPayloadCollector:
    """Collect one step's hidden-state rows per request, on the host."""

    def __init__(self) -> None:
        self._rows: dict[str, torch.Tensor] = {}

    def add_chunk(
        self,
        hidden_states: torch.Tensor,
        req_ids: Sequence[str],
        query_start_loc: Sequence[int],
    ) -> None:
        """Copy a forward chunk's token-major hidden states to the host.

        ``query_start_loc[i]:query_start_loc[i + 1]`` are request ``i``'s rows
        in ``hidden_states``; rows past ``query_start_loc[len(req_ids)]`` are
        padding. Each request gets its own CPU tensor so serializing one does
        not carry the whole chunk's storage.
        """
        num_reqs = len(req_ids)
        if num_reqs == 0:
            return
        end = int(query_start_loc[num_reqs])
        host = hidden_states[:end].detach().to("cpu")
        for i, req_id in enumerate(req_ids):
            start, stop = int(query_start_loc[i]), int(query_start_loc[i + 1])
            self._rows[req_id] = host[start:stop].clone()

    def per_request_outputs(
        self, req_ids: Sequence[str], req_id_to_index: Mapping[str, int]
    ) -> list[dict[str, torch.Tensor] | None] | None:
        """``multimodal_outputs`` for ModelRunnerOutput, indexed like req_ids."""
        if not self._rows:
            return None
        outputs: list[dict[str, torch.Tensor] | None] = [None] * len(req_ids)
        for req_id, rows in self._rows.items():
            index = req_id_to_index.get(req_id)
            if index is not None and 0 <= index < len(outputs):
                outputs[index] = {HIDDEN_PAYLOAD_KEY: rows}
        return outputs
