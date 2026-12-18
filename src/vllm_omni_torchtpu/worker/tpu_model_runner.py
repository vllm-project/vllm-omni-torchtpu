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
"""Base TPU model runner for vLLM-Omni stages."""

import contextlib
from typing import Any

import torch
from vllm_omni.config import OmniModelConfig
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner


def _unwrap_model(model: Any) -> Any:
    """Return the underlying module when ``model`` is a ``torch.compile`` wrapper."""
    return getattr(model, "_orig_mod", model)


class OmniTPUModelRunner(TPUModelRunner):
    """Shared base for Omni runners on TPU (``vllm-omni@0.34.0``).

    Counterpart of ``OmniModelRunner`` in
    ``vllm_omni/worker_v2/omni_model_runner.py``: records which pipeline stage
    the runner serves (``model_stage``, ``stage_id``) and owns per-request
    ``model_intermediate_buffer`` state, leaving stage-specific behavior
    (connectors, talker multi-token prediction, generation outputs) to leaf
    runners (``TPUARModelRunner`` / ``TPUGenerationModelRunner``).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model_stage: str | None = None
        self.stage_id: int | None = None
        self.model_intermediate_buffer: dict[str, dict[str, Any]] = {}
        if isinstance(self.model_config, OmniModelConfig):
            self.model_stage = self.model_config.model_stage
            self.stage_id = self.model_config.stage_id

    def _store_buffer_value(
        self, dest: dict[str, Any], key: str, value: Any, resident_keys: set[str]
    ) -> None:
        """Store one runtime buffer value.

        Mirrors ``OmniIntermediateBuffer._store_value`` in ``vllm-omni@0.34.0``
        (``vllm_omni/worker_v2/model_states/intermediate_buffer.py``): clones
        ``resident_keys`` tensors (including inside lists) on device, copies
        non-resident device tensors to contiguous CPU tensors, and assigns
        non-tensor values as-is.
        """
        is_resident = key in resident_keys
        if isinstance(value, torch.Tensor):
            t = value.detach()
            dest[key] = (
                t.clone()
                if is_resident
                else (
                    t.cpu().contiguous() if t.device.type != "cpu" else t.contiguous()
                )
            )
        elif isinstance(value, list):
            stored: list[Any] = []
            for item in value:
                if isinstance(item, torch.Tensor):
                    t = item.detach()
                    stored.append(
                        t.clone()
                        if is_resident
                        else (
                            t.cpu().contiguous()
                            if t.device.type != "cpu"
                            else t.contiguous()
                        )
                    )
                else:
                    stored.append(item)
            dest[key] = stored
        else:
            dest[key] = value

    def _update_intermediate_buffer(
        self, req_id: str, update_dict: dict[str, Any] | None
    ) -> None:
        """Merge ``update_dict`` into ``model_intermediate_buffer[req_id]``.

        Mirrors ``OmniIntermediateBuffer.update`` in ``vllm-omni@0.34.0``
        (``vllm_omni/worker_v2/model_states/intermediate_buffer.py``): merges
        nested ``(type_key, qualifier)`` dicts, keeps
        ``gpu_resident_buffer_keys`` on device, unwraps ``torch.compile``
        wrappers, and updates ``req_state.additional_information_cpu``.
        """
        if not isinstance(update_dict, dict) or not update_dict:
            return
        model = getattr(self, "model", None)
        orig_model = _unwrap_model(model) if model is not None else None
        gpu_keys: set[tuple[str, str]] = getattr(
            orig_model, "gpu_resident_buffer_keys", set()
        )
        existing = self.model_intermediate_buffer.setdefault(req_id, {})
        for key, val in update_dict.items():
            if isinstance(val, dict):
                sub = existing.setdefault(key, {})
                sub_gpu_keys = {q for tk, q in gpu_keys if tk == key}
                for qual, sub_val in val.items():
                    self._store_buffer_value(sub, qual, sub_val, sub_gpu_keys)
            else:
                self._store_buffer_value(existing, key, val, set())
        req_state = self.requests.get(req_id)
        if req_state is not None:
            req_state.additional_information_cpu = existing

    def _replace_intermediate_buffer(
        self, req_id: str, update_dict: dict[str, Any] | None
    ) -> None:
        """Replace ``req_id``'s buffer entry while preserving existing ``meta`` keys.

        Preserves prior request-level ``meta`` entries (such as
        ``num_processed_tokens``, ``resumable``, ``global_request_id``,
        ``omni_final_stage_id``, and ``speaker``) not overwritten by
        ``update_dict``, and always rebinds ``req_state.additional_information_cpu``
        even when ``update_dict`` is empty.
        """
        if not isinstance(update_dict, dict):
            return
        previous = self.model_intermediate_buffer.get(req_id)
        previous_meta = previous.get("meta") if isinstance(previous, dict) else None
        fresh: dict[str, Any] = {}
        self.model_intermediate_buffer[req_id] = fresh
        if update_dict:
            self._update_intermediate_buffer(req_id, update_dict)
        if isinstance(previous_meta, dict) and previous_meta:
            meta = fresh.setdefault("meta", {})
            for key, val in previous_meta.items():
                if key not in meta:
                    meta[key] = val
        req_state = self.requests.get(req_id)
        if req_state is not None:
            req_state.additional_information_cpu = fresh

    def _sync_local_stage_payloads(self) -> None:
        """Move received full-payload inputs into ``model_intermediate_buffer``.

        Follows the legacy ``OmniConnectorModelRunnerMixin`` full-payload cache
        contract in ``vllm-omni@0.34.0``: under ``self._lock``, pops cached
        payloads for active requests not in
        ``_full_payload_pending_broadcast_req_ids`` and commits them via
        ``_replace_intermediate_buffer``.
        """
        cache = self._local_stage_payload_cache
        if not cache:
            return
        lock = getattr(self, "_lock", None)
        ctx = lock if lock is not None else contextlib.nullcontext()
        with ctx:
            if not cache:
                return
            active_req_ids = set(self.requests)
            pending = set(self._full_payload_pending_broadcast_req_ids)
            staged = {
                req_id: cache.pop(req_id)
                for req_id in list(cache.keys())
                if req_id in active_req_ids and req_id not in pending
            }
        for req_id, payload in staged.items():
            self._replace_intermediate_buffer(req_id, payload)

    def shutdown(self) -> None:
        """Release runner-owned Omni resources and delegate to ``super()``."""
        parent_shutdown = getattr(super(), "shutdown", None)
        if callable(parent_shutdown):
            parent_shutdown()
