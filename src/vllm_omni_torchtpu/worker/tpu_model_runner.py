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

from __future__ import annotations

from typing import Any

import torch
from vllm.v1.outputs import ModelRunnerOutput
from vllm_omni.config import OmniModelConfig
from vllm_omni.core.sched.duplex_stage_work import perf_chunk_from_buffer
from vllm_omni.core.sched.omni_scheduling_coordinator import (
    uses_native_mrv2_data_plane,
)
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker_v2.omni_data_plane import OmniRunnerDataPlane
from vllm_omni.worker_v2.warmup import is_warmup_request
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

from vllm_omni_torchtpu.worker.inter_stage_payload import to_omni_model_runner_output


def _unwrap_model(model: Any) -> Any:
    """Return the underlying module when ``model`` is a ``torch.compile`` wrapper."""
    return getattr(model, "_orig_mod", model)


def uses_native_omni_data_plane(model_config: Any) -> bool:
    """Return whether ``model_config`` uses vLLM-Omni's native MRv2 data plane."""
    use_v2 = bool(getattr(model_config, "use_v2_model_runner", False))
    return uses_native_mrv2_data_plane(model_config, use_v2_model_runner=use_v2)


class OmniTPUModelRunner(TPUModelRunner):
    """Shared base for Omni runners on TPU (``vllm-omni@0.34.0``).

    Bridges vLLM-Omni's V2 scheduler and native ``OmniRunnerDataPlane``
    transport onto ``vllm_torchtpu``'s V1 ``TPUModelRunner``: records stage
    identity (``model_stage``, ``stage_id``), owns per-request
    ``model_intermediate_buffer`` state, and drives the native MRv2 data-plane
    lifecycle (registration, payload sync, reservation, deferred publish,
    SHM release, and shutdown). Stage-specific execution stays in leaf runners
    (``TPUARModelRunner``, ``TPUGenerationModelRunner``).
    """

    _omni_data_plane: OmniRunnerDataPlane | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model_stage: str | None = None
        self.stage_id: int | None = None
        self.model_intermediate_buffer: dict[str, dict[str, Any]] = {}
        self._omni_data_plane: OmniRunnerDataPlane | None = None
        if isinstance(self.model_config, OmniModelConfig):
            self.model_stage = self.model_config.model_stage
            self.stage_id = self.model_config.stage_id

    def _init_omni_data_plane(self) -> OmniRunnerDataPlane | None:
        """Initialize ``OmniRunnerDataPlane`` when the stage uses MRv2 native I/O."""
        if uses_native_omni_data_plane(self.model_config):
            self._omni_data_plane = OmniRunnerDataPlane(
                self.vllm_config, self.model_config
            )
        else:
            self._omni_data_plane = None
        return self._omni_data_plane

    def _prepare_native_data_plane(self, scheduler_output: Any) -> None:
        """Drive MRv2 native data-plane registration, recv, and termination.

        Mirrors ``OmniGPUModelRunner._prepare_native_data_plane`` in
        ``vllm-omni@0.34.0`` (``vllm_omni/worker_v2/omni_model_runner.py``).
        """
        plane = self._omni_data_plane
        if plane is None:
            return
        for request_data in scheduler_output.scheduled_new_reqs:
            if is_warmup_request(request_data.req_id):
                continue
            plane.register_request(request_data)
        plane.register_receivers(
            list(getattr(scheduler_output, "pending_input_registrations", ()))
        )
        if not getattr(self.model_config, "async_chunk", False):
            plane.recv_full_payload_inputs(scheduler_output)
        discarded_req_ids = set(
            getattr(scheduler_output, "discarded_req_ids", None) or ()
        )
        natural_terminal_req_ids = set(
            getattr(scheduler_output, "data_plane_terminal_req_ids", None) or ()
        ).difference(discarded_req_ids)
        aborted_req_ids = set(scheduler_output.finished_req_ids).difference(
            natural_terminal_req_ids
        )
        if natural_terminal_req_ids:
            plane.request_terminal(natural_terminal_req_ids)
        if aborted_req_ids:
            plane.abort_requests(aborted_req_ids)

    def _sync_native_data_plane_payloads(self, scheduler_output: Any) -> None:
        """Pop newly received stage payloads and merge into intermediate buffers."""
        plane = self._omni_data_plane
        if plane is None:
            return
        for req_id in scheduler_output.num_scheduled_tokens:
            payload = plane.pop_local_stage_payload(req_id)
            if isinstance(payload, dict) and payload:
                self._update_intermediate_buffer(req_id, payload)

    def _collect_duplex_perf_chunks(
        self, req_ids: list[str]
    ) -> dict[str, tuple[int, int]]:
        """Snapshot duplex perf chunk tags while request buffers are live."""
        chunks: dict[str, tuple[int, int]] = {}
        for req_id in req_ids:
            buf = self.model_intermediate_buffer.get(req_id)
            if buf is not None:
                chunk = perf_chunk_from_buffer(buf)
                if chunk is not None:
                    chunks[req_id] = chunk
        return chunks

    def _reserve_native_data_plane_outputs(self, req_ids: list[str]) -> None:
        """Hold request state in the native data plane until output publication."""
        plane = self._omni_data_plane
        if plane is not None:
            plane.reserve_outputs(req_ids)

    def _finalize_native_data_plane_output(
        self, output: OmniModelRunnerOutput
    ) -> OmniModelRunnerOutput:
        """Publish host-materialized output to the native data plane."""
        plane = self._omni_data_plane
        if plane is None:
            return output
        if (
            output.sampled_token_ids is not None
            and not output.sampled_token_ids_materialized
        ):
            raise RuntimeError(
                "MRv2 native data plane received non-materialized sampled_token_ids"
            )
        plane.publish_output(output)
        output.omni_connector_output = plane.get_omni_connector_output()
        return output

    def _attach_native_data_plane_signals(self, output: Any) -> Any:
        """Attach connector readiness signals without mutating global singletons."""
        plane = self._omni_data_plane
        if plane is None:
            return output
        attached = plane.attach_omni_connector_output(output)
        if (
            isinstance(attached, ModelRunnerOutput)
            and not isinstance(attached, OmniModelRunnerOutput)
            and getattr(attached, "omni_connector_output", None) is not None
        ):
            return to_omni_model_runner_output(attached)
        return attached

    def release_omni_shm_resources(self, request_ids: list[str]) -> int:
        """Release unconsumed shared-memory segments via the native data plane."""
        plane = self._omni_data_plane
        return 0 if plane is None else plane.release_shm_resources(request_ids)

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

    def shutdown(self) -> None:
        """Close the native Omni data plane and delegate to ``super()``."""
        plane = self._omni_data_plane
        try:
            if plane is not None:
                self._omni_data_plane = None
                plane.close()
        finally:
            parent_shutdown = getattr(super(), "shutdown", None)
            if callable(parent_shutdown):
                parent_shutdown()
