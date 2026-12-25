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

from typing import Any, cast

from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm_omni.config import OmniModelConfig
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import needs_omni_connector
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

from vllm_omni_torchtpu.worker.inter_stage_payload import to_omni_model_runner_output
from vllm_omni_torchtpu.worker.omni_data_plane_adapter import OmniDataPlaneAdapter


def _unwrap_model(model: Any) -> Any:
    """Return the underlying module beneath ``torch.compile`` wrappers."""
    return getattr(model, "_orig_mod", model)


def uses_native_omni_data_plane(model_config: Any) -> bool:
    """Return True when the stage runs with vLLM-Omni's native MRv2 data plane."""
    return bool(getattr(model_config, "use_v2_model_runner", False)) and bool(
        getattr(model_config, "supports_native_mrv2_data_plane", False)
    )


class OmniTPUModelRunner(TPUModelRunner):
    """Shared base for every Omni runner on TPU; counterpart of ``OmniGPUModelRunner``.

    Built on vLLM's V1 ``TPUModelRunner`` and composes
    :class:`OmniDataPlaneAdapter` (request-ID-keyed wrapper around vLLM-Omni's
    GPU-free ``OmniRunnerDataPlane``) for multi-stage inter-stage transport,
    idle-step connector polling, shared-memory reclamation, and clean shutdown.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model_stage: str | None = None
        self.stage_id: int | None = None
        self._omni_data_plane_adapter: OmniDataPlaneAdapter | None = None
        if isinstance(self.model_config, OmniModelConfig):
            # The cast is for the type checker only. The full-environment check
            # runs without vllm-omni installed, so there ``OmniModelConfig``
            # resolves to ``Any`` and the isinstance check above does not
            # narrow ``ModelConfig``; at runtime the import above is real.
            omni_config = cast(OmniModelConfig, self.model_config)
            self.model_stage = omni_config.model_stage
            self.stage_id = omni_config.stage_id

    @property
    def _omni_data_plane(self) -> Any:
        """Expose the underlying ``OmniRunnerDataPlane`` for upstream engine hooks.

        ``StageEngineCoreProc._bind_native_data_plane_ready_sink`` looks up
        ``runner._omni_data_plane`` on ``UniProcExecutor`` to call
        ``set_omni_connector_output_sink``.
        """
        adapter = self._omni_data_plane_adapter
        return None if adapter is None else adapter.data_plane

    def _init_omni_data_plane(self) -> None:
        """Create ``OmniDataPlaneAdapter`` for stages that need connectors."""
        if uses_native_omni_data_plane(self.model_config) and needs_omni_connector(
            self.model_config
        ):
            self._omni_data_plane_adapter = OmniDataPlaneAdapter(
                self.vllm_config, self.model_config
            )

    def _begin_omni_data_plane_step(self, scheduler_output: Any) -> None:
        """Apply one scheduler step's request lifecycle through the adapter."""
        adapter = self._omni_data_plane_adapter
        if adapter is not None:
            adapter.begin_step(scheduler_output)

    def _is_omni_data_transfer_rank(self) -> bool:
        """Return True when this rank should copy stage payloads to host.

        On multi-rank executors (``TpuMultiprocExecutor``), only the replying
        leader rank calls ``AsyncModelRunnerOutput.get_output()``; queueing
        non-blocking pinned D2H copies on non-leader ranks whose async outputs
        are discarded mid-DMA corrupts pinned host memory.
        """
        adapter = self._omni_data_plane_adapter
        if adapter is None:
            return bool(getattr(self, "is_driver_worker", True))
        return bool(adapter.data_plane.is_data_transfer_rank())

    def _build_idle_omni_output(
        self,
        scheduler_output: Any,
        base_output: ModelRunnerOutput | None = None,
    ) -> ModelRunnerOutput:
        """Pump connector signals on a zero-token step and promote for TP IPC."""
        adapter = self._omni_data_plane_adapter
        if adapter is None:
            return base_output if base_output is not None else EMPTY_MODEL_RUNNER_OUTPUT
        if scheduler_output is not None:
            attached = adapter.build_idle_output(scheduler_output, base_output)
        else:
            attached = adapter.data_plane.attach_omni_connector_output(
                base_output if base_output is not None else EMPTY_MODEL_RUNNER_OUTPUT
            )
        if (
            isinstance(attached, ModelRunnerOutput)
            and not isinstance(attached, OmniModelRunnerOutput)
            and getattr(attached, "omni_connector_output", None) is not None
        ):
            return to_omni_model_runner_output(attached)
        return attached

    def _collect_duplex_perf_chunks(
        self,
        req_ids: list[str],
        extra_buffers: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, tuple[int, int]] | None:
        """Snapshot ``(epoch, chunk_idx)`` markers for duplex latency telemetry."""
        adapter = self._omni_data_plane_adapter
        req_infos = adapter.req_additional_info if adapter is not None else {}
        perf_chunks: dict[str, tuple[int, int]] = {}
        for req_id in req_ids:
            buf = (extra_buffers or {}).get(req_id) or req_infos.get(req_id)
            if not isinstance(buf, dict):
                continue
            marker = buf.get("_duplex_perf")
            if isinstance(marker, tuple) and len(marker) == 2:
                perf_chunks[req_id] = (int(marker[0]), int(marker[1]))
        return perf_chunks or None

    def _reserve_omni_data_plane_outputs(self, req_ids: list[str]) -> None:
        """Keep request state alive until deferred async outputs are published."""
        adapter = self._omni_data_plane_adapter
        if adapter is not None:
            adapter.data_plane.reserve_outputs(req_ids)

    def _publish_omni_data_plane_output(
        self,
        output: OmniModelRunnerOutput,
        *,
        already_reserved: bool = False,
    ) -> OmniModelRunnerOutput:
        """Publish materialized step outputs and attach connector signals."""
        adapter = self._omni_data_plane_adapter
        if adapter is None:
            return output
        if (
            output.sampled_token_ids is not None
            and not output.sampled_token_ids_materialized
        ):
            raise RuntimeError(
                "MRv2 native data plane received non-materialized sampled_token_ids"
            )
        has_extra_meta = (
            getattr(output, "full_payload_token_ranges", None) is not None
            or getattr(output, "_duplex_perf_chunks", None) is not None
            or getattr(output, "full_payload_prefix_cache_keys", None) is not None
        )
        if not already_reserved and not has_extra_meta:
            output.omni_connector_output = adapter.publish_step_outputs(
                list(output.req_ids),
                output.sampled_token_ids,
                getattr(output, "inter_stage_outputs", None),
            )
            output.inter_stage_outputs = None
            return output
        if not already_reserved:
            adapter.data_plane.reserve_outputs(list(output.req_ids))
        adapter.data_plane.publish_output(output)
        output.omni_connector_output = adapter.data_plane.get_omni_connector_output()
        return output

    def release_omni_shm_resources(self, request_ids: list[str]) -> int:
        """Release unconsumed shared-memory segments via the data-plane adapter."""
        adapter = self._omni_data_plane_adapter
        return 0 if adapter is None else adapter.release_shm_resources(request_ids)

    def shutdown(self) -> None:
        """Close the Omni data-plane adapter and delegate to ``super()``."""
        adapter = self._omni_data_plane_adapter
        try:
            if adapter is not None:
                self._omni_data_plane_adapter = None
                adapter.shutdown()
        finally:
            parent_shutdown = getattr(super(), "shutdown", None)
            if callable(parent_shutdown):
                parent_shutdown()
