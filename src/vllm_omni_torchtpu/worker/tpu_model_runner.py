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

from typing import Any, cast

from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput
from vllm_omni.config import OmniModelConfig
from vllm_omni.core.sched.omni_scheduling_coordinator import (
    uses_native_mrv2_data_plane,
)
from vllm_omni.worker.omni_connector_model_runner_mixin import needs_omni_connector
from vllm_omni.worker_v2.omni_data_plane import OmniRunnerDataPlane
from vllm_torchtpu.runner.tpu_runner import AsyncTPUModelRunnerOutput, TPUModelRunner

from vllm_omni_torchtpu.worker.omni_data_plane_adapter import OmniDataPlaneAdapter


class OmniTPUModelRunner(TPUModelRunner):
    """Shared base for every Omni runner on TPU; counterpart of ``OmniGPUModelRunner``.

    Built on vLLM's runner (``TPUModelRunner``), not on vLLM-Omni's
    ``OmniGPUModelRunner``. Long term the Omni runner is the right base, for
    the full feature set, but it cannot be stacked on ``TPUModelRunner``
    today: both override the same call points (``_update_states``,
    ``_dummy_run``, ``_preprocess``, ``_model_forward``), the Omni runner for
    the Omni request flow and the TPU runner for TPU execution, and the TPU
    versions do not call through to the Omni ones. Follow-up: integrate
    ``OmniGPUModelRunner`` into this class; the vLLM assumptions
    ``TPUModelRunner`` brings in do not hold for every Omni model (for
    example Qwen2.5-Omni and GLM-Image).

    What running vLLM's runner means today:

    - vLLM's runner has no slot for a request's ``additional_information``.
      A stage with inter-stage connectors keeps it in ``req_additional_info``;
      a single-stage deployment drops it silently, so runner-side consumers
      such as ``global_request_id`` and ``omni_final_stage_id`` never see it.
      The Qwen3-Omni thinker does not rely on it.
    - The per-step model hooks the Omni runner drives (``preprocess`` /
      ``postprocess``, talker multi-token prediction) are never called;
      ``TPUARModelRunner.load_model`` refuses models that declare them.
    - Stage outputs are normalised the way the Omni runner does it, see
      ``TPUARModelRunner.forward_model``.

    Records which pipeline stage the runner serves. vLLM-Omni hands each stage
    an ``OmniModelConfig`` carrying ``model_stage`` and ``stage_id``; a plain
    vLLM model config has neither, and the leaf runners treat that like a
    single-stage thinker. Everything stage-specific (talker multi-token
    prediction, generation outputs) belongs to the leaf classes, as upstream
    keeps it on ``GPUARModelRunner`` and ``GPUGenerationModelRunner``.

    A stage of a multi-stage pipeline (``needs_omni_connector``) also gets
    ``data_plane_adapter``, the transport to and from its neighbour stages.
    This class keeps it in step with the scheduler: request lifecycle in
    ``_update_states``, and connector signals on the output of a step that
    scheduled no tokens in ``execute_model``. Receiving payloads and publishing
    outputs is up to the leaf runners. A single-stage deployment has no
    adapter, and runs exactly as ``TPUModelRunner`` does. A stage whose
    connector is on vLLM-Omni's legacy transport is refused at construction.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model_stage: str | None = None
        self.stage_id: int | None = None
        if isinstance(self.model_config, OmniModelConfig):
            # The cast is for the type checker only. The full-environment check
            # runs without vllm-omni installed, so there ``OmniModelConfig``
            # resolves to ``Any`` and the isinstance check above does not
            # narrow ``ModelConfig``; at runtime the import above is real.
            omni_config = cast(OmniModelConfig, self.model_config)
            self.model_stage = omni_config.model_stage
            self.stage_id = omni_config.stage_id
        self.data_plane_adapter: OmniDataPlaneAdapter | None = None
        if needs_omni_connector(self.model_config):
            # vLLM-Omni's scheduler leaves the transport to the runner's data
            # plane only for a pipeline that declares it, under Model Runner
            # V2. Any other stage with a connector is on vLLM-Omni's legacy
            # transport, which is not wired on TPU.
            if not uses_native_mrv2_data_plane(
                self.model_config,
                use_v2_model_runner=bool(
                    getattr(self.model_config, "use_v2_model_runner", False)
                ),
            ):
                raise NotImplementedError(
                    f"Stage {self.stage_id} ({self.model_stage!r}) needs inter-stage "
                    "Omni connectors, which TPU wires only through vLLM-Omni's "
                    "native runner data plane. Its pipeline does not declare "
                    "supports_native_mrv2_data_plane, or the deploy config does "
                    "not select model_runner: v2."
                )
            self.data_plane_adapter = OmniDataPlaneAdapter(
                self.vllm_config, self.model_config
            )

    @property
    def req_additional_info(self) -> dict[str, dict[str, Any]]:
        """Decoded ``additional_information`` of the live requests, by ID.

        Without a ``data_plane_adapter`` nothing is kept, and every access
        returns a new empty dict.
        """
        if self.data_plane_adapter is None:
            return {}
        return self.data_plane_adapter.req_additional_info

    @property
    def _omni_data_plane(self) -> OmniRunnerDataPlane | None:
        # vLLM-Omni's stage engine core looks the data plane up under this
        # name, as on ``OmniGPUModelRunner``, to hand connector signals to a
        # scheduler in the same process without waiting for a runner output.
        if self.data_plane_adapter is None:
            return None
        return self.data_plane_adapter.data_plane

    def release_omni_shm_resources(self, request_ids: list[str]) -> int:
        """Unlink shared-memory segments that no stage consumed.

        vLLM-Omni's stage engine core calls this by name once a request is
        done in every stage; returns the number of segments reclaimed.
        """
        if self.data_plane_adapter is None:
            return 0
        return self.data_plane_adapter.release_shm_resources(request_ids)

    def _update_states(self, scheduler_output: SchedulerOutput) -> Any:
        result = super()._update_states(scheduler_output)
        if self.data_plane_adapter is not None:
            self.data_plane_adapter.begin_step(scheduler_output)
        return result

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput | None:
        output = super().execute_model(scheduler_output, intermediate_tensors)
        if (
            self.data_plane_adapter is None
            or scheduler_output.total_num_scheduled_tokens != 0
        ):
            return output
        # ``TPUModelRunner`` returns an output without connector signals for a
        # step that scheduled no tokens. A request parked until the previous
        # stage's payload arrives hears of it only through those signals.
        # Such a step runs no forward, so its output is never an async one.
        return self.data_plane_adapter.build_idle_output(
            scheduler_output, cast(ModelRunnerOutput | None, output)
        )

    def shutdown(self) -> None:
        """Close the inter-stage data plane.

        ``OmniTPUWorkerBase.shutdown`` calls this; ``TPUModelRunner`` defines
        no ``shutdown`` to chain to.
        """
        if self.data_plane_adapter is not None:
            self.data_plane_adapter.shutdown()
