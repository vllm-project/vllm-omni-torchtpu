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

from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.sequence import IntermediateTensors
from vllm_omni.config import OmniModelConfig
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.utils import synchronize_tensors

from vllm_omni_torchtpu.worker.omni_hidden_payload import (
    OmniRuntimeInfoTracker,
    delegate_wrapped_mrope,
)
from vllm_omni_torchtpu.worker.omni_mrope import (
    fixup_precomputed_mrope_decode_positions,
    init_precomputed_mrope_positions,
)
from vllm_omni_torchtpu.worker.omni_output import omni_output_tensors

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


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
    example Qwen2.5-Omni).

    What this base adds on top of ``TPUModelRunner`` for Omni stages:

    - Records which pipeline stage the runner serves (``model_stage`` and
      ``stage_id`` from ``OmniModelConfig``; plain vLLM configs have neither).
    - Tracks per-request ``additional_information`` /
      ``model_intermediate_buffer`` payloads in ``_omni_runtime_info`` across
      ``_update_states`` so AR stages (e.g. MammothModa2) can apply runtime
      logits constraints eagerly without triggering TorchDynamo recompiles.
    - Delegates ``SupportsMRoPE`` from wrapped inner VL backbones in
      ``load_model``, and honors ``precomputed_mrope_decode`` 2D spatial decode
      positions (e.g. GLM-Image) in ``_init_mrope_positions`` and
      ``_calc_mrope_positions``.
    - Synchronizes extra device tensors carried by ``_last_omni_output`` during
      ``_dummy_run`` so deferred multimodal outputs are materialized with the
      hidden states.

    Remaining gaps relative to ``OmniGPUModelRunner``:

    - The per-step model hooks the Omni runner drives (``preprocess`` /
      ``postprocess``, talker multi-token prediction) are never called;
      ``TPUARModelRunner.load_model`` refuses models that declare them.
    - Stage outputs, hidden-state payloads, and AR sampling hooks live on the
      leaf runner (``TPUARModelRunner``), as upstream keeps stage-specific
      logic on ``GPUARModelRunner`` and ``GPUGenerationModelRunner``.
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
        self._last_omni_output: Any = None
        self._omni_runtime_info = OmniRuntimeInfoTracker()

    def load_model(self) -> None:
        super().load_model()
        delegate_wrapped_mrope(self.get_model())

    def _update_states(self, scheduler_output: SchedulerOutput) -> Any:
        result = super()._update_states(scheduler_output)
        self._omni_runtime_info.update_from_scheduler_output(scheduler_output)
        return result

    def _init_mrope_positions(self, req_state: Any) -> None:
        if init_precomputed_mrope_positions(self, req_state):
            return
        super()._init_mrope_positions(req_state)

    def _calc_mrope_positions(self, scheduler_output: SchedulerOutput) -> None:
        super()._calc_mrope_positions(scheduler_output)
        fixup_precomputed_mrope_decode_positions(self, scheduler_output)

    def _dummy_run(
        self,
        num_tokens: int,
        num_reqs: int,
        num_blocks: int,
        *args: Any,
        **kwargs: Any,
    ) -> float | None:
        dp_lockstep = bool(
            kwargs.get("dp_lockstep", args[1] if len(args) >= 2 else False)
        )
        through_handoff = bool(
            kwargs.get("through_handoff", args[3] if len(args) >= 4 else False)
        )
        self._last_omni_output = None
        try:
            elapsed = super()._dummy_run(
                num_tokens,
                num_reqs,
                num_blocks,
                *args,
                **kwargs,
            )
            if (
                not dp_lockstep
                and not through_handoff
                and self._last_omni_output is not None
            ):
                primary = getattr(self._last_omni_output, "text_hidden_states", None)
                intermediate = getattr(
                    self._last_omni_output, "intermediate_tensors", None
                )
                already_synced: set[int] = set()
                if isinstance(primary, torch.Tensor):
                    already_synced.add(id(primary))
                if isinstance(intermediate, IntermediateTensors):
                    already_synced.update(id(t) for t in intermediate.tensors.values())
                device_type = (
                    primary.device.type
                    if isinstance(primary, torch.Tensor)
                    else self.device.type
                )
                extra = [
                    t
                    for t in omni_output_tensors(
                        self._last_omni_output, device_type=device_type
                    )
                    if id(t) not in already_synced
                ]
                if extra:
                    synchronize_tensors(extra)
            return elapsed
        finally:
            self._last_omni_output = None
