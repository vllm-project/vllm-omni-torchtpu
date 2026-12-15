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
"""TPU model runner for non-autoregressive generation vLLM-Omni stages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.forward_context import set_forward_context
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm_omni.data_entry_keys import flatten_payload
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    needs_omni_connector,
)
from vllm_omni.worker_v2.omni_ar_model_runner import _ensure_tensor_values
from vllm_omni.worker_v2.omni_generation_model_runner import (
    _materialize_generation_value,
)
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.patches.qwen2_5_omni import (
    maybe_patch_qwen2_5_omni,
    patch_kaiser_sinc_filter1d_cpu,
)
from vllm_omni_torchtpu.worker.inter_stage_payload import decode_additional_info
from vllm_omni_torchtpu.worker.tpu_model_runner import (
    OmniTPUModelRunner,
    _unwrap_model,
    uses_native_omni_data_plane,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

logger = init_logger(__name__)


# Keep OmniConnectorModelRunnerMixin on this leaf because vLLM-Omni's
# validate_worker_omni_connector checks issubclass(..., (OmniConnectorModelRunnerMixin,
# OmniGPUModelRunner)), and TPU runs on V1 TPUModelRunner instead.
class TPUGenerationModelRunner(OmniTPUModelRunner, OmniConnectorModelRunnerMixin):
    """TPU runner for non-autoregressive generation stages (``vllm-omni@0.34.0``).

    Counterpart of ``OmniGenerationModelRunner`` in
    ``vllm_omni/worker_v2/omni_generation_model_runner.py`` for stages such as
    Code2Wav that convert codec tokens into waveforms without a KV cache or
    token sampling. Dispatches eagerly with exact (unpadded) scheduled token
    shapes and materializes ``multimodal_outputs`` synchronously onto CPU.

    Unsupported configurations fail fast before initializing parent state:

    - speculative decoding (``speculative_config``);
    - multi-stage connectors without the native MRv2 data plane;
    - ``async_chunk=True`` streaming chunk replacement (not yet wired on TPU).
    """

    def __init__(self, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        model_config = vllm_config.model_config
        stage_id = getattr(model_config, "stage_id", None)
        model_stage = getattr(model_config, "model_stage", None)
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                f"Stage {stage_id} ({model_stage!r}): speculative decoding is not "
                "supported by TPUGenerationModelRunner."
            )
        if needs_omni_connector(model_config) and not uses_native_omni_data_plane(
            model_config
        ):
            raise NotImplementedError(
                f"Stage {stage_id} ({model_stage!r}): multi-stage inter-stage "
                "connectors on TPUGenerationModelRunner require vLLM-Omni's native "
                "MRv2 data plane (use_v2_model_runner=True and "
                "supports_native_mrv2_data_plane=True)."
            )
        if getattr(model_config, "async_chunk", False):
            raise NotImplementedError(
                f"Stage {stage_id} ({model_stage!r}): async_chunk=True is not "
                "supported by TPUGenerationModelRunner yet; set async_chunk: false."
            )
        super().__init__(vllm_config, *args, **kwargs)
        self._gen_prompt_token_ids: dict[str, list[int]] = {}
        self._gen_num_computed: dict[str, int] = {}
        self._pending_gen_state: tuple[list[str], list[int], OmniOutput] | None = None
        self._init_omni_data_plane()

    def load_model(self) -> None:
        """Apply vocoder/model TPU patches and load the generation stage model."""
        patch_kaiser_sinc_filter1d_cpu()
        maybe_patch_qwen2_5_omni(getattr(self.model_config, "architectures", None))
        super().load_model()

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """Generation stages have no KV cache."""
        return {}

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """Generation stages allocate no KV cache."""
        del kv_cache_config

    @torch.inference_mode()
    def profile_run(self, num_tokens: int = 0) -> None:
        """Skip KV-cache profiling; random token IDs can index codec tables OOB."""
        del num_tokens
        torch.accelerator.synchronize()

    def capture_model(self) -> None:
        """Skip AR backbone/sampler compilation; generation stages run eagerly."""
        torch.accelerator.synchronize()

    def _sync_generation_requests(self, scheduler_output: SchedulerOutput) -> None:
        for req_id in scheduler_output.finished_req_ids:
            self.model_intermediate_buffer.pop(req_id, None)
            self._gen_prompt_token_ids.pop(req_id, None)
            self._gen_num_computed.pop(req_id, None)

        for new_req in scheduler_output.scheduled_new_reqs:
            req_id = new_req.req_id
            self._gen_prompt_token_ids[req_id] = list(new_req.prompt_token_ids or ())
            self._gen_num_computed[req_id] = int(
                getattr(new_req, "num_computed_tokens", 0) or 0
            )
            self.model_intermediate_buffer.setdefault(req_id, {})
            self._update_intermediate_buffer(
                req_id,
                decode_additional_info(
                    getattr(new_req, "additional_information", None)
                ),
            )
            self._update_intermediate_buffer(
                req_id,
                decode_additional_info(
                    getattr(new_req, "model_intermediate_buffer", None)
                ),
            )

        cached_reqs = scheduler_output.scheduled_cached_reqs
        cached_infos = getattr(cached_reqs, "additional_information", None)
        if isinstance(cached_infos, dict):
            for req_id in cached_reqs.req_ids:
                self._update_intermediate_buffer(
                    req_id, decode_additional_info(cached_infos.get(req_id))
                )

        self._sync_native_data_plane_payloads(scheduler_output)

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | None:
        """Run the generation model eagerly and stash its ``OmniOutput``."""
        self._prepare_native_data_plane(scheduler_output)
        self._sync_generation_requests(scheduler_output)

        if scheduler_output.total_num_scheduled_tokens == 0:
            return self._attach_native_data_plane_signals(EMPTY_MODEL_RUNNER_OUTPUT)

        req_ids: list[str] = []
        seq_token_counts: list[int] = []
        flat_ids: list[int] = []
        flat_positions: list[int] = []
        for req_id, count in scheduler_output.num_scheduled_tokens.items():
            n = int(count)
            if n <= 0:
                continue
            prompt_ids = self._gen_prompt_token_ids.get(req_id, [])
            offset = self._gen_num_computed.get(req_id, 0)
            span = prompt_ids[offset : offset + n]
            if len(span) < n:
                span = span + [0] * (n - len(span))
            req_ids.append(req_id)
            seq_token_counts.append(n)
            flat_ids.extend(span)
            flat_positions.extend(range(offset, offset + n))

        if not req_ids:
            return self._attach_native_data_plane_signals(EMPTY_MODEL_RUNNER_OUTPUT)

        input_ids = torch.tensor(flat_ids, dtype=torch.long, device=self.device)
        positions = torch.tensor(flat_positions, dtype=torch.long, device=self.device)
        buffer_list = [self.model_intermediate_buffer.get(rid, {}) for rid in req_ids]
        orig_model = _unwrap_model(self.model)

        model_inputs: dict[str, Any] = {
            "input_ids": input_ids,
            "positions": positions,
            "inputs_embeds": None,
            "intermediate_tensors": intermediate_tensors,
            "model_intermediate_buffer": buffer_list,
            "runtime_additional_information": buffer_list,
            "seq_token_counts": seq_token_counts,
        }
        if getattr(orig_model, "requires_request_ids", False):
            model_inputs["request_ids"] = list(req_ids)

        with set_forward_context(None, self.vllm_config, num_tokens=len(flat_ids)):
            model_output = self.model(**model_inputs)

        if not isinstance(model_output, OmniOutput):
            model_output = orig_model.make_omni_output(
                model_output,
                model_intermediate_buffer=buffer_list,
                runtime_additional_information=buffer_list,
            )

        self._pending_gen_state = (req_ids, seq_token_counts, model_output)
        return None

    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None = None
    ) -> OmniModelRunnerOutput | None:
        """Materialize ``multimodal_outputs`` on CPU without token sampling."""
        del grammar_output
        state = self._pending_gen_state
        self._pending_gen_state = None
        if state is None:
            return None

        req_ids, seq_token_counts, model_output = state
        num_reqs = len(req_ids)
        get_pending = getattr(
            _unwrap_model(self.model), "get_pending_generation_request_ids", None
        )
        pending = set(req_ids).intersection(get_pending()) if get_pending else set()

        for req_id, count in zip(req_ids, seq_token_counts):
            if req_id not in pending:
                self._gen_num_computed[req_id] = (
                    self._gen_num_computed.get(req_id, 0) + count
                )

        mm = model_output.multimodal_outputs
        if isinstance(mm, dict):
            payloads: list[dict[str, torch.Tensor]] = []
            for i in range(num_reqs):
                raw = {
                    key: _materialize_generation_value(value, i, num_reqs)
                    for key, value in mm.items()
                }
                flat = flatten_payload(raw)
                payloads.append(_ensure_tensor_values(flat) if flat else {})
        else:
            logger.warning(
                "Unexpected multimodal_outputs type: %s; returning empty outputs.",
                type(mm).__name__ if mm is not None else "None",
            )
            payloads = [{} for _ in range(num_reqs)]

        # Publish audio only through multimodal_outputs (not pooler_output) so
        # OutputProcessor does not duplicate accumulated audio.
        output = OmniModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[] for _ in range(num_reqs)],
            pooler_output=None,
            multimodal_outputs=payloads,
            sampled_token_ids_materialized=True,
        )
        output.pending_generation_req_ids = pending
        self._reserve_native_data_plane_outputs(req_ids)
        return self._finalize_native_data_plane_output(output)
