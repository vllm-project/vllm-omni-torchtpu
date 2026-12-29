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
"""Eager TPU runner for non-autoregressive vLLM-Omni generation stages."""

from typing import Any

import torch
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm_omni.config import OmniModelConfig
from vllm_omni.core.sched.omni_scheduling_coordinator import (
    uses_full_payload_input_coordinator,
)
from vllm_omni.core.sched.output import OmniNewRequestData
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
)

# TODO: Replace these private vllm-omni==0.34.0 helpers with public APIs /
# OmniGenerationModelRunner once OmniTPUModelRunner integrates with MRv2.
from vllm_omni.worker_v2.model_states.intermediate_buffer import (
    _resolve_additional_information,
)
from vllm_omni.worker_v2.omni_ar_model_runner import (
    _ensure_tensor_values,
    _merge_payload_trees,
)
from vllm_omni.worker_v2.omni_generation_model_runner import OmniGenerationModelRunner
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner

logger = init_logger(__name__)


def _has_audio_codes(payload: dict[str, Any]) -> bool:
    """Match nonempty ``codes.audio`` accepted by ``Qwen3TTSCode2Wav``.

    Mirrors ``_codec_ids_from_payload_or_input`` in
    ``vllm_omni/model_executor/models/qwen3_tts/qwen3_tts_code2wav.py``
    (vllm-omni==0.34.0).
    """
    audio = OmniConnectorModelRunnerMixin._payload_audio_codes(payload)
    if isinstance(audio, torch.Tensor):
        return audio.numel() > 0
    return isinstance(audio, (list, tuple)) and bool(audio)


class TPUGenerationModelRunner(OmniTPUModelRunner, OmniConnectorModelRunnerMixin):
    """Decode complete codec inputs without the TPU LM's KV or sampling loop."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._generation_step: tuple[list[str], OmniOutput] | None = None
        self._validate_supported_config()

    def _validate_supported_config(self) -> None:
        """Fail fast on configurations this single-rank eager runner cannot serve."""
        stage_label = f"Stage {self.stage_id} ({self.model_stage!r})"
        if (
            isinstance(self.model_config, OmniModelConfig)
            and self.model_config.async_chunk
        ):
            raise NotImplementedError(
                f"{stage_label}: async_chunk=True is not supported by "
                "TPUGenerationModelRunner yet. Set async_chunk: false in the "
                "deploy config."
            )
        if self.speculative_config is not None:
            raise NotImplementedError(
                f"{stage_label}: speculative decoding (speculative_config) is not "
                "supported by TPUGenerationModelRunner."
            )
        parallel_config = self.vllm_config.parallel_config
        unsupported_parallel = [
            name
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
            if getattr(parallel_config, name) > 1
        ]
        if unsupported_parallel:
            raise NotImplementedError(
                f"{stage_label}: TPUGenerationModelRunner supports only single-rank "
                f"execution, got {', '.join(unsupported_parallel)} > 1."
            )
        scheduler_config = self.vllm_config.scheduler_config
        if scheduler_config.async_scheduling:
            raise NotImplementedError(
                f"{stage_label}: async_scheduling=True is not validated on TPU for "
                "TPUGenerationModelRunner yet. Set async_scheduling: false in the "
                "stage deploy config."
            )
        max_model_len = self.vllm_config.model_config.max_model_len
        max_num_seqs = scheduler_config.max_num_seqs
        if scheduler_config.max_num_scheduled_tokens is not None:
            budget_name = "max_num_scheduled_tokens"
            token_budget = scheduler_config.max_num_scheduled_tokens
        else:
            budget_name = "max_num_batched_tokens"
            token_budget = scheduler_config.max_num_batched_tokens
        if max_num_seqs * max_model_len > token_budget:
            raise NotImplementedError(
                f"{stage_label}: TPUGenerationModelRunner requires each scheduled "
                "prompt to fit whole without partial prefill "
                f"(max_num_seqs * max_model_len <= {budget_name}), got "
                f"max_num_seqs={max_num_seqs}, max_model_len={max_model_len}, "
                f"{budget_name}={token_budget}. Set "
                f"max_num_seqs: 1 or raise {budget_name}."
            )
        if not self.enforce_eager:
            logger.info_once(
                "%s: TPUGenerationModelRunner runs its outer forward eagerly "
                "and skips LM bucket capture even when enforce_eager=False.",
                stage_label,
            )

    def load_model(self) -> None:
        # Defer import so importing the runner module does not pull in model and
        # transformers dependencies when only checking worker wiring.
        from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav import (
            Qwen3TTSCode2Wav,
        )

        super().load_model()
        model = self.get_model()
        if not isinstance(model, Qwen3TTSCode2Wav):
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): "
                "TPUGenerationModelRunner supports only Qwen3TTSCode2Wav, "
                f"got {type(model).__name__}. This generation model is not "
                "supported on TPU yet."
            )

    def may_reinitialize_input_batch(
        self,
        kv_cache_config: KVCacheConfig,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        """Skip LM block-table rebuild when a generation stage has no KV cache."""
        if not kv_cache_config.kv_cache_groups:
            # TODO(vllm-torchtpu): Remove once TPUModelRunner checks
            # input_batch.block_table.block_tables; MultiGroupBlockTable defines
            # neither __len__ nor __bool__, so it is always truthy and indexing
            # block_table[0] raises IndexError on 0-KV-group models.
            return
        super().may_reinitialize_input_batch(kv_cache_config, kernel_block_sizes)

    def profile_run(self, num_tokens: int) -> None:
        """No KV cache to size; random LM token IDs are not valid codec IDs."""

    def capture_model(self) -> None:
        """Skip the LM bucket sweep but let the decoder finish its own setup."""
        self.model.capture_auxiliary_graphs()

    def _generation_inputs(
        self, scheduler_output: SchedulerOutput, req_ids: list[str]
    ) -> tuple[torch.Tensor, list[dict[str, Any]], list[int]]:
        new = {req.req_id: req for req in scheduler_output.scheduled_new_reqs}
        adapter = self.data_plane_adapter
        requires_full_payload = uses_full_payload_input_coordinator(self.model_config)
        flat_ids: list[int] = []
        buffers: list[dict[str, Any]] = []
        seq_token_counts: list[int] = []
        for req_id in req_ids:
            req = new.get(req_id)
            if not isinstance(req, OmniNewRequestData):
                raise ValueError(
                    f"Generation request {req_id!r} must arrive as OmniNewRequestData "
                    f"(got {type(req).__name__})."
                )
            ids = req.prompt_token_ids
            count = scheduler_output.num_scheduled_tokens[req_id]
            merged = _merge_payload_trees(
                _resolve_additional_information(req.additional_information),
                req.model_intermediate_buffer or {},
            )
            if adapter is not None:
                received = adapter.pop_received_payload(req_id)
                if received:
                    merged = _merge_payload_trees(merged, received)
            has_audio = _has_audio_codes(merged)
            if requires_full_payload and not has_audio:
                raise ValueError(f"Missing Code2Wav codes.audio payload for {req_id!r}")

            # The generation scheduler reserves one control token for an
            # empty prompt. An empty tensor would bypass the decoder entirely.
            is_placeholder = not ids and count == 1
            if is_placeholder and has_audio:
                ids = [0]
            elif ids is None or len(ids) != count:
                raise ValueError(
                    f"Generation requires a complete prompt for {req_id!r} "
                    f"({count} scheduled tokens, got "
                    f"{'None' if ids is None else len(ids)})."
                )
            flat_ids.extend(ids)
            buffers.append(merged)
            seq_token_counts.append(count)

        return (
            torch.tensor(flat_ids, dtype=torch.long, device=self.device),
            buffers,
            seq_token_counts,
        )

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | None:
        if self._generation_step is not None:
            raise RuntimeError("Call sample_tokens() before executing another step")
        finished = scheduler_output.finished_req_ids
        if finished:
            self.model.on_requests_finished(finished)

        adapter = self.data_plane_adapter
        if scheduler_output.total_num_scheduled_tokens == 0:
            if adapter is not None:
                return adapter.build_idle_output(scheduler_output)
            return OmniModelRunnerOutput(
                req_ids=[],
                sampled_token_ids=[],
                sampled_token_ids_materialized=True,
            )

        if adapter is not None:
            # Finish/abort previous requests before forward can fail, not
            # during publication (which would turn aborts into completions).
            adapter.begin_step(scheduler_output)
        req_ids = list(scheduler_output.num_scheduled_tokens)
        input_ids, buffers, seq_token_counts = self._generation_inputs(
            scheduler_output, req_ids
        )
        result = self.model(
            input_ids=input_ids,
            intermediate_tensors=intermediate_tensors,
            seq_token_counts=seq_token_counts,
            model_intermediate_buffer=buffers,
            runtime_additional_information=buffers,
            request_ids=req_ids,
        )
        self._generation_step = req_ids, result
        return None

    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None = None
    ) -> OmniModelRunnerOutput | None:
        """Materialize one audio payload per request, without sampling tokens."""
        if self._generation_step is None:
            return None
        req_ids, result = self._generation_step
        self._generation_step = None
        rows = OmniGenerationModelRunner._build_pooler_output(result, len(req_ids))
        output = OmniModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[] for _ in req_ids],
            sampled_token_ids_materialized=True,
            # Publishing the audio as pooling results too would duplicate it
            # in the Omni output processor.
            pooler_output=None,
            multimodal_outputs=[_ensure_tensor_values(row or {}) for row in rows],
        )
        if self.data_plane_adapter is not None:
            output.omni_connector_output = self.data_plane_adapter.publish_step_outputs(
                req_ids=req_ids,
                sampled_token_ids=output.sampled_token_ids,
                multimodal_outputs=output.multimodal_outputs,
            )
        return output
