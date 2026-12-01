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
"""TPU model runner for autoregressive vLLM-Omni stages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.sequence import IntermediateTensors
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    needs_omni_connector,
)

from vllm_omni_torchtpu.patches.qwen3omni_thinker import (
    maybe_patch_qwen3_omni_thinker,
)
from vllm_omni_torchtpu.worker.omni_hidden_payload import (
    HiddenPayloadCollector,
    wants_hidden_payload,
)
from vllm_omni_torchtpu.worker.omni_output import split_omni_output
from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm_torchtpu.runner.tpu_runner_async_output import (
        AsyncTPUModelRunnerOutput,
    )

# Model capability flags that ``GPUARModelRunner`` reads (through
# ``_model_omni_flag``) to drive the per-step preprocess / postprocess hooks.
# vLLM-Omni models set them in ``__init__``: the Qwen3-Omni thinker sets both
# to False, the talker sets both to True.
_UNSUPPORTED_HOOK_FLAGS = ("has_preprocess", "has_postprocess")


class TPUARModelRunner(OmniTPUModelRunner, OmniConnectorModelRunnerMixin):
    """TPU runner for autoregressive stages; counterpart of ``GPUARModelRunner``.

    Serves AR stages that vLLM's execute-and-sample loop covers, including
    single-stage thinkers (Qwen3-Omni) and orchestrator-routed AR->DiT stages
    (GLM-Image, MammothModa2). What ``GPUARModelRunner`` adds beyond that is
    refused with ``NotImplementedError`` rather than approximated, each where
    it can first be seen:

    - at construction, a stage config that needs inter-stage connectors
      (``needs_omni_connector``): connector-routed stages send or receive
      payloads through them, and they are not wired on TPU;
    - at construction, speculative decoding (``speculative_config``): draft-model
      auxiliary hidden states are not verified or wired on ``TPUARModelRunner``;
    - at ``load_model``, a model that declares the per-step
      ``preprocess`` / ``postprocess`` hooks (``has_preprocess`` /
      ``has_postprocess``): the talker path, which runs multi-token
      prediction around every step.

    ``OmniConnectorModelRunnerMixin`` sits on this leaf, as upstream, so the
    connector methods have their home when connector transport lands.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if needs_omni_connector(self.model_config):
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}) needs inter-stage Omni "
                "connectors, which are not wired on TPU yet. Run the thinker-only "
                "pipeline (qwen3_omni_moe_thinking.yaml) or another single-stage "
                "deployment."
            )
        if self.speculative_config is not None:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): speculative decoding "
                "(speculative_config) is not supported by TPUARModelRunner yet."
            )
        self._omni_hidden_payload: HiddenPayloadCollector | None = None
        self._omni_chunk_span: tuple[int, int] | None = None
        self._omni_chunk_query_start_loc: Any = None
        self._omni_capture_next_finalized: bool = False
        self._omni_pending_hidden: (
            tuple[torch.Tensor, Any, list[str], Any, bool] | None
        ) = None

    def load_model(self) -> None:
        """Load the stage model, then refuse one whose hooks nobody would call."""
        maybe_patch_qwen3_omni_thinker(self.model_config.architectures)
        super().load_model()
        model = self.get_model()
        has_unsupported_flags = [
            flag
            for flag in _UNSUPPORTED_HOOK_FLAGS
            if bool(getattr(model, flag, False))
        ]
        if len(has_unsupported_flags) > 0:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): "
                f"{type(model).__name__} declares {', '.join(has_unsupported_flags)}, "
                "so it relies on the per-step preprocess/postprocess hooks (the "
                "talker's multi-token prediction), which TPUARModelRunner does not "
                "run yet."
            )

    def forward_model(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> tuple[torch.Tensor | IntermediateTensors, torch.Tensor | None]:
        """Run the stage model and return ``(hidden_states, aux_hidden_states)``.

        vLLM-Omni AR stages (GLM-Image, MammothModa2, Qwen3-Omni thinker) either
        return an ``OmniOutput`` NamedTuple directly or expose
        ``model.make_omni_output`` to wrap raw outputs into an ``OmniOutput``.
        This override samples from ``text_hidden_states`` (or returns
        ``intermediate_tensors`` for non-last pipeline stages), records the full
        ``OmniOutput`` on ``self._last_omni_output`` so ``_dummy_run`` can
        materialize deferred device tensors, and falls back to
        ``TPUModelRunner.forward_model`` unwrapping for plain vLLM models.
        """
        kwargs: dict[str, Any] = {}
        if intermediate_tensors is not None:
            kwargs["intermediate_tensors"] = intermediate_tensors
        out = self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if isinstance(out, IntermediateTensors):
            self._last_omni_output = None
            return out, None
        # @support_torch_compile may hand a single tensor back as a 1-element
        # list or tuple; the same unwrap as TPUModelRunner.forward_model.
        if isinstance(out, (list, tuple)) and len(out) == 1:
            out = out[0]
        # vLLM-Omni AR stages (GLM-Image, MammothModa2) return an OmniOutput
        # NamedTuple: sample from its text hidden states, and keep the whole
        # output for the stage's multimodal consumers.
        out, self._last_omni_output = split_omni_output(out)
        if isinstance(out, IntermediateTensors):
            return out, None
        if self._last_omni_output is not None:
            return out, None
        make_omni_output = getattr(self.model, "make_omni_output", None)
        if callable(make_omni_output):
            omni_out = make_omni_output(out)
            out, self._last_omni_output = split_omni_output(omni_out)
            return out, None
        if isinstance(out, (list, tuple)) and len(out) == 2:
            return out[0], out[1]
        return out, None

    def _greedy_top_tokens_this_step(self) -> bool:
        return super()._greedy_top_tokens_this_step() and not (
            self._omni_runtime_info.any_in(self.input_batch.req_id_to_index)
        )

    def _flush_omni_hidden_chunk(self) -> None:
        pending = self._omni_pending_hidden
        self._omni_pending_hidden = None
        omni_hidden = self._omni_hidden_payload
        if pending is None or omni_hidden is None:
            return
        hidden_states, layout_plan, chunk_req_ids, query_start_loc, needs_finalize = (
            pending
        )
        token_major = (
            super()._finalize_hidden_states(hidden_states, layout_plan)
            if needs_finalize
            else hidden_states
        )
        omni_hidden.add_chunk(token_major, chunk_req_ids, query_start_loc)

    def _prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        start_index: int,
        num_decode_reqs: int,
        num_windowed_reqs: int | None = None,
    ) -> Any:
        if self._omni_hidden_payload is not None:
            self._flush_omni_hidden_chunk()
        prepared = super()._prepare_inputs(
            scheduler_output, start_index, num_decode_reqs, num_windowed_reqs
        )
        if self._omni_hidden_payload is not None:
            num_reqs = int(prepared[3])
            self._omni_chunk_span = (start_index, num_reqs)
            self._omni_chunk_query_start_loc = self.query_start_loc_np[
                : num_reqs + 1
            ].copy()
            self._omni_capture_next_finalized = False
        return prepared

    def _maybe_select_logits_hidden_states(
        self,
        hidden_states: torch.Tensor,
        layout_plan: Any,
        logits_indices: torch.Tensor,
    ) -> torch.Tensor | None:
        sample_hidden_states = super()._maybe_select_logits_hidden_states(
            hidden_states, layout_plan, logits_indices
        )
        if (
            self._omni_hidden_payload is not None
            and self._omni_chunk_span is not None
            and self._omni_chunk_query_start_loc is not None
        ):
            if sample_hidden_states is None:
                self._omni_capture_next_finalized = True
            else:
                start_index, num_reqs = self._omni_chunk_span
                chunk_req_ids = cast(
                    list[str],
                    list(
                        self.input_batch.req_ids[start_index : start_index + num_reqs]
                    ),
                )
                self._omni_pending_hidden = (
                    hidden_states,
                    layout_plan,
                    chunk_req_ids,
                    self._omni_chunk_query_start_loc,
                    True,
                )
        return sample_hidden_states

    def _finalize_hidden_states(
        self, hidden_states: torch.Tensor, layout_plan: Any
    ) -> torch.Tensor:
        token_major = super()._finalize_hidden_states(hidden_states, layout_plan)
        if (
            self._omni_capture_next_finalized
            and self._omni_hidden_payload is not None
            and self._omni_chunk_span is not None
            and self._omni_chunk_query_start_loc is not None
        ):
            self._omni_capture_next_finalized = False
            start_index, num_reqs = self._omni_chunk_span
            chunk_req_ids = cast(
                list[str],
                list(self.input_batch.req_ids[start_index : start_index + num_reqs]),
            )
            self._omni_pending_hidden = (
                token_major,
                None,
                chunk_req_ids,
                self._omni_chunk_query_start_loc,
                False,
            )
        return token_major

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput | None:
        # vLLM-Omni latent-output AR stages (MammothModa2) pass every computed
        # token's hidden states to the next stage; sample_tokens emits them.
        self._omni_hidden_payload = (
            HiddenPayloadCollector()
            if wants_hidden_payload(self.model_config)
            else None
        )
        self._omni_chunk_span = None
        self._omni_chunk_query_start_loc = None
        self._omni_capture_next_finalized = False
        self._omni_pending_hidden = None
        try:
            output = super().execute_model(scheduler_output, intermediate_tensors)
            self._flush_omni_hidden_chunk()
            state = self.execute_model_state
            if state is None:
                self._omni_hidden_payload = None
            elif (
                not state.top_tokens
                and not self.is_pooling_model
                and self._omni_runtime_info
            ):
                start_index = 0
                constrained_list: list[torch.Tensor] = []
                for logits, num_reqs in zip(state.logits_list, state.num_reqs_list):
                    end_index = start_index + num_reqs
                    constrained_list.append(
                        self._omni_runtime_info.apply_logits_constraints(
                            self.model,
                            logits,
                            cast(
                                list[str],
                                self.input_batch.req_ids[start_index:end_index],
                            ),
                            self._num_output_tokens,
                        )
                    )
                    start_index = end_index
                state.logits_list = constrained_list
            return output
        except Exception:
            self._omni_hidden_payload = None
            raise
        finally:
            self._omni_chunk_span = None
            self._omni_chunk_query_start_loc = None
            self._omni_capture_next_finalized = False
            self._omni_pending_hidden = None

    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncTPUModelRunnerOutput:
        # No per-request generator rewind on partial prefills: the TPU sampler
        # never draws from input_batch.generators (see _get_sampling_generator),
        # and TPUModelRunner.sample_tokens's rewind calls CUDA-only
        # generator.set_offset on seeded vLLM-Omni requests.
        input_batch = getattr(self, "input_batch", None)
        saved_generators = (
            getattr(input_batch, "generators", None)
            if input_batch is not None
            else None
        )
        if saved_generators:
            input_batch.generators = {}
        try:
            output = super().sample_tokens(grammar_output)
        finally:
            if saved_generators and input_batch is not None:
                input_batch.generators = saved_generators

        omni_hidden = self._omni_hidden_payload
        if omni_hidden is not None:
            self._omni_hidden_payload = None
            if output is not None:
                mro = getattr(output, "_model_runner_output", output)
                req_ids = getattr(mro, "req_ids", None)
                req_id_to_index = getattr(mro, "req_id_to_index", None)
                if req_ids is not None and req_id_to_index is not None:
                    # Read by vLLM-Omni's OmniARScheduler.update_from_output.
                    mro.multimodal_outputs = omni_hidden.per_request_outputs(
                        req_ids, req_id_to_index
                    )
        return output
