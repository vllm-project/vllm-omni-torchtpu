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

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import AsyncModelRunnerOutput, KVConnectorOutput, ModelRunnerOutput
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    needs_omni_connector,
)
from vllm_omni.worker_v2.warmup import is_warmup_request
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput

from vllm_omni_torchtpu.patches import (
    apply_omni_ar_model_patches,
    precompile_omni_ar_encoders,
)
from vllm_omni_torchtpu.worker.inter_stage_payload import (
    ChunkReqSpan,
    cut_chunk_outputs_by_request,
    has_client_payload_keys,
    split_stage_and_client_payloads,
    stage_chunk_outputs_d2h,
    to_omni_model_runner_output,
)
from vllm_omni_torchtpu.worker.talker_hook_driver import TalkerHookDriver
from vllm_omni_torchtpu.worker.tpu_model_runner import (
    OmniTPUModelRunner,
    _unwrap_model,
    uses_native_omni_data_plane,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput


class _OmniAsyncTPUModelRunnerOutput(AsyncModelRunnerOutput):
    """Defer inter-stage D2H cutting, splitting, and publish until ``get_output()``."""

    def __init__(
        self,
        inner: AsyncTPUModelRunnerOutput,
        finalize: Callable[[ModelRunnerOutput], ModelRunnerOutput],
    ) -> None:
        self._inner = inner
        self._finalize = finalize

    def get_output(self) -> ModelRunnerOutput:
        real_output = self._inner.get_output()
        return self._finalize(real_output)

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self._inner.get_kv_connector_output()


# Keep OmniConnectorModelRunnerMixin on this leaf because vLLM-Omni's
# validate_worker_omni_connector checks issubclass(..., (OmniConnectorModelRunnerMixin,
# OmniGPUModelRunner)), and TPU runs on V1 TPUModelRunner instead.
class TPUARModelRunner(OmniTPUModelRunner, OmniConnectorModelRunnerMixin):
    """TPU runner for autoregressive stages (``vllm-omni@0.34.0``).

    Counterpart of ``OmniARModelRunner`` in
    ``vllm_omni/worker_v2/omni_ar_model_runner.py``. Composes
    :class:`OmniDataPlaneAdapter` and :class:`TalkerHookDriver` on top of V1
    ``TPUModelRunner`` to serve Thinker and Talker stages (including
    Qwen3-Omni Thinker/Talker and Qwen3-TTS Talker):

    - drives per-step Talker ``preprocess`` / ``talker_mtp`` / ``postprocess``
      hooks keyed by ``req_id``;
    - injects preprocessed ``inputs_embeds`` into forward execution (including
      ``_dummy_run`` warmup for non-multimodal Talker models);
    - cuts multi-chunk ``multimodal_outputs`` per request, splits next-stage
      vs. client payloads, and publishes through :class:`OmniDataPlaneAdapter`.

    Unsupported configurations fail fast with actionable errors:

    - at construction, speculative decoding (``speculative_config``);
    - at construction, multi-stage connectors without MRv2 native data plane
      (``use_v2_model_runner=True`` and ``supports_native_mrv2_data_plane=True``);
    - at ``load_model``, CUDA-only eager stream-decode mode
      (``eager_frames_active=True``).
    """

    _omni_chunk_req_slice: tuple[int, int] | None = None

    def __init__(self, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        model_config = vllm_config.model_config
        stage_id = getattr(model_config, "stage_id", None)
        model_stage = getattr(model_config, "model_stage", None)
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                f"Stage {stage_id} ({model_stage!r}): speculative decoding "
                "(speculative_config) is not supported by TPUARModelRunner yet."
            )
        if needs_omni_connector(model_config) and not uses_native_omni_data_plane(
            model_config
        ):
            raise NotImplementedError(
                f"Stage {stage_id} ({model_stage!r}): multi-stage inter-stage "
                "connectors on TPUARModelRunner require vLLM-Omni's native MRv2 "
                "data plane (use_v2_model_runner=True and "
                "supports_native_mrv2_data_plane=True)."
            )
        super().__init__(vllm_config, *args, **kwargs)
        self._omni_chunk_req_slice: tuple[int, int] | None = None
        self._omni_chunk_outputs: list[tuple[list[ChunkReqSpan], dict[str, Any]]] = []
        self._omni_step_token_ranges: dict[str, tuple[int, int]] = {}
        self._omni_last_scheduler_output: Any = None
        self._talker_hooks = TalkerHookDriver()
        self._init_omni_data_plane()

    def load_model(self) -> None:
        """Apply Omni TPU patches, load the stage model, and validate capabilities."""
        apply_omni_ar_model_patches(
            self.model_config.architectures,
            enforce_eager=self.enforce_eager,
        )
        super().load_model()
        orig_model = _unwrap_model(self.get_model())
        if bool(getattr(orig_model, "eager_frames_active", False)):
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): "
                f"{type(orig_model).__name__} enabled eager stream-decode "
                "(eager_frames_active=True), which is not supported on TPU yet."
            )

    def _init_mrope_positions(self, req_state: Any) -> None:
        """Fall back to 3D sequential positions when a model lacks ``SupportsMRoPE``.

        Some Omni models (e.g., Qwen3-TTS Talker) declare ``mrope_section`` in
        config (so ``uses_mrope=True``) without implementing ``SupportsMRoPE``.
        Matches upstream MRv2 ``OmniModelState._default_mrope_positions``.
        """
        from vllm.model_executor.models.interfaces import supports_mrope

        model = self.get_model()
        if supports_mrope(model):
            super()._init_mrope_positions(req_state)
            return
        if req_state.prompt_token_ids is not None:
            seq_len = len(req_state.prompt_token_ids)
        elif req_state.prompt_embeds is not None:
            seq_len = int(req_state.prompt_embeds.shape[0])
        else:
            raise ValueError(
                "M-RoPE requires either prompt_token_ids or prompt_embeds."
            )
        seq = torch.arange(seq_len, dtype=torch.int64)
        req_state.mrope_positions = seq.unsqueeze(0).expand(3, seq_len).contiguous()
        req_state.mrope_position_delta = 0

    def _update_states(self, scheduler_output: SchedulerOutput) -> bool:
        """Sync TPU batch state and per-request Talker hook buffers."""
        res = super()._update_states(scheduler_output)
        self._talker_hooks.sync_requests(
            scheduler_output,
            adapter=self._omni_data_plane_adapter,
            model=getattr(self, "model", None),
            requests=getattr(self, "requests", None),
        )
        return res

    def _prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        start_index: int,
        num_decode_reqs: int,
        num_windowed_reqs: int | None = None,
    ) -> Any:
        res = super()._prepare_inputs(
            scheduler_output, start_index, num_decode_reqs, num_windowed_reqs
        )
        self._omni_chunk_req_slice = (start_index, res[4])
        return res

    def _chunk_req_spans(self) -> list[ChunkReqSpan]:
        if self._omni_chunk_req_slice is None:
            return []
        input_batch = self.input_batch
        query_start_loc = self.query_start_loc_np
        num_reqs = input_batch.num_reqs
        start_idx, end_idx = self._omni_chunk_req_slice
        start_idx = min(start_idx, num_reqs)
        end_idx = min(end_idx, num_reqs)
        spans: list[ChunkReqSpan] = []
        for r_i, req_id in enumerate(input_batch.req_ids[start_idx:end_idx]):
            if req_id is None or r_i + 1 >= len(query_start_loc):
                continue
            spans.append(
                ChunkReqSpan(
                    req_id=req_id,
                    batch_idx=start_idx + r_i,
                    tok_start=int(query_start_loc[r_i]),
                    tok_end=int(query_start_loc[r_i + 1]),
                )
            )
        return spans

    def capture_model(self) -> None:
        """Precompile backbone and reachable static encoder buckets on TPU."""
        super().capture_model()
        if self.enforce_eager or not self._pp_is_first or not self.supports_mm_inputs:
            return
        max_encoder_tokens = (
            self.mm_budget.get_encoder_budget()
            if self.mm_budget is not None
            else self.scheduler_config.max_num_encoder_input_tokens
        )
        precompile_omni_ar_encoders(
            self.get_model(),
            max_encoder_tokens,
            multimodal_config=self.model_config.multimodal_config,
            timed=self._precompile_timed,
        )

    def _get_model_inputs(
        self,
        input_ids: torch.Tensor,
        mm_embed_inputs: tuple[list[torch.Tensor], torch.Tensor] | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Run base multimodal prep plus Talker ``preprocess`` / ``talker_mtp``."""
        model_input_ids, inputs_embeds = super()._get_model_inputs(
            input_ids, mm_embed_inputs
        )
        orig_model = _unwrap_model(self.model)
        chunk_spans = self._chunk_req_spans()
        if getattr(orig_model, "has_preprocess", False) and chunk_spans:
            preprocess_ids = (
                model_input_ids if model_input_ids is not None else input_ids
            )
            inputs_embeds = self._talker_hooks.prepare_inputs(
                self.model,
                preprocess_ids,
                inputs_embeds,
                chunk_spans,
                self.input_batch.num_computed_tokens_cpu,
                self.input_batch.num_prompt_tokens,
                requests=getattr(self, "requests", None),
            )
            if inputs_embeds is not None:
                return None, inputs_embeds
        return model_input_ids, inputs_embeds

    def forward_model(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> tuple[torch.Tensor | IntermediateTensors, torch.Tensor | None]:
        """Run the stage model, Talker ``postprocess``, and record sidecar outputs."""
        chunk_spans = self._chunk_req_spans()
        self._omni_chunk_req_slice = None

        orig_model = _unwrap_model(self.model)
        # TPUModelRunner._dummy_run skips _get_model_inputs when
        # supports_mm_inputs=False (e.g. Qwen3-TTS Talker), whereas serving
        # steps inject inputs_embeds via _get_model_inputs. Embed dummy IDs
        # here so warmup compiles the same (None, inputs_embeds) graph signature.
        if (
            inputs_embeds is None
            and input_ids is not None
            and not chunk_spans
            and getattr(orig_model, "has_preprocess", False)
        ):
            embed_fn = getattr(
                orig_model,
                "embed_input_ids",
                getattr(self.model, "embed_input_ids", None),
            )
            if callable(embed_fn):
                inputs_embeds = embed_fn(input_ids)
                input_ids = None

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
            return out, None
        # @support_torch_compile may hand a single tensor back as a 1-element
        # list or tuple; the same unwrap as TPUModelRunner.forward_model.
        if isinstance(out, (list, tuple)) and len(out) == 1:
            out = out[0]

        has_postprocess = bool(getattr(orig_model, "has_postprocess", False))
        if has_postprocess and chunk_spans and isinstance(out, torch.Tensor):
            self._talker_hooks.run_postprocess(
                self.model,
                out,
                chunk_spans,
                requests=getattr(self, "requests", None),
            )

        has_active_spans = any(not is_warmup_request(s.req_id) for s in chunk_spans)
        make_fn = getattr(orig_model, "make_omni_output", None)
        aux_hidden: torch.Tensor | None = None
        if isinstance(out, OmniOutput):
            omni_out: OmniOutput | None = out
            text_hidden = out.text_hidden_states
        elif callable(make_fn) and (has_active_spans or not has_postprocess):
            make_kwargs = (
                self._talker_hooks.build_make_omni_output_kwargs(
                    self.model, chunk_spans
                )
                if chunk_spans and has_postprocess
                else {}
            )
            res = make_fn(out, **make_kwargs)
            omni_out = res if isinstance(res, OmniOutput) else None
            # Talker's make_omni_output slices talker_hidden[:span_len] to match
            # unpadded audio codes, whereas TPUModelRunner.execute_model indexes
            # the full padded bucket tensor at logits_indices.
            if (
                has_postprocess
                and isinstance(out, torch.Tensor)
                and omni_out is not None
                and isinstance(omni_out.text_hidden_states, torch.Tensor)
                and omni_out.text_hidden_states.shape[0] < out.shape[0]
            ):
                text_hidden = out
            else:
                text_hidden = (
                    omni_out.text_hidden_states if omni_out is not None else res
                )
        elif not callable(make_fn):
            omni_out = None
            if isinstance(out, (list, tuple)) and len(out) == 2:
                text_hidden, aux_hidden = out[0], out[1]
            else:
                text_hidden = out
        else:
            omni_out = None
            text_hidden = out[0] if isinstance(out, (list, tuple)) else out

        if (
            chunk_spans
            and omni_out is not None
            and isinstance(omni_out.multimodal_outputs, dict)
            and omni_out.multimodal_outputs
            and (
                self._omni_data_plane_adapter is not None
                or has_client_payload_keys(omni_out.multimodal_outputs)
            )
        ):
            num_computed = self.input_batch.num_computed_tokens_cpu
            for span in chunk_spans:
                n_tok = span.tok_end - span.tok_start
                prev = self._omni_step_token_ranges.get(span.req_id)
                if prev is None:
                    start_tok = int(num_computed[span.batch_idx])
                    self._omni_step_token_ranges[span.req_id] = (
                        start_tok,
                        start_tok + n_tok,
                    )
                else:
                    self._omni_step_token_ranges[span.req_id] = (
                        prev[0],
                        prev[1] + n_tok,
                    )
            self._omni_chunk_outputs.append((chunk_spans, omni_out.multimodal_outputs))

        return text_hidden, aux_hidden

    def _attach_payloads(
        self,
        real_output: ModelRunnerOutput,
        cpu_chunks: list[tuple[list[ChunkReqSpan], dict[str, Any]]],
    ) -> OmniModelRunnerOutput:
        omni_out = to_omni_model_runner_output(real_output)
        per_req = cut_chunk_outputs_by_request(list(omni_out.req_ids), cpu_chunks)
        inter_stage_list, client_mm_list = split_stage_and_client_payloads(per_req)
        if inter_stage_list is not None:
            omni_out.inter_stage_outputs = inter_stage_list
        if client_mm_list is not None:
            omni_out.multimodal_outputs = client_mm_list
        return omni_out

    def _with_omni_connector_output(
        self,
        output: ModelRunnerOutput | AsyncTPUModelRunnerOutput | None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        """Stage inter-stage D2H on the main thread and finalize on ``get_output()``."""
        if output is None:
            return None
        chunk_outputs = list(self._omni_chunk_outputs)
        self._omni_chunk_outputs.clear()
        token_ranges = dict(self._omni_step_token_ranges)
        self._omni_step_token_ranges.clear()
        adapter = self._omni_data_plane_adapter
        staged = stage_chunk_outputs_d2h(
            chunk_outputs, needs_d2h=self._is_omni_data_transfer_rank()
        )
        if adapter is not None:
            if isinstance(output, AsyncTPUModelRunnerOutput):
                req_ids = list(output._model_runner_output.req_ids)
                duplex_perf_chunks = self._collect_duplex_perf_chunks(
                    req_ids, extra_buffers=self._talker_hooks.buffers
                )
                self._reserve_omni_data_plane_outputs(req_ids)

                def _finalize_async(real_out: ModelRunnerOutput) -> ModelRunnerOutput:
                    cpu_chunks = staged.wait() if staged is not None else []
                    omni_out = self._attach_payloads(real_out, cpu_chunks)
                    omni_out._duplex_perf_chunks = duplex_perf_chunks
                    omni_out.full_payload_token_ranges = token_ranges or None
                    omni_out.sampled_token_ids_materialized = True
                    return self._publish_omni_data_plane_output(
                        omni_out, already_reserved=True
                    )

                return _OmniAsyncTPUModelRunnerOutput(output, _finalize_async)
            if isinstance(output, ModelRunnerOutput):
                if not output.req_ids:
                    return self._build_idle_omni_output(
                        self._omni_last_scheduler_output, output
                    )
                cpu_chunks = staged.wait() if staged is not None else []
                omni_out = self._attach_payloads(output, cpu_chunks)
                omni_out._duplex_perf_chunks = self._collect_duplex_perf_chunks(
                    list(omni_out.req_ids), extra_buffers=self._talker_hooks.buffers
                )
                omni_out.full_payload_token_ranges = token_ranges or None
                omni_out.sampled_token_ids_materialized = True
                return self._publish_omni_data_plane_output(
                    omni_out, already_reserved=False
                )
            return output
        if staged is None:
            return output
        if isinstance(output, AsyncTPUModelRunnerOutput):
            return _OmniAsyncTPUModelRunnerOutput(
                output,
                lambda real_out: self._attach_payloads(real_out, staged.wait()),
            )
        return self._attach_payloads(output, staged.wait())

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        self._omni_chunk_req_slice = None
        self._omni_chunk_outputs.clear()
        self._omni_step_token_ranges.clear()
        self._omni_last_scheduler_output = scheduler_output
        self._begin_omni_data_plane_step(scheduler_output)
        try:
            return self._with_omni_connector_output(
                super().execute_model(scheduler_output, intermediate_tensors)
            )
        finally:
            self._omni_chunk_req_slice = None

    def sample_tokens(
        self, grammar_output: GrammarOutput | None = None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        return self._with_omni_connector_output(  # type: ignore[return-value]
            super().sample_tokens(grammar_output)
        )

    def shutdown(self) -> None:
        """Clear Talker hook state and shut down the Omni data plane."""
        self._talker_hooks.clear()
        super().shutdown()
