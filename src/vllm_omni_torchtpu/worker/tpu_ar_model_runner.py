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
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    needs_omni_connector,
)
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput

from vllm_omni_torchtpu.patches import (
    apply_omni_ar_model_patches,
    precompile_omni_ar_encoders,
)
from vllm_omni_torchtpu.worker.inter_stage_payload import (
    ChunkReqSpan,
    decode_additional_info,
    merge_chunk_payload,
    slice_inter_stage_payload,
    stage_chunk_outputs_d2h,
    to_omni_model_runner_output,
)
from vllm_omni_torchtpu.worker.tpu_model_runner import (
    OmniTPUModelRunner,
    _unwrap_model,
    uses_native_omni_data_plane,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

# Model capability flags set in vLLM-Omni model ``__init__`` methods to drive
# per-step preprocess / postprocess hooks (False on Thinker, True on Talker).
_UNSUPPORTED_HOOK_FLAGS = ("has_preprocess", "has_postprocess")


class _OmniAsyncTPUModelRunnerOutput(AsyncModelRunnerOutput):
    """Defer inter-stage D2H slicing and data-plane publish until ``get_output()``."""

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
    ``vllm_omni/worker_v2/omni_ar_model_runner.py``. Drives vLLM-Omni's native
    MRv2 ``OmniRunnerDataPlane`` (both ``async_chunk=True`` and
    ``async_chunk=False`` full-payload modes) on top of V1 ``TPUModelRunner``,
    manages per-request ``model_intermediate_buffer`` updates, and defers
    multi-chunk ``inter_stage_outputs`` D2H slicing and native data-plane
    publication until ``AsyncModelRunnerOutput.get_output()`` materializes
    ``sampled_token_ids``.

    Unsupported configurations fail fast before initializing parent state:

    - at construction, speculative decoding (``speculative_config``);
    - at construction, multi-stage connectors without MRv2 native data plane
      (``use_v2_model_runner=True`` and ``supports_native_mrv2_data_plane=True``);
    - at ``load_model``, models declaring ``has_preprocess`` / ``has_postprocess``
      (wired in the follow-up Talker hooks PR).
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
        self._init_omni_data_plane()

    def load_model(self) -> None:
        """Load the stage model, then refuse one whose hooks nobody would call."""
        apply_omni_ar_model_patches(
            self.model_config.architectures,
            enforce_eager=self.enforce_eager,
        )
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

    def _update_states(self, scheduler_output: SchedulerOutput) -> bool:
        """Update Omni buffers and native data-plane payloads with TPU batch state.

        Mirrors ``OmniGPUModelRunner.execute_model`` state synchronization in
        ``vllm-omni@0.34.0`` while delegating TPU batch/KV/sampling state
        management to ``super()._update_states``.
        """
        for req_id in scheduler_output.finished_req_ids:
            self.model_intermediate_buffer.pop(req_id, None)
        res = super()._update_states(scheduler_output)
        for new_req in scheduler_output.scheduled_new_reqs:
            req_id = new_req.req_id
            existing = self.model_intermediate_buffer.setdefault(req_id, {})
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
            req_state = self.requests.get(req_id)
            if req_state is not None:
                req_state.additional_information_cpu = existing
        cached_reqs = scheduler_output.scheduled_cached_reqs
        cached_infos = getattr(cached_reqs, "additional_information", None)
        if isinstance(cached_infos, dict):
            for req_id in cached_reqs.req_ids:
                self._update_intermediate_buffer(
                    req_id, decode_additional_info(cached_infos.get(req_id))
                )
        self._sync_native_data_plane_payloads(scheduler_output)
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
        if self.enforce_eager or not self._pp_is_first:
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

    def forward_model(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> tuple[torch.Tensor | IntermediateTensors, torch.Tensor | None]:
        """Run the stage model and record per-chunk inter-stage sidecar outputs.

        Normalises Omni stage outputs through ``model.make_omni_output`` into an
        ``OmniOutput`` and records per-chunk ``multimodal_outputs`` in
        ``_omni_chunk_outputs`` so ``_with_omni_connector_output`` can lazily
        slice and publish inter-stage payloads on ``get_output()``. Consumes
        ``_omni_chunk_req_slice`` before returning so warmup ``_dummy_run``
        calls never observe stale request spans, and falls back to plain vLLM
        output unwrapping when ``make_omni_output`` is absent.
        """
        chunk_spans = self._chunk_req_spans()
        self._omni_chunk_req_slice = None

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
        orig_model = _unwrap_model(self.model)
        make_fn = getattr(orig_model, "make_omni_output", None)
        aux_hidden: torch.Tensor | None = None
        if isinstance(out, OmniOutput):
            omni_out: OmniOutput | None = out
            text_hidden = out.text_hidden_states
        elif callable(make_fn):
            res = make_fn(out)
            omni_out = res if isinstance(res, OmniOutput) else None
            text_hidden = omni_out.text_hidden_states if omni_out is not None else res
        else:
            omni_out = None
            if isinstance(out, (list, tuple)) and len(out) == 2:
                text_hidden, aux_hidden = out[0], out[1]
            else:
                text_hidden = out

        if (
            chunk_spans
            and omni_out is not None
            and isinstance(omni_out.multimodal_outputs, dict)
            and omni_out.multimodal_outputs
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

    def _slice_chunk_outputs(
        self,
        req_ids: list[str],
        chunk_outputs: list[tuple[list[ChunkReqSpan], dict[str, Any]]],
    ) -> list[dict[str, Any]] | None:
        if not chunk_outputs or not req_ids:
            return None
        payload_by_req_id: dict[str, dict[str, Any]] = {}
        for chunk_spans, raw_mm in chunk_outputs:
            for local_idx, span in enumerate(chunk_spans):
                sliced = slice_inter_stage_payload(
                    raw_mm, local_idx, span.tok_start, span.tok_end
                )
                if span.req_id in payload_by_req_id:
                    payload_by_req_id[span.req_id] = merge_chunk_payload(
                        payload_by_req_id[span.req_id], sliced
                    )
                else:
                    payload_by_req_id[span.req_id] = sliced
        if not payload_by_req_id:
            return None
        return [payload_by_req_id.get(rid, {}) for rid in req_ids]

    def _attach_inter_stage_payloads(
        self,
        real_output: ModelRunnerOutput,
        chunk_outputs: list[tuple[list[ChunkReqSpan], dict[str, Any]]],
    ) -> ModelRunnerOutput:
        per_req_payloads = self._slice_chunk_outputs(
            list(real_output.req_ids), chunk_outputs
        )
        if per_req_payloads is not None:
            real_output.inter_stage_outputs = per_req_payloads  # type: ignore[attr-defined]
        return real_output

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
        plane = self._omni_data_plane
        needs_d2h = plane is None or plane.is_data_transfer_rank()
        staged = stage_chunk_outputs_d2h(chunk_outputs, needs_d2h=needs_d2h)
        if plane is not None:
            if isinstance(output, AsyncTPUModelRunnerOutput):
                req_ids = list(output._model_runner_output.req_ids)
                duplex_perf_chunks = self._collect_duplex_perf_chunks(req_ids)
                self._reserve_native_data_plane_outputs(req_ids)

                def _finalize_native(real_out: ModelRunnerOutput) -> ModelRunnerOutput:
                    omni_out = to_omni_model_runner_output(real_out)
                    cpu_chunks = staged.wait() if staged is not None else []
                    omni_out.inter_stage_outputs = self._slice_chunk_outputs(
                        list(omni_out.req_ids), cpu_chunks
                    )
                    omni_out._duplex_perf_chunks = duplex_perf_chunks
                    omni_out.full_payload_token_ranges = token_ranges or None
                    omni_out.sampled_token_ids_materialized = True
                    return self._finalize_native_data_plane_output(omni_out)

                return _OmniAsyncTPUModelRunnerOutput(output, _finalize_native)
            if isinstance(output, ModelRunnerOutput):
                if not output.req_ids:
                    return self._attach_native_data_plane_signals(output)
                omni_out = to_omni_model_runner_output(output)
                req_ids = list(omni_out.req_ids)
                cpu_chunks = staged.wait() if staged is not None else []
                omni_out.inter_stage_outputs = self._slice_chunk_outputs(
                    req_ids, cpu_chunks
                )
                omni_out._duplex_perf_chunks = self._collect_duplex_perf_chunks(req_ids)
                omni_out.full_payload_token_ranges = token_ranges or None
                omni_out.sampled_token_ids_materialized = True
                self._reserve_native_data_plane_outputs(req_ids)
                return self._finalize_native_data_plane_output(omni_out)
            return output
        if staged is None:
            return output
        if isinstance(output, AsyncTPUModelRunnerOutput):
            return _OmniAsyncTPUModelRunnerOutput(
                output,
                lambda real_out: self._attach_inter_stage_payloads(
                    real_out, staged.wait()
                ),
            )
        return self._attach_inter_stage_payloads(output, staged.wait())

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        self._omni_chunk_req_slice = None
        self._omni_chunk_outputs.clear()
        self._omni_step_token_ranges.clear()
        self._prepare_native_data_plane(scheduler_output)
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
