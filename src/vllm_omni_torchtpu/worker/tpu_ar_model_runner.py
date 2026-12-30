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
from vllm.model_executor.models.interfaces import supports_mrope
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import AsyncModelRunnerOutput, KVConnectorOutput, ModelRunnerOutput
from vllm_omni.core.sched.omni_scheduling_coordinator import (
    uses_native_mrv2_data_plane,
)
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
    unwrap_model,
)
from vllm_omni_torchtpu.worker.talker_hook_driver import TalkerHookDriver
from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput

_TALKER_HOOK_SPECS = (
    ("has_preprocess", "preprocess"),
    ("has_postprocess", "postprocess"),
)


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
    ``vllm_omni/worker_v2/omni_ar_model_runner.py``. Uses the base runner's
    ``data_plane_adapter`` together with :class:`TalkerHookDriver` and
    ``worker/inter_stage_payload.py`` helpers to serve Thinker and Talker
    stages (including Qwen3-Omni Thinker/Talker and Qwen3-TTS Talker):

    - drives per-step Talker ``preprocess`` / ``talker_mtp`` / ``postprocess``
      hooks keyed by ``req_id``;
    - injects preprocessed ``inputs_embeds`` into forward execution (including
      ``_dummy_run`` warmup for non-multimodal Talker models);
    - cuts multi-chunk ``multimodal_outputs`` per request, splits next-stage
      vs. client payloads, and publishes through ``data_plane_adapter``
      (deferring D2H materialization and publish on async Thinker steps).

    Unsupported configurations fail fast with actionable errors:

    - at construction, speculative decoding (``speculative_config``) or
      multi-stage connectors without vLLM-Omni's native MRv2 data plane;
    - at ``load_model``, CUDA-only eager stream-decode
      (``eager_frames_active=True``), missing callable ``preprocess`` /
      ``postprocess`` hooks, or Talker stages with ``pipeline_parallel_size > 1``
      or ``async_scheduling=True``.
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
        if needs_omni_connector(model_config) and not uses_native_mrv2_data_plane(
            model_config,
            use_v2_model_runner=bool(
                getattr(model_config, "use_v2_model_runner", False)
            ),
        ):
            raise NotImplementedError(
                f"Stage {stage_id} ({model_stage!r}): multi-stage inter-stage "
                "connectors on TPUARModelRunner require vLLM-Omni's native "
                "runner data plane (use_v2_model_runner=True and "
                "supports_native_mrv2_data_plane=True)."
            )
        super().__init__(vllm_config, *args, **kwargs)
        if (
            needs_omni_connector(self.model_config)
            and getattr(self, "data_plane_adapter", None) is None
        ):
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}) needs inter-stage "
                "Omni connectors, but OmniTPUModelRunner did not initialize "
                "data_plane_adapter."
            )
        self._omni_chunk_req_slice: tuple[int, int] | None = None
        self._omni_chunk_outputs: list[tuple[list[ChunkReqSpan], dict[str, Any]]] = []
        self._omni_step_token_ranges: dict[str, tuple[int, int]] = {}
        self._talker_hooks = TalkerHookDriver()

    def load_model(self) -> None:
        """Apply Omni TPU patches, load the stage model, and validate capabilities."""
        apply_omni_ar_model_patches(
            self.model_config.architectures,
            enforce_eager=self.enforce_eager,
        )
        super().load_model()
        orig_model = unwrap_model(self.get_model())
        if bool(getattr(orig_model, "eager_frames_active", False)):
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): "
                f"{type(orig_model).__name__} enabled eager stream-decode "
                "(eager_frames_active=True), which is not supported on TPU yet."
            )
        declared_hooks = [
            (flag, method)
            for flag, method in _TALKER_HOOK_SPECS
            if bool(getattr(orig_model, flag, False))
        ]
        if not declared_hooks:
            return
        missing_hooks = [
            flag
            for flag, method in declared_hooks
            if not callable(getattr(orig_model, method, None))
        ]
        if missing_hooks:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): "
                f"{type(orig_model).__name__} declares {', '.join(missing_hooks)} "
                "without callable hook methods."
            )
        if self.vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): "
                "pipeline_parallel_size > 1 is not supported with Talker "
                "preprocess/postprocess hooks on TPUARModelRunner yet."
            )
        if self.vllm_config.scheduler_config.async_scheduling:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): "
                "async_scheduling=True is not supported with Talker "
                "preprocess/postprocess hooks on TPUARModelRunner yet. "
                "Set async_scheduling: false in the stage deploy config."
            )

    def _init_mrope_positions(self, req_state: Any) -> None:
        """Fall back to 3D sequential positions when a model lacks ``SupportsMRoPE``.

        Some Omni models (e.g., Qwen3-TTS Talker) declare ``mrope_section`` in
        config (so ``uses_mrope=True``) without implementing ``SupportsMRoPE``.
        Matches upstream MRv2 ``OmniModelState._default_mrope_positions``.
        """
        if supports_mrope(unwrap_model(self.get_model())):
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
        """Sync TPU batch state, data-plane lifecycle, and Talker hook buffers."""
        res = super()._update_states(scheduler_output)
        orig_model = unwrap_model(self.model) if self.model is not None else None
        if orig_model is not None and (
            getattr(orig_model, "has_preprocess", False)
            or getattr(orig_model, "has_postprocess", False)
        ):
            self._talker_hooks.sync_requests(
                scheduler_output,
                adapter=getattr(self, "data_plane_adapter", None),
                model=self.model,
                requests=self.requests,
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
        if (
            self.enforce_eager
            or not self._pp_is_first
            or not getattr(self, "supports_mm_inputs", True)
        ):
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
        orig_model = unwrap_model(self.model)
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
                requests=self.requests,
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

        orig_model = unwrap_model(self.model)
        # TPUModelRunner._dummy_run skips _get_model_inputs when
        # supports_mm_inputs=False (e.g. Qwen3-TTS Talker), whereas serving
        # steps inject inputs_embeds via _get_model_inputs. Embed dummy IDs
        # here so warmup compiles the same (None, inputs_embeds) graph signature.
        if (
            inputs_embeds is None
            and input_ids is not None
            and intermediate_tensors is None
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
                requests=self.requests,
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
                getattr(self, "data_plane_adapter", None) is not None
                or has_client_payload_keys(omni_out.multimodal_outputs)
            )
        ):
            num_computed = self.input_batch.num_computed_tokens_cpu
            for span in chunk_spans:
                if is_warmup_request(span.req_id):
                    continue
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

    def _is_data_transfer_rank(self) -> bool:
        """Return True when this rank should copy inter-stage payloads to host."""
        adapter = getattr(self, "data_plane_adapter", None)
        if adapter is None:
            return bool(getattr(self, "is_driver_worker", True))
        return bool(adapter.data_plane.is_data_transfer_rank())

    def _collect_duplex_perf_chunks(
        self, req_ids: list[str]
    ) -> dict[str, tuple[int, int]] | None:
        """Snapshot ``(epoch, chunk_idx)`` markers for duplex latency telemetry."""
        adapter = getattr(self, "data_plane_adapter", None)
        req_infos = adapter.req_additional_info if adapter is not None else {}
        perf_chunks: dict[str, tuple[int, int]] = {}
        for req_id in req_ids:
            buf = self._talker_hooks.buffers.get(req_id) or req_infos.get(req_id)
            if not isinstance(buf, dict):
                continue
            marker = buf.get("_duplex_perf")
            if isinstance(marker, tuple) and len(marker) == 2:
                perf_chunks[req_id] = (int(marker[0]), int(marker[1]))
        return perf_chunks or None

    def _publish_data_plane_output(
        self,
        adapter: Any,
        output: OmniModelRunnerOutput,
        *,
        already_reserved: bool,
    ) -> OmniModelRunnerOutput:
        """Publish materialized step outputs and attach connector signals."""
        has_extra_meta = (
            output.full_payload_token_ranges is not None
            or output._duplex_perf_chunks is not None
        )
        if not already_reserved and not has_extra_meta:
            output.omni_connector_output = adapter.publish_step_outputs(
                list(output.req_ids),
                output.sampled_token_ids,
                output.inter_stage_outputs,
            )
            output.inter_stage_outputs = None
            return output
        if not already_reserved:
            adapter.data_plane.reserve_outputs(list(output.req_ids))
        adapter.data_plane.publish_output(output)
        output.omni_connector_output = adapter.data_plane.get_omni_connector_output()
        return output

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
        adapter = getattr(self, "data_plane_adapter", None)
        staged = stage_chunk_outputs_d2h(
            chunk_outputs, needs_d2h=self._is_data_transfer_rank()
        )
        if adapter is not None:
            if isinstance(output, AsyncTPUModelRunnerOutput):
                req_ids = list(output._model_runner_output.req_ids)
                duplex_perf_chunks = self._collect_duplex_perf_chunks(req_ids)
                adapter.data_plane.reserve_outputs(req_ids)

                def _finalize_async(real_out: ModelRunnerOutput) -> ModelRunnerOutput:
                    cpu_chunks = staged.wait() if staged is not None else []
                    omni_out = self._attach_payloads(real_out, cpu_chunks)
                    omni_out._duplex_perf_chunks = duplex_perf_chunks
                    omni_out.full_payload_token_ranges = token_ranges or None
                    omni_out.sampled_token_ids_materialized = True
                    return self._publish_data_plane_output(
                        adapter, omni_out, already_reserved=True
                    )

                return _OmniAsyncTPUModelRunnerOutput(output, _finalize_async)
            if isinstance(output, ModelRunnerOutput):
                if not output.req_ids:
                    # OmniTPUModelRunner.execute_model already called
                    # data_plane_adapter.build_idle_output; promote plain
                    # ModelRunnerOutput to OmniModelRunnerOutput so
                    # TpuMultiprocExecutor msgpack IPC preserves
                    # omni_connector_output across TP ranks.
                    if (
                        not isinstance(output, OmniModelRunnerOutput)
                        and getattr(output, "omni_connector_output", None) is not None
                    ):
                        return to_omni_model_runner_output(output)
                    return output
                cpu_chunks = staged.wait() if staged is not None else []
                omni_out = self._attach_payloads(output, cpu_chunks)
                omni_out._duplex_perf_chunks = self._collect_duplex_perf_chunks(
                    list(omni_out.req_ids)
                )
                omni_out.full_payload_token_ranges = token_ranges or None
                omni_out.sampled_token_ids_materialized = True
                return self._publish_data_plane_output(
                    adapter, omni_out, already_reserved=False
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
        try:
            return self._with_omni_connector_output(
                super().execute_model(scheduler_output, intermediate_tensors)
            )
        except BaseException:
            self._omni_chunk_outputs.clear()
            self._omni_step_token_ranges.clear()
            raise
        finally:
            self._omni_chunk_req_slice = None

    def sample_tokens(
        self, grammar_output: GrammarOutput | None = None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        return self._with_omni_connector_output(  # type: ignore[return-value]
            super().sample_tokens(grammar_output)
        )

    def shutdown(self) -> None:
        """Clear Talker hook state and delegate shutdown to ``super()``."""
        self._talker_hooks.clear()
        parent_shutdown = getattr(super(), "shutdown", None)
        if callable(parent_shutdown):
            parent_shutdown()
