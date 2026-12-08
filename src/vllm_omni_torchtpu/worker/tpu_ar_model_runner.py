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

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch
from vllm.multimodal.utils import copy_mm_embedding_modality
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import AsyncModelRunnerOutput, KVConnectorOutput, ModelRunnerOutput
from vllm_omni.data_entry_keys import flatten_payload
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    OmniKVTransferManager,
)
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    needs_omni_connector,
)
from vllm_omni.worker_v2.warmup import is_warmup_request
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput
from vllm_torchtpu.utils import synchronize_tensors

from vllm_omni_torchtpu.patches import (
    apply_omni_ar_model_patches,
    precompile_omni_ar_encoders,
)
from vllm_omni_torchtpu.worker.inter_stage_payload import (
    ChunkReqSpan,
    decode_additional_info,
    gather_talker_buffers,
    merge_chunk_payload,
    slice_inter_stage_payload,
)
from vllm_omni_torchtpu.worker.tpu_model_runner import (
    OmniTPUModelRunner,
    _unwrap_model,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput


def _slice_mm_embeds_by_row_indices(
    mm_embeds: Sequence[torch.Tensor],
    row_indices: torch.Tensor,
) -> list[torch.Tensor]:
    """Slice ``mm_embeds`` across a contiguous 1D range of concatenated rows.

    Preserves each item's feature width and ``.modality`` attribute across
    chunk boundaries without concatenating mixed-dimension tensors.
    """
    assert row_indices.ndim == 1, (
        f"Expected 1D row_indices, got shape {tuple(row_indices.shape)}."
    )
    if row_indices.numel() == 0:
        return []

    total_rows = sum(int(emb.shape[0]) for emb in mm_embeds)
    start = int(row_indices[0].item())
    end = int(row_indices[-1].item()) + 1
    assert start >= 0 and end <= total_rows and end - start == row_indices.numel(), (
        f"row_indices span [{start}, {end}) (len={row_indices.numel()}) "
        f"is invalid for {total_rows} cached multimodal embedding rows."
    )
    expected = torch.arange(
        start, end, dtype=row_indices.dtype, device=row_indices.device
    )
    assert torch.equal(row_indices, expected), (
        f"row_indices must be a contiguous ascending range [{start}, {end})."
    )

    result: list[torch.Tensor] = []
    offset = 0
    for emb in mm_embeds:
        num_rows = int(emb.shape[0])
        item_start = offset
        item_end = offset + num_rows
        offset = item_end
        if item_end <= start or item_start >= end:
            continue
        sliced = emb[max(0, start - item_start) : min(num_rows, end - item_start)]
        copy_mm_embedding_modality(emb, sliced)
        result.append(sliced)
    return result


class _OmniAsyncTPUModelRunnerOutput(AsyncModelRunnerOutput):
    """Defer inter-stage D2H slicing and connector attachment until ``get_output()``."""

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


class TPUARModelRunner(OmniTPUModelRunner, OmniConnectorModelRunnerMixin):
    """TPU runner for autoregressive stages (``vllm-omni@0.34.0``).

    Counterpart of ``OmniARModelRunner`` in
    ``vllm_omni/worker_v2/omni_ar_model_runner.py``. Serves Thinker and Talker
    stages on TPU by wiring the legacy ``OmniConnectorModelRunnerMixin``
    full-payload inter-stage connector path (with ``OmniKVTransferManager``),
    multimodal mixed-dimension chunk slicing and DeepStack clearing,
    per-request ``model_intermediate_buffer`` lifecycle updates, Talker
    ``preprocess`` / ``talker_mtp`` / ``postprocess`` / ``make_omni_output``
    hooks, and lazy multi-chunk ``inter_stage_outputs`` extraction on
    ``AsyncModelRunnerOutput.get_output()``.

    Features not yet wired are refused with ``NotImplementedError`` before
    initializing parent state or connector threads:

    - at construction, speculative decoding (``speculative_config``);
    - at construction, ``async_chunk=True`` multi-stage pipelines (requires the
      MRv2 native ``OmniRunnerDataPlane``, tracked in a follow-up PR).
    """

    _omni_connector_initialized: bool = False
    _omni_chunk_req_slice: tuple[int, int] | None = None
    _omni_mm_embeds_list: list[torch.Tensor] | None = None

    def __init__(self, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        model_config = vllm_config.model_config
        stage_id = getattr(model_config, "stage_id", None)
        model_stage = getattr(model_config, "model_stage", None)
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                f"Stage {stage_id} ({model_stage!r}): speculative decoding "
                "(speculative_config) is not supported by TPUARModelRunner yet."
            )
        if needs_omni_connector(model_config) and getattr(
            model_config, "async_chunk", False
        ):
            raise NotImplementedError(
                f"Stage {stage_id} ({model_stage!r}): async_chunk=True requires the "
                "MRv2 native OmniRunnerDataPlane, which is not wired on "
                "TPUARModelRunner yet. Set async_chunk=False for full-payload mode."
            )
        super().__init__(vllm_config, *args, **kwargs)
        self._omni_mm_embeds_list: list[torch.Tensor] | None = None
        self._omni_chunk_req_slice: tuple[int, int] | None = None
        self._omni_chunk_outputs: list[tuple[list[ChunkReqSpan], dict[str, Any]]] = []
        self._omni_step_token_ranges: dict[str, tuple[int, int]] = {}
        self._materialized_output_tokens: dict[str, list[int]] = {}
        self.kv_transfer_manager: OmniKVTransferManager | None = None
        if needs_omni_connector(self.model_config):
            self.kv_transfer_manager = OmniKVTransferManager.from_vllm_config(
                self.vllm_config, self.model_config
            )
            self.init_omni_connectors(
                model_config=self.model_config,
                kv_transfer_manager=self.kv_transfer_manager,
            )

    def shutdown(self) -> None:
        """Stop Omni connector background threads before runner teardown."""
        try:
            if self._omni_connector_initialized:
                self.shutdown_omni_connectors()
                self._omni_connector_initialized = False
        finally:
            super().shutdown()

    def load_model(self) -> None:
        """Apply AR stage patches and load the stage model."""
        apply_omni_ar_model_patches(
            self.model_config.architectures,
            enforce_eager=self.enforce_eager,
        )
        super().load_model()

    def _update_states(self, scheduler_output: SchedulerOutput) -> bool:
        """Update Omni buffers and connector state alongside TPU batch state.

        Mirrors ``OmniModelRunner._update_states`` in ``vllm-omni@0.34.0``
        (``vllm_omni/worker_v2/omni_model_runner.py``) while delegating TPU
        batch/KV/sampling state management to ``super()._update_states``.
        """
        for req_id in scheduler_output.finished_req_ids:
            self.model_intermediate_buffer.pop(req_id, None)
            self._materialized_output_tokens.pop(req_id, None)
            if self._omni_connector_initialized:
                self.cleanup_finished_request(req_id)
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

    # TODO(vllm-project/vllm-torchtpu#2989): retire the row-index proxy
    # (_gather_mm_embeddings / _get_model_inputs / execute_model cleanup) once
    # core TPUModelRunner.execute_model slices list[torch.Tensor] per chunk
    # without concatenating via torch.cat.
    def _gather_mm_embeddings(
        self,
        scheduler_output: Any,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Gather multimodal embeddings without concatenating mixed feature widths.

        Caches ``mm_embeds`` (which mix DeepStack vision tensors and audio
        tensors of different widths) in ``self._omni_mm_embeds_list`` and
        returns ``[torch.arange(total_rows)]`` so ``TPUModelRunner.execute_model``
        can concatenate and slice uniform 1D indices per chunk while
        ``_get_model_inputs`` reconstructs each item with its ``.modality`` tag.
        """
        mm_embeds, is_mm_embed = super()._gather_mm_embeddings(
            scheduler_output, shift_computed_tokens
        )
        if not mm_embeds:
            self._omni_mm_embeds_list = None
            return [], is_mm_embed
        self._omni_mm_embeds_list = list(mm_embeds)
        total_rows = sum(int(e.shape[0]) for e in mm_embeds)
        return [torch.arange(total_rows, dtype=torch.long)], is_mm_embed

    def _get_model_inputs(
        self,
        input_ids: torch.Tensor,
        mm_embed_inputs: tuple[list[torch.Tensor], torch.Tensor] | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Resolve MM slices, DeepStack guards, and ``preprocess`` / ``talker_mtp``.

        Counterpart of ``OmniModelState.run_preprocess`` in ``vllm-omni@0.34.0``
        (``vllm_omni/worker_v2/model_states/omni_model_state.py``): reconstructs
        mixed-dimension multimodal slices from 1D row indices, clears/flushes
        DeepStack buffers across steps (on standalone or wrapped ``.thinker``
        models), syncs newly received full-payload stage inputs, calls
        ``model.preprocess`` per active non-warmup request on a shallow copy of
        ``req_info``, updates ``model_intermediate_buffer``, and on decode steps
        runs ``model.talker_mtp`` to fold residual acoustic embeddings into
        ``inputs_embeds`` and record CPU ``codes["audio"]``.
        """
        if mm_embed_inputs is not None and self._omni_mm_embeds_list is not None:
            chunk_embeds, is_mm_embed = mm_embed_inputs
            if len(chunk_embeds) == 1 and chunk_embeds[0].ndim == 1:
                mm_embed_inputs = (
                    _slice_mm_embeds_by_row_indices(
                        self._omni_mm_embeds_list, chunk_embeds[0]
                    ),
                    is_mm_embed,
                )

        orig_model = _unwrap_model(self.model)
        ds_model = getattr(orig_model, "thinker", None) or orig_model
        use_deepstack = bool(
            self.supports_mm_inputs
            and getattr(ds_model, "use_deepstack", False)
            and getattr(ds_model, "deepstack_input_embeds", None)
        )
        cleared_deepstack = (
            use_deepstack and ds_model.deepstack_input_embeds_num_tokens > 0
        )
        if cleared_deepstack:
            ds_model._clear_deepstack_input_embeds(
                ds_model.deepstack_input_embeds_num_tokens
            )
        model_input_ids, inputs_embeds = super()._get_model_inputs(
            input_ids, mm_embed_inputs
        )
        if (
            use_deepstack
            and (cleared_deepstack or ds_model.deepstack_input_embeds_num_tokens > 0)
            and inputs_embeds is not None
            and inputs_embeds.device.type == "tpu"
        ):
            synchronize_tensors(ds_model.deepstack_input_embeds, wait=False)
        chunk_spans = self._chunk_req_spans()
        if getattr(orig_model, "has_preprocess", False) and chunk_spans:
            if self._omni_connector_initialized:
                self._sync_local_stage_payloads()
            preprocess_ids = (
                model_input_ids if model_input_ids is not None else input_ids
            )
            cloned_needed = inputs_embeds is not None
            if inputs_embeds is None and preprocess_ids is not None:
                embed_fn = getattr(
                    orig_model,
                    "embed_input_ids",
                    getattr(self.model, "embed_input_ids", None),
                )
                if callable(embed_fn):
                    inputs_embeds = embed_fn(preprocess_ids)
            elif cloned_needed and inputs_embeds is not None:
                # Avoid mutating a buffer returned by super()._get_model_inputs.
                inputs_embeds = inputs_embeds.clone()
            num_computed_arr = self.input_batch.num_computed_tokens_cpu
            num_prompt_arr = self.input_batch.num_prompt_tokens
            mtp_fn = getattr(orig_model, "talker_mtp", None)
            for span in chunk_spans:
                if span.tok_start >= span.tok_end or is_warmup_request(span.req_id):
                    continue
                req_info = self.model_intermediate_buffer.setdefault(span.req_id, {})
                num_computed = int(num_computed_arr[span.batch_idx])
                prompt_len = int(num_prompt_arr[span.batch_idx])
                is_prefill = (
                    (num_computed < prompt_len)
                    if prompt_len > 0
                    else (num_computed == 0)
                )
                call_info = {
                    **req_info,
                    "_omni_prompt_len": prompt_len,
                    "_omni_num_computed_tokens": num_computed,
                    "_omni_is_prefill": is_prefill,
                }
                tok_start = span.tok_start
                tok_end = span.tok_end
                req_ids = (
                    preprocess_ids[tok_start:tok_end]
                    if preprocess_ids is not None
                    else None
                )
                req_embeds = (
                    inputs_embeds[tok_start:tok_end]
                    if inputs_embeds is not None
                    else None
                )
                proc_ids, proc_embeds, update_dict = orig_model.preprocess(
                    input_ids=req_ids, input_embeds=req_embeds, **call_info
                )
                mtp_inputs = None
                if isinstance(update_dict, dict) and "mtp_inputs" in update_dict:
                    update_dict = dict(update_dict)
                    mtp_inputs = update_dict.pop("mtp_inputs")
                self._update_intermediate_buffer(span.req_id, update_dict)
                if isinstance(proc_embeds, torch.Tensor):
                    if inputs_embeds is None:
                        total_tokens = (
                            preprocess_ids.shape[0]
                            if preprocess_ids is not None
                            else tok_end
                        )
                        inputs_embeds = torch.zeros(
                            (total_tokens, proc_embeds.shape[-1]),
                            dtype=proc_embeds.dtype,
                            device=proc_embeds.device,
                        )
                    copy_len = min(tok_end - tok_start, proc_embeds.shape[0])
                    inputs_embeds[tok_start : tok_start + copy_len] = proc_embeds[
                        :copy_len
                    ].to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
                if (
                    not is_prefill
                    and callable(mtp_fn)
                    and mtp_inputs is not None
                    and inputs_embeds is not None
                ):
                    last_talker_hidden, text_step = mtp_inputs
                    mtp_embeds, code_predictor_codes = mtp_fn(
                        proc_ids,
                        inputs_embeds[tok_start:tok_end],
                        last_talker_hidden.to(
                            device=inputs_embeds.device, dtype=inputs_embeds.dtype
                        ),
                        text_step.to(
                            device=inputs_embeds.device, dtype=inputs_embeds.dtype
                        ),
                    )
                    inputs_embeds[tok_start:tok_end] = mtp_embeds.reshape(
                        -1, inputs_embeds.shape[-1]
                    )
                    # TPU: _detach_talker_preprocess stores prefill codes["audio"]
                    # on CPU, so decode codes must also stay on CPU for torch.cat
                    # in make_omni_output across mixed prefill/decode batches.
                    if isinstance(code_predictor_codes, torch.Tensor):
                        code_predictor_codes = code_predictor_codes.detach().cpu()
                    self._update_intermediate_buffer(
                        span.req_id, {"codes": {"audio": code_predictor_codes}}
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
        """Run the stage model, execute postprocess hooks, and record chunk outputs.

        Normalises Omni stage outputs through ``model.make_omni_output`` into an
        ``OmniOutput`` and records per-chunk ``multimodal_outputs`` in
        ``_omni_chunk_outputs`` so ``_finalize_inter_stage_output`` can lazily
        slice and attach inter-stage payloads on ``get_output()``. Consumes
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
        has_postprocess = getattr(orig_model, "has_postprocess", False)
        if has_postprocess and chunk_spans and isinstance(out, torch.Tensor):
            for span in chunk_spans:
                if span.tok_start >= span.tok_end or is_warmup_request(span.req_id):
                    continue
                req_info = self.model_intermediate_buffer.get(span.req_id, {})
                post_kwargs = {
                    k: v for k, v in req_info.items() if k != "hidden_states"
                }
                update_dict = orig_model.postprocess(
                    out[span.tok_start : span.tok_end], **post_kwargs
                )
                self._update_intermediate_buffer(span.req_id, update_dict)

        has_active_spans = any(not is_warmup_request(s.req_id) for s in chunk_spans)
        make_fn = getattr(orig_model, "make_omni_output", None)
        aux_hidden: torch.Tensor | None = None
        if isinstance(out, OmniOutput):
            omni_out: OmniOutput | None = out
            text_hidden = out.text_hidden_states
        elif callable(make_fn) and (has_active_spans or not has_postprocess):
            make_kwargs: dict[str, Any] = {}
            if chunk_spans and has_postprocess:
                num_code_groups = getattr(
                    getattr(orig_model, "talker", None), "num_code_groups", None
                )
                make_kwargs["model_intermediate_buffer"] = gather_talker_buffers(
                    self.model_intermediate_buffer, chunk_spans, num_code_groups
                )
                make_kwargs["request_token_spans"] = [
                    (s.tok_start, s.tok_end) for s in chunk_spans
                ]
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

    def _record_materialized_tokens(self, real_output: ModelRunnerOutput) -> None:
        sampled = getattr(real_output, "sampled_token_ids", None)
        if not sampled:
            return
        for rid, tok_ids in zip(real_output.req_ids, sampled):
            if tok_ids:
                self._materialized_output_tokens.setdefault(rid, []).extend(tok_ids)

    def _finalize_inter_stage_output(
        self,
        real_output: ModelRunnerOutput,
        chunk_outputs: list[tuple[list[ChunkReqSpan], dict[str, Any]]],
        token_ranges: dict[str, tuple[int, int]],
    ) -> ModelRunnerOutput:
        self._record_materialized_tokens(real_output)
        req_ids = real_output.req_ids
        if chunk_outputs and req_ids:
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
            if payload_by_req_id:
                per_req_payloads = [payload_by_req_id.get(rid, {}) for rid in req_ids]
                real_output.inter_stage_outputs = per_req_payloads  # type: ignore[attr-defined]
                if (
                    self._omni_connector_initialized
                    and self._should_accumulate_full_payload_output()
                ):
                    for idx, rid in enumerate(req_ids):
                        req_state = self.requests.get(rid)
                        if req_state is not None and per_req_payloads[idx]:
                            self.accumulate_full_payload_output(
                                rid,
                                flatten_payload(per_req_payloads[idx]),
                                req_state,
                                token_range=token_ranges.get(rid),
                            )
        if self._omni_connector_initialized:
            return self.attach_omni_connector_output(real_output)
        return real_output

    def _with_omni_connector_output(
        self,
        output: ModelRunnerOutput | AsyncTPUModelRunnerOutput | None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        """Wrap async output so D2H slicing and connector attachment stay lazy."""
        if output is None:
            return None
        chunk_outputs = list(self._omni_chunk_outputs)
        self._omni_chunk_outputs.clear()
        token_ranges = dict(self._omni_step_token_ranges)
        self._omni_step_token_ranges.clear()
        if isinstance(output, AsyncTPUModelRunnerOutput):
            return _OmniAsyncTPUModelRunnerOutput(
                output,
                lambda real_out: self._finalize_inter_stage_output(
                    real_out, chunk_outputs, token_ranges
                ),
            )
        return self._finalize_inter_stage_output(output, chunk_outputs, token_ranges)

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        self._omni_chunk_req_slice = None
        self._omni_chunk_outputs.clear()
        self._omni_step_token_ranges.clear()
        if self._omni_connector_initialized:
            for request in getattr(scheduler_output, "pending_input_registrations", []):
                self.register_chunk_recv(request)
            self.recv_full_payload_inputs(scheduler_output)
            self._sync_local_stage_payloads()
            pending = self._pending_full_payload_send
            discarded = set(getattr(scheduler_output, "discarded_req_ids", set()) or ())
            for rid in discarded:
                pending.pop(rid, None)
                self._materialized_output_tokens.pop(rid, None)
            if pending:
                flush_ids = (
                    set(scheduler_output.finished_req_ids) - discarded
                ).intersection(pending)
                if flush_ids:
                    settled_tokens = {
                        rid: list(self._materialized_output_tokens[rid])
                        for rid in flush_ids
                        if rid in self._materialized_output_tokens
                    }
                    self.flush_full_payload_outputs(
                        flush_ids,
                        finished_req_output_token_ids=settled_tokens or None,
                    )
        try:
            return self._with_omni_connector_output(
                super().execute_model(scheduler_output, intermediate_tensors)
            )
        finally:
            self._omni_chunk_req_slice = None
            self._omni_mm_embeds_list = None

    def sample_tokens(
        self, grammar_output: GrammarOutput | None = None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        return self._with_omni_connector_output(  # type: ignore[return-value]
            super().sample_tokens(grammar_output)
        )
