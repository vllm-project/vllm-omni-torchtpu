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
"""Request-ID-keyed driver for Talker preprocess, MTP, and postprocess hooks."""

from __future__ import annotations

from typing import Any

import torch
from vllm_omni.worker.payload_span import get_tensor_span, merge_tensor_spans
from vllm_omni.worker_v2.warmup import is_warmup_request

from vllm_omni_torchtpu.worker.inter_stage_payload import (
    ChunkReqSpan,
    decode_additional_info,
    unwrap_model,
)


def _split_resident_keys(
    resident_keys: set[Any] | None,
) -> tuple[set[Any], dict[Any, set[Any]]]:
    """Partition ``gpu_resident_buffer_keys`` into top-level vs. nested keys."""
    top_level: set[Any] = set()
    nested: dict[Any, set[Any]] = {}
    for key in resident_keys or ():
        if isinstance(key, tuple) and len(key) == 2:
            nested.setdefault(key[0], set()).add(key[1])
        else:
            top_level.add(key)
    return top_level, nested


def _prepare_buffer_tensor(tensor: torch.Tensor, *, is_resident: bool) -> torch.Tensor:
    """Detach one tensor for buffer storage, honoring device residency."""
    t = tensor.detach()
    if is_resident:
        return t.clone()
    return t.cpu().contiguous() if t.device.type != "cpu" else t.contiguous()


def _store_buffer_value(
    dest: dict[Any, Any], key: Any, value: Any, resident_keys: set[Any]
) -> None:
    """Store one runtime buffer value respecting ``gpu_resident_buffer_keys``.

    Mirrors ``OmniIntermediateBuffer._store_value`` in ``vllm-omni@0.34.0``
    (``vllm_omni/worker_v2/model_states/intermediate_buffer.py``): clones
    ``resident_keys`` tensors (including inside lists) on device, copies
    non-resident device tensors to contiguous CPU tensors, and assigns
    non-tensor values as-is.
    """
    is_resident = key in resident_keys
    if isinstance(value, torch.Tensor):
        dest[key] = _prepare_buffer_tensor(value, is_resident=is_resident)
    elif isinstance(value, list):
        dest[key] = [
            _prepare_buffer_tensor(item, is_resident=is_resident)
            if isinstance(item, torch.Tensor)
            else item
            for item in value
        ]
    else:
        dest[key] = value


def _merge_embed_decode_span(
    existing_sub: dict[str, Any],
    incoming: dict[str, Any],
    resident_keys: set[Any],
) -> set[str]:
    """Merge incremental Thinker ``embed.decode`` spans via upstream helpers."""
    if not isinstance(incoming.get("decode"), torch.Tensor):
        return set()
    span_keys = {"decode_token_start", "decode_token_end"}
    if not span_keys.intersection(incoming):
        return set()
    incoming_span = get_tensor_span(
        incoming,
        tensor_key="decode",
        start_key="decode_token_start",
        end_key="decode_token_end",
    )
    if incoming_span is None:
        raise RuntimeError("Incoming Thinker decode delta has an invalid absolute span")
    existing_span = get_tensor_span(
        existing_sub,
        tensor_key="decode",
        start_key="decode_token_start",
        end_key="decode_token_end",
    )
    merged_span = incoming_span
    if existing_span is not None:
        merged_span = merge_tensor_spans(existing_span, incoming_span)
        if merged_span is None:
            raise RuntimeError(
                "Non-contiguous pending Thinker decode spans in model buffer: "
                f"existing=[{existing_span[1]}, {existing_span[2]}) "
                f"incoming=[{incoming_span[1]}, {incoming_span[2]})"
            )
    merged_tensor, merged_start, merged_end = merged_span
    _store_buffer_value(existing_sub, "decode", merged_tensor, resident_keys)
    existing_sub["decode_token_start"] = merged_start
    existing_sub["decode_token_end"] = merged_end
    return {"decode", "decode_token_start", "decode_token_end"}


def _resolve_num_code_groups(orig_model: Any) -> int | None:
    """Read ``num_code_groups`` across Talker model layouts without name checks."""
    for holder in (
        getattr(orig_model, "talker", None),
        getattr(orig_model, "talker_config", None),
        orig_model,
    ):
        val = getattr(holder, "num_code_groups", None)
        if isinstance(val, int) and val > 0:
            return val
    return None


class TalkerHookDriver:
    """Drives Talker ``preprocess``, ``talker_mtp``, and ``postprocess`` hooks.

    All per-request state is keyed strictly by ``req_id`` (never by TPU
    ``InputBatch`` row index, which is reused immediately when requests
    finish). Behavior is gated purely on model capabilities
    (``has_preprocess``, ``has_postprocess``, ``talker_mtp``,
    ``preprocess_batch``, ``set_batch_req_ids``, ``gpu_resident_buffer_keys``)
    so the same driver serves both Qwen3-Omni Talker and Qwen3-TTS Talker.
    """

    def __init__(self) -> None:
        self.buffers: dict[str, dict[str, Any]] = {}

    def clear(self) -> None:
        """Drop all tracked per-request state."""
        self.buffers.clear()

    def update(
        self,
        req_id: str,
        update_dict: dict[Any, Any] | None,
        *,
        model: Any = None,
        requests: dict[str, Any] | None = None,
    ) -> None:
        """Merge ``update_dict`` into ``buffers[req_id]``."""
        if not isinstance(update_dict, dict) or not update_dict:
            return
        orig_model = unwrap_model(model) if model is not None else None
        top_resident, nested_resident = _split_resident_keys(
            getattr(orig_model, "gpu_resident_buffer_keys", None)
        )
        existing = self.buffers.setdefault(req_id, {})
        for key, val in update_dict.items():
            if isinstance(key, tuple) and len(key) == 2:
                type_key, qual = key
                sub = existing.get(type_key)
                if not isinstance(sub, dict):
                    sub = {}
                    existing[type_key] = sub
                _store_buffer_value(
                    sub, qual, val, nested_resident.get(type_key, set())
                )
            elif isinstance(val, dict):
                sub = existing.get(key)
                if not isinstance(sub, dict):
                    sub = {}
                    existing[key] = sub
                sub_resident = nested_resident.get(key, set())
                merged_quals = (
                    _merge_embed_decode_span(sub, val, sub_resident)
                    if key == "embed"
                    else set()
                )
                for qual, sub_val in val.items():
                    if qual in merged_quals:
                        continue
                    _store_buffer_value(sub, qual, sub_val, sub_resident)
            else:
                _store_buffer_value(existing, key, val, top_resident)
        if requests is not None:
            req_state = requests.get(req_id)
            if req_state is not None:
                req_state.additional_information_cpu = existing

    def sync_requests(
        self,
        scheduler_output: Any,
        *,
        adapter: Any | None = None,
        model: Any = None,
        requests: dict[str, Any] | None = None,
    ) -> None:
        """Synchronize per-request hook buffers with one scheduler step.

        Drops finished, aborted, and resubmitted request IDs before seeding
        newly scheduled requests from ``adapter.req_additional_info`` (or raw
        request metadata when no adapter is active), merges cached request
        updates, and consumes newly arrived inter-stage payloads via
        ``adapter.pop_received_payload(req_id)``.
        """
        for req_id in scheduler_output.finished_req_ids:
            self.buffers.pop(req_id, None)

        req_additional_info = adapter.req_additional_info if adapter is not None else {}
        active_req_ids: set[str] = set()
        for new_req in scheduler_output.scheduled_new_reqs:
            req_id = new_req.req_id
            if is_warmup_request(req_id):
                continue
            active_req_ids.add(req_id)
            existing = self.buffers.setdefault(req_id, {})
            existing["req_id"] = req_id
            sampling_params = getattr(new_req, "sampling_params", None)
            if sampling_params is not None:
                existing["sampling_params"] = sampling_params
            if req_id in req_additional_info:
                init_info = req_additional_info[req_id]
            else:
                init_info = decode_additional_info(
                    getattr(new_req, "additional_information", None)
                )
            self.update(req_id, init_info, model=model, requests=requests)
            self.update(
                req_id,
                decode_additional_info(
                    getattr(new_req, "model_intermediate_buffer", None)
                ),
                model=model,
                requests=requests,
            )
            if requests is not None:
                req_state = requests.get(req_id)
                if req_state is not None:
                    req_state.additional_information_cpu = existing

        cached_reqs = scheduler_output.scheduled_cached_reqs
        cached_req_ids = cached_reqs.req_ids
        active_req_ids.update(
            rid for rid in cached_req_ids if not is_warmup_request(rid)
        )
        cached_infos = getattr(cached_reqs, "additional_information", None)
        if isinstance(cached_infos, dict):
            for req_id in cached_req_ids:
                if is_warmup_request(req_id):
                    continue
                self.update(
                    req_id,
                    decode_additional_info(cached_infos.get(req_id)),
                    model=model,
                    requests=requests,
                )

        active_req_ids.update(
            rid
            for rid in scheduler_output.num_scheduled_tokens
            if not is_warmup_request(rid)
        )

        if adapter is not None:
            for req_id in active_req_ids:
                payload = adapter.pop_received_payload(req_id)
                if isinstance(payload, dict) and payload:
                    self.update(req_id, payload, model=model, requests=requests)

    def prepare_inputs(
        self,
        model: Any,
        preprocess_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        chunk_spans: list[ChunkReqSpan],
        num_computed_arr: Any,
        num_prompt_arr: Any,
        *,
        requests: dict[str, Any] | None = None,
    ) -> torch.Tensor | None:
        """Run ``preprocess`` and decode-step ``talker_mtp`` for one runner chunk.

        Passes a cloned slice of ``preprocess_ids`` to ``model.preprocess`` so
        models that fill token IDs in place under MRv2 (such as Qwen3-TTS
        Talker) never mutate runner-owned buffers, keeps transient ``_omni_*``
        and ``mtp_inputs`` keys out of persistent buffers, and stores residual
        codec outputs honoring ``gpu_resident_buffer_keys``.
        """
        orig_model = unwrap_model(model)
        if not getattr(orig_model, "has_preprocess", False) or not chunk_spans:
            return inputs_embeds

        active_spans = [
            s
            for s in chunk_spans
            if s.tok_start < s.tok_end and not is_warmup_request(s.req_id)
        ]
        active_req_ids = [s.req_id for s in active_spans]

        set_batch_req_ids = getattr(orig_model, "set_batch_req_ids", None)
        if callable(set_batch_req_ids):
            set_batch_req_ids(active_req_ids)

        preprocess_batch = getattr(orig_model, "preprocess_batch", None)
        if callable(preprocess_batch) and active_req_ids:
            device = (
                inputs_embeds.device
                if inputs_embeds is not None
                else (
                    preprocess_ids.device
                    if preprocess_ids is not None
                    else torch.device("cpu")
                )
            )
            preprocess_batch(
                req_ids=active_req_ids,
                model_intermediate_buffer=self.buffers,
                device=device,
            )

        if inputs_embeds is None and preprocess_ids is not None:
            embed_fn = getattr(
                orig_model,
                "embed_input_ids",
                getattr(model, "embed_input_ids", None),
            )
            if callable(embed_fn):
                inputs_embeds = embed_fn(preprocess_ids)
        elif inputs_embeds is not None:
            # Avoid mutating a buffer owned by super()._get_model_inputs.
            inputs_embeds = inputs_embeds.clone()

        mtp_fn = getattr(orig_model, "talker_mtp", None)
        mtp_output_key = getattr(
            orig_model, "talker_mtp_output_key", ("codes", "audio")
        )
        for span in active_spans:
            req_info = self.buffers.setdefault(span.req_id, {})
            num_computed = int(num_computed_arr[span.batch_idx])
            prompt_len = int(num_prompt_arr[span.batch_idx])
            is_prefill = (
                (num_computed < prompt_len) if prompt_len > 0 else (num_computed == 0)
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
                preprocess_ids[tok_start:tok_end].clone()
                if preprocess_ids is not None
                else None
            )
            req_embeds = (
                inputs_embeds[tok_start:tok_end] if inputs_embeds is not None else None
            )
            proc_ids, proc_embeds, update_dict = orig_model.preprocess(
                input_ids=req_ids, input_embeds=req_embeds, **call_info
            )
            mtp_inputs = None
            if isinstance(update_dict, dict) and "mtp_inputs" in update_dict:
                update_dict = dict(update_dict)
                mtp_inputs = update_dict.pop("mtp_inputs")
            self.update(span.req_id, update_dict, model=orig_model, requests=requests)

            if isinstance(proc_embeds, torch.Tensor):
                if inputs_embeds is None:
                    total_tokens = (
                        preprocess_ids.shape[0]
                        if preprocess_ids is not None
                        else max(s.tok_end for s in chunk_spans)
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
                self.update(
                    span.req_id,
                    {mtp_output_key: code_predictor_codes},
                    model=orig_model,
                    requests=requests,
                )
        return inputs_embeds

    def run_postprocess(
        self,
        model: Any,
        hidden_states: torch.Tensor,
        chunk_spans: list[ChunkReqSpan],
        *,
        requests: dict[str, Any] | None = None,
    ) -> None:
        """Run ``model.postprocess`` for every active non-warmup request span."""
        orig_model = unwrap_model(model)
        if (
            not getattr(orig_model, "has_postprocess", False)
            or not chunk_spans
            or not isinstance(hidden_states, torch.Tensor)
        ):
            return
        for span in chunk_spans:
            if span.tok_start >= span.tok_end or is_warmup_request(span.req_id):
                continue
            req_info = self.buffers.get(span.req_id, {})
            post_kwargs = {k: v for k, v in req_info.items() if k != "hidden_states"}
            update_dict = orig_model.postprocess(
                hidden_states[span.tok_start : span.tok_end], **post_kwargs
            )
            self.update(span.req_id, update_dict, model=orig_model, requests=requests)

    def build_make_omni_output_kwargs(
        self,
        model: Any,
        chunk_spans: list[ChunkReqSpan],
    ) -> dict[str, Any]:
        """Gather per-span buffers and spans for ``model.make_omni_output``.

        Zero-fills missing ``codes["audio"]`` rows for warmup or uninitialized
        requests sharing a chunk with real requests, matching the device of the
        chunk's existing ``codes["audio"]`` tensors so mixed chunks never hit
        cross-device ``torch.cat``.
        """
        orig_model = unwrap_model(model)
        num_code_groups = _resolve_num_code_groups(orig_model)
        codes_device = torch.device("cpu")
        for span in chunk_spans:
            ac = self.buffers.get(span.req_id, {}).get("codes", {}).get("audio")
            if isinstance(ac, torch.Tensor):
                codes_device = ac.device
                break

        info_list: list[dict[str, Any]] = []
        for span in chunk_spans:
            buf = self.buffers.get(span.req_id, {})
            span_len = max(0, span.tok_end - span.tok_start)
            codes = buf.get("codes", {}).get("audio")
            has_valid_codes = (
                isinstance(codes, torch.Tensor)
                and codes.ndim == 2
                and codes.shape[0] == span_len
            )
            if not has_valid_codes and num_code_groups is not None:
                buf = {
                    **buf,
                    "codes": {
                        **buf.get("codes", {}),
                        "audio": torch.zeros(
                            (span_len, num_code_groups),
                            dtype=torch.long,
                            device=codes_device,
                        ),
                    },
                }
            info_list.append(buf)
        return {
            "model_intermediate_buffer": info_list,
            "request_token_spans": [(s.tok_start, s.tok_end) for s in chunk_spans],
        }
