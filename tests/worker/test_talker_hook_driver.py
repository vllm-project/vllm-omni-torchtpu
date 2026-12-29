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
"""Unit tests for src/vllm_omni_torchtpu/worker/talker_hook_driver.py."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm_omni_torchtpu.worker.inter_stage_payload import ChunkReqSpan
from vllm_omni_torchtpu.worker.talker_hook_driver import TalkerHookDriver


class _FakeAdapter:
    def __init__(
        self,
        *,
        req_additional_info: dict[str, dict[str, Any]] | None = None,
        payloads: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.req_additional_info: dict[str, dict[str, Any]] = dict(
            req_additional_info or {}
        )
        self._payloads: dict[str, list[dict[str, Any]]] = {
            k: list(v) for k, v in (payloads or {}).items()
        }

    def pop_received_payload(self, req_id: str) -> dict[str, Any] | None:
        queue = self._payloads.get(req_id)
        if not queue:
            return None
        return queue.pop(0)


class _FakeQwen3OmniTalkerModel:
    """Fake implementing Qwen3-Omni Talker hook contract (vllm-omni@0.34.0)."""

    has_preprocess = True
    has_postprocess = True
    has_talker_mtp = True

    def __init__(self, hidden_size: int = 4, num_code_groups: int = 16) -> None:
        self.hidden_size = hidden_size
        self.talker = SimpleNamespace(num_code_groups=num_code_groups)
        self.events: list[tuple[Any, ...]] = []

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.ones((input_ids.shape[0], self.hidden_size), dtype=torch.float32)

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None,
        **info: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        is_prefill = bool(info["_omni_is_prefill"])
        self.events.append(
            (
                "preprocess",
                is_prefill,
                info["_omni_prompt_len"],
                info["_omni_num_computed_tokens"],
                "embed" in info,
            )
        )
        span_len = input_ids.shape[0]
        if is_prefill:
            embeds = torch.full((span_len, self.hidden_size), 2.0)
            return (
                input_ids,
                embeds,
                {
                    "codes": {"audio": torch.zeros((span_len, 16), dtype=torch.long)},
                    "meta": {"prefill_seen": True},
                },
            )
        last_hidden = info["hidden_states"]["last"]
        text_step = torch.full((1, self.hidden_size), 0.5)
        embeds = torch.full((span_len, self.hidden_size), 3.0)
        return (
            input_ids,
            embeds,
            {
                "mtp_inputs": (last_hidden, text_step),
                "meta": {
                    "decode_steps": info.get("meta", {}).get("decode_steps", 0) + 1
                },
            },
        )

    def talker_mtp(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        last_talker_hidden: torch.Tensor,
        text_step: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.events.append(("talker_mtp", input_ids.tolist()))
        mtp_embeds = input_embeds + last_talker_hidden + text_step
        codes = torch.full((input_ids.shape[0], 16), 7, dtype=torch.long)
        return mtp_embeds, codes

    def postprocess(self, hidden_states: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        # hidden_states must NOT be passed in kwargs (stripped by driver).
        assert "hidden_states" not in kwargs
        self.events.append(("postprocess", tuple(hidden_states.shape)))
        return {"hidden_states": {"last": hidden_states[-1:].detach()}}


class _FakeQwen3TTSTalkerModel:
    """Fake implementing Qwen3-TTS Talker hook contract (vllm-omni@0.34.0)."""

    has_preprocess = True
    has_postprocess = True
    has_talker_mtp = True

    def __init__(self, hidden_size: int = 4, num_code_groups: int = 16) -> None:
        self.hidden_size = hidden_size
        self.talker_config = SimpleNamespace(
            num_code_groups=num_code_groups, codec_pad_id=2148
        )
        self.gpu_resident_buffer_keys: set[Any] = {
            ("codes", "audio"),
            ("hidden_states", "last"),
            ("embed", "prefill"),
            "top_resident_tensor",
        }
        self.events: list[tuple[Any, ...]] = []
        self.batch_req_ids: list[str] = []

    def set_batch_req_ids(self, req_ids: list[str]) -> None:
        self.batch_req_ids = list(req_ids)
        self.events.append(("set_batch_req_ids", list(req_ids)))

    def preprocess_batch(
        self,
        *,
        req_ids: list[str],
        model_intermediate_buffer: dict[str, dict[str, Any]],
        device: torch.device,
    ) -> None:
        self.events.append(("preprocess_batch", list(req_ids), device.type))
        for rid in req_ids:
            model_intermediate_buffer.setdefault(rid, {}).setdefault("meta", {})[
                "batch_prepped"
            ] = True

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.ones((input_ids.shape[0], self.hidden_size), dtype=torch.float32)

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None,
        **info: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        is_prefill = bool(info["_omni_is_prefill"])
        self.events.append(
            ("tts_preprocess", is_prefill, info.get("meta", {}).get("speaker"))
        )
        if is_prefill:
            # Qwen3-TTS fills input_ids in place under MRv2; driver must pass a clone.
            input_ids.fill_(self.talker_config.codec_pad_id)
            embeds = torch.full((input_ids.shape[0], self.hidden_size), 4.0)
            return (
                input_ids,
                embeds,
                {
                    "embed": {"prefill": embeds},
                    "codes": {
                        "audio": torch.zeros((input_ids.shape[0], 16), dtype=torch.long)
                    },
                    "meta": {"codec_frame_valid": torch.zeros((), dtype=torch.bool)},
                    "top_resident_tensor": torch.ones((1, self.hidden_size)),
                },
            )
        last_hidden = info["hidden_states"]["last"]
        text_step = torch.ones((1, self.hidden_size))
        return (
            input_ids,
            torch.full((1, self.hidden_size), 2.0),
            {
                "mtp_inputs": (last_hidden, text_step),
                "meta": {"codec_frame_valid": torch.ones((), dtype=torch.bool)},
            },
        )

    def talker_mtp(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        last_talker_hidden: torch.Tensor,
        text_step: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.events.append(("tts_mtp", input_ids.tolist()))
        return (
            input_embeds + last_talker_hidden + text_step,
            torch.full((input_ids.shape[0], 16), 11, dtype=torch.long),
        )

    def postprocess(self, hidden_states: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        self.events.append(("tts_postprocess", tuple(hidden_states.shape)))
        return {"hidden_states": {"last": hidden_states[-1:].detach()}}


def test_qwen3_omni_talker_prefill_and_decode_hook_order() -> None:
    driver = TalkerHookDriver()
    model = _FakeQwen3OmniTalkerModel()
    adapter = _FakeAdapter(
        payloads={
            "req-1": [
                {
                    "embed": {"prefill": torch.ones(3, 4)},
                    "hidden_states": {"output": torch.ones(3, 4)},
                }
            ]
        }
    )
    req_state = SimpleNamespace(additional_information_cpu=None)
    requests = {"req-1": req_state}
    sampling_params = SimpleNamespace(seed=7, max_tokens=32)

    # Step 0: Prefill
    sched0 = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req-1", sampling_params=sampling_params)
        ],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"req-1": 3},
    )
    driver.sync_requests(sched0, adapter=adapter, model=model, requests=requests)
    assert "embed" in driver.buffers["req-1"]
    assert driver.buffers["req-1"]["req_id"] == "req-1"
    assert driver.buffers["req-1"]["sampling_params"] is sampling_params
    assert req_state.additional_information_cpu is driver.buffers["req-1"]

    spans0 = [ChunkReqSpan(req_id="req-1", batch_idx=0, tok_start=0, tok_end=3)]
    embeds0 = driver.prepare_inputs(
        SimpleNamespace(_orig_mod=model),
        torch.tensor([10, 11, 12, 0]),
        None,
        spans0,
        np.array([0], dtype=np.int32),
        np.array([3], dtype=np.int32),
        requests=requests,
    )
    assert embeds0 is not None
    assert torch.all(embeds0[:3] == 2.0)
    # Transient keys must not leak into persistent buffers.
    for key in (
        "_omni_is_prefill",
        "_omni_prompt_len",
        "_omni_num_computed_tokens",
        "mtp_inputs",
    ):
        assert key not in driver.buffers["req-1"]

    driver.run_postprocess(model, torch.full((4, 4), 5.0), spans0, requests=requests)
    assert torch.all(driver.buffers["req-1"]["hidden_states"]["last"] == 5.0)
    kwargs0 = driver.build_make_omni_output_kwargs(model, spans0)
    assert kwargs0["request_token_spans"] == [(0, 3)]
    assert kwargs0["model_intermediate_buffer"][0]["codes"]["audio"].shape == (3, 16)

    # Step 1: Decode -> preprocess + talker_mtp + postprocess
    spans1 = [ChunkReqSpan(req_id="req-1", batch_idx=0, tok_start=0, tok_end=1)]
    embeds1 = driver.prepare_inputs(
        model,
        torch.tensor([42, 0]),
        None,
        spans1,
        np.array([3], dtype=np.int32),
        np.array([3], dtype=np.int32),
        requests=requests,
    )
    assert embeds1 is not None
    # 3.0 (preprocess) + 5.0 (last_hidden) + 0.5 (text_step) = 8.5
    assert torch.allclose(embeds1[0], torch.full((4,), 8.5))
    assert "mtp_inputs" not in driver.buffers["req-1"]
    assert torch.all(driver.buffers["req-1"]["codes"]["audio"] == 7)
    driver.run_postprocess(model, torch.full((2, 4), 9.0), spans1, requests=requests)

    assert model.events == [
        ("preprocess", True, 3, 0, True),
        ("postprocess", (3, 4)),
        ("preprocess", False, 3, 3, True),
        ("talker_mtp", [42]),
        ("postprocess", (1, 4)),
    ]


def test_qwen3_tts_talker_contract_and_inplace_fill_safety() -> None:
    driver = TalkerHookDriver()
    model = _FakeQwen3TTSTalkerModel()
    adapter = _FakeAdapter(
        req_additional_info={"tts-1": {"meta": {"speaker": "vivian"}}}
    )
    sched0 = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[SimpleNamespace(req_id="tts-1")],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"tts-1": 2},
    )
    driver.sync_requests(sched0, adapter=adapter, model=model)
    assert driver.buffers["tts-1"]["meta"]["speaker"] == "vivian"

    runner_input_ids = torch.tensor([100, 101, 0, 0], dtype=torch.long)
    spans0 = [ChunkReqSpan(req_id="tts-1", batch_idx=0, tok_start=0, tok_end=2)]
    embeds0 = driver.prepare_inputs(
        model,
        runner_input_ids,
        None,
        spans0,
        np.array([0], dtype=np.int32),
        np.array([2], dtype=np.int32),
    )
    assert embeds0 is not None
    assert torch.all(embeds0[:2] == 4.0)
    # Runner-owned input_ids must NOT be mutated by Qwen3-TTS in-place fill_().
    assert runner_input_ids.tolist() == [100, 101, 0, 0]
    assert driver.buffers["tts-1"]["meta"]["batch_prepped"] is True
    assert torch.equal(
        driver.buffers["tts-1"]["top_resident_tensor"], torch.ones((1, 4))
    )

    driver.run_postprocess(model, torch.full((4, 4), 6.0), spans0)
    spans1 = [ChunkReqSpan(req_id="tts-1", batch_idx=0, tok_start=0, tok_end=1)]
    embeds1 = driver.prepare_inputs(
        model,
        torch.tensor([15, 0], dtype=torch.long),
        None,
        spans1,
        np.array([2], dtype=np.int32),
        np.array([2], dtype=np.int32),
    )
    assert embeds1 is not None
    # 2.0 + 6.0 + 1.0 = 9.0
    assert torch.allclose(embeds1[0], torch.full((4,), 9.0))
    assert torch.all(driver.buffers["tts-1"]["codes"]["audio"] == 11)
    assert model.batch_req_ids == ["tts-1"]

    kwargs = driver.build_make_omni_output_kwargs(model, spans1)
    assert kwargs["model_intermediate_buffer"][0]["codes"]["audio"].shape == (1, 16)


def test_update_merges_contiguous_embed_decode_spans_and_rejects_gaps() -> None:
    driver = TalkerHookDriver()
    chunk0 = torch.full((2, 4), 1.0)
    chunk1 = torch.full((2, 4), 2.0)

    driver.update(
        "req-stream",
        {
            "embed": {
                "decode": chunk0,
                "decode_token_start": 0,
                "decode_token_end": 2,
            }
        },
    )
    driver.update(
        "req-stream",
        {
            "embed": {
                "decode": chunk1,
                "decode_token_start": 2,
                "decode_token_end": 4,
            }
        },
    )
    embed_buf = driver.buffers["req-stream"]["embed"]
    assert embed_buf["decode_token_start"] == 0
    assert embed_buf["decode_token_end"] == 4
    assert torch.equal(embed_buf["decode"], torch.cat([chunk0, chunk1], dim=0))

    with pytest.raises(RuntimeError, match="Non-contiguous pending Thinker decode"):
        driver.update(
            "req-stream",
            {
                "embed": {
                    "decode": torch.full((1, 4), 3.0),
                    "decode_token_start": 6,
                    "decode_token_end": 7,
                }
            },
        )


def test_update_handles_tuple_keys_and_clear_resets_state() -> None:
    driver = TalkerHookDriver()
    codes = torch.full((1, 16), 5, dtype=torch.long)
    driver.update("req-1", {("codes", "audio"): codes})
    assert torch.equal(driver.buffers["req-1"]["codes"]["audio"], codes)
    driver.clear()
    assert driver.buffers == {}


def test_request_id_isolation_slot_reuse_and_resubmission_cleanup() -> None:
    driver = TalkerHookDriver()
    model = _FakeQwen3OmniTalkerModel()

    # Multi-request batch: req-a at slot 0, req-b at slot 1.
    sched0 = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req-a", additional_information={"meta.tag": "A"}),
            SimpleNamespace(req_id="req-b", additional_information={"meta.tag": "B"}),
        ],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"req-a": 2, "req-b": 1},
    )
    driver.sync_requests(sched0, model=model)
    assert driver.buffers["req-a"]["meta"]["tag"] == "A"
    assert driver.buffers["req-b"]["meta"]["tag"] == "B"

    # req-a finishes and is resubmitted with new state in the same step;
    # req-b is aborted; req-c reuses batch slot 0.
    sched1 = SimpleNamespace(
        finished_req_ids={"req-a", "req-b"},
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req-a", additional_information={"meta.tag": "A2"}),
            SimpleNamespace(req_id="req-c", additional_information={"meta.tag": "C"}),
        ],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"req-a": 1, "req-c": 1},
    )
    driver.sync_requests(sched1, model=model)
    assert "req-b" not in driver.buffers
    assert driver.buffers["req-a"]["meta"]["tag"] == "A2"
    assert driver.buffers["req-c"]["meta"]["tag"] == "C"


def test_warmup_requests_skipped_and_zero_filled_in_mixed_chunk() -> None:
    driver = TalkerHookDriver()
    model = _FakeQwen3OmniTalkerModel(num_code_groups=16)

    sched = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(req_id="_warmup_0", additional_information={"meta.x": 1}),
            SimpleNamespace(req_id="real-1", additional_information={"meta.x": 2}),
        ],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"_warmup_0": 2, "real-1": 2},
    )
    driver.sync_requests(sched, model=model)
    assert "_warmup_0" not in driver.buffers
    assert "real-1" in driver.buffers

    mixed_spans = [
        ChunkReqSpan(req_id="_warmup_0", batch_idx=0, tok_start=0, tok_end=2),
        ChunkReqSpan(req_id="real-1", batch_idx=1, tok_start=2, tok_end=4),
        ChunkReqSpan(req_id="empty-req", batch_idx=2, tok_start=4, tok_end=4),
    ]
    base_embeds = torch.zeros((4, 4))
    out_embeds = driver.prepare_inputs(
        model,
        torch.zeros(4, dtype=torch.long),
        base_embeds,
        mixed_spans,
        np.array([0, 0, 0], dtype=np.int32),
        np.array([2, 2, 0], dtype=np.int32),
    )
    # Must clone base_embeds rather than mutating it in place.
    assert out_embeds is not None
    assert torch.all(base_embeds == 0.0)
    assert torch.all(out_embeds[2:4] == 2.0)

    driver.run_postprocess(model, torch.ones((4, 4)), mixed_spans)
    assert len(model.events) == 2  # only real-1 ran preprocess + postprocess

    kwargs = driver.build_make_omni_output_kwargs(model, mixed_spans[:2])
    warmup_buf, real_buf = kwargs["model_intermediate_buffer"]
    assert warmup_buf["codes"]["audio"].shape == (2, 16)
    assert torch.all(warmup_buf["codes"]["audio"] == 0)
    assert real_buf["codes"]["audio"].shape == (2, 16)
    assert warmup_buf["codes"]["audio"].device == real_buf["codes"]["audio"].device


def test_chunked_prefill_advances_without_calling_talker_mtp() -> None:
    driver = TalkerHookDriver()
    model = _FakeQwen3OmniTalkerModel()
    spans = [ChunkReqSpan(req_id="r1", batch_idx=0, tok_start=0, tok_end=2)]
    # prompt_len=5, num_computed=2 -> still prefill (2 < 5).
    driver.prepare_inputs(
        model,
        torch.tensor([1, 2]),
        None,
        spans,
        np.array([2], dtype=np.int32),
        np.array([5], dtype=np.int32),
    )
    assert model.events == [("preprocess", True, 5, 2, False)]


def test_prepare_inputs_allocates_full_chunk_when_ids_and_embeds_are_none() -> None:
    driver = TalkerHookDriver()

    class _EmbedOnlyPreprocessModel:
        has_preprocess = True

        def preprocess(
            self,
            input_ids: torch.Tensor | None,
            input_embeds: torch.Tensor | None,
            **info: Any,
        ) -> tuple[torch.Tensor | None, torch.Tensor, dict[str, Any]]:
            assert input_ids is None
            span_len = 2 if info["meta"]["tag"] == "first" else 3
            fill_val = 1.0 if info["meta"]["tag"] == "first" else 4.0
            return input_ids, torch.full((span_len, 4), fill_val), {}

    driver.update("req-a", {"meta": {"tag": "first"}})
    driver.update("req-b", {"meta": {"tag": "second"}})
    spans = [
        ChunkReqSpan(req_id="req-a", batch_idx=0, tok_start=0, tok_end=2),
        ChunkReqSpan(req_id="req-b", batch_idx=1, tok_start=2, tok_end=5),
    ]
    out_embeds = driver.prepare_inputs(
        _EmbedOnlyPreprocessModel(),
        None,
        None,
        spans,
        np.array([0, 0], dtype=np.int32),
        np.array([2, 3], dtype=np.int32),
    )
    assert out_embeds is not None
    assert out_embeds.shape == (5, 4)
    assert torch.all(out_embeds[0:2] == 1.0)
    assert torch.all(out_embeds[2:5] == 4.0)


def test_noop_for_models_without_talker_hooks() -> None:
    driver = TalkerHookDriver()
    plain_model = SimpleNamespace(has_preprocess=False, has_postprocess=False)
    base_embeds = torch.ones((2, 4))
    spans = [ChunkReqSpan(req_id="r1", batch_idx=0, tok_start=0, tok_end=2)]
    assert (
        driver.prepare_inputs(
            plain_model,
            torch.tensor([1, 2]),
            base_embeds,
            spans,
            np.array([0]),
            np.array([2]),
        )
        is base_embeds
    )
    driver.run_postprocess(plain_model, torch.ones((2, 4)), spans)
    assert driver.buffers == {}
