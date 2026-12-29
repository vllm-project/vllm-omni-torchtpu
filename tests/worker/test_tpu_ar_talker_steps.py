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
"""Unit tests for TPUARModelRunner Talker steps and Thinker multi-stage/single-stage."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm_omni.config import OmniModelConfig
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.outputs import OmniConnectorOutput, OmniModelRunnerOutput
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput

from vllm_omni_torchtpu.worker.tpu_ar_model_runner import (
    TPUARModelRunner,
    _OmniAsyncTPUModelRunnerOutput,
)
from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner


def _stage_config(**fields: Any) -> OmniModelConfig:
    defaults: dict[str, Any] = {
        "model_arch_config": SimpleNamespace(
            architectures=["Qwen3OmniMoeForConditionalGeneration"]
        ),
        "model_stage": "thinker",
        "stage_id": 0,
        "requires_full_payload_input": False,
        "custom_process_next_stage_input_func": None,
        "stage_connector_config": None,
        "multimodal_config": None,
        "use_v2_model_runner": True,
        "supports_native_mrv2_data_plane": True,
    }
    config = OmniModelConfig.__new__(OmniModelConfig)
    for name, value in {**defaults, **fields}.items():
        object.__setattr__(config, name, value)
    return config


class _FakeDataPlane:
    def __init__(self, *, transfer_rank: bool = True) -> None:
        self.transfer_rank = transfer_rank
        self.events: list[tuple[Any, ...]] = []
        self.connector_output = OmniConnectorOutput(stage_recv_req_ids={"r1"})

    def is_data_transfer_rank(self) -> bool:
        return self.transfer_rank

    def reserve_outputs(self, req_ids: list[str]) -> None:
        self.events.append(("reserve", list(req_ids)))

    def publish_output(self, output: OmniModelRunnerOutput) -> None:
        self.events.append(
            (
                "publish_output",
                list(output.req_ids),
                output.sampled_token_ids,
                output.inter_stage_outputs,
                output.full_payload_token_ranges,
                output._duplex_perf_chunks,
                output.sampled_token_ids_materialized,
            )
        )
        output.inter_stage_outputs = None

    def get_omni_connector_output(self) -> OmniConnectorOutput:
        return self.connector_output


class _FakeAdapter:
    """Duck-typed adapter matching Muskan PR #1/#2 OmniDataPlaneAdapter."""

    def __init__(
        self,
        *,
        transfer_rank: bool = True,
        received_payloads: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.data_plane = _FakeDataPlane(transfer_rank=transfer_rank)
        self.req_additional_info: dict[str, dict[str, Any]] = {}
        self._received = dict(received_payloads or {})
        self.events: list[tuple[Any, ...]] = []

    def begin_step(self, scheduler_output: Any) -> None:
        self.events.append(("begin_step", scheduler_output))

    def pop_received_payload(self, req_id: str) -> Any:
        return self._received.pop(req_id, None)

    def publish_step_outputs(
        self,
        req_ids: list[str],
        sampled_token_ids: list[list[int]] | None,
        multimodal_outputs: list[dict[str, Any] | None] | None,
    ) -> OmniConnectorOutput:
        self.events.append(
            (
                "publish_step_outputs",
                list(req_ids),
                sampled_token_ids,
                multimodal_outputs,
            )
        )
        return self.data_plane.connector_output

    def build_idle_output(
        self, scheduler_output: Any, base_output: ModelRunnerOutput | None = None
    ) -> ModelRunnerOutput:
        self.events.append(("build_idle_output", scheduler_output))
        base = base_output or EMPTY_MODEL_RUNNER_OUTPUT
        out = ModelRunnerOutput(
            req_ids=list(base.req_ids), sampled_token_ids=list(base.sampled_token_ids)
        )
        out.omni_connector_output = (  # type: ignore[attr-defined]
            self.data_plane.connector_output
        )
        return out


class _StaticOmniModel:
    """Thinker/single-stage stub returning fixed hidden states and sidecar outputs."""

    def __init__(
        self, hidden_shape: tuple[int, int], multimodal_outputs: dict[str, Any]
    ) -> None:
        self._hidden_shape = hidden_shape
        self._multimodal_outputs = multimodal_outputs

    def __call__(self, **kwargs: Any) -> torch.Tensor:
        del kwargs
        return torch.zeros(self._hidden_shape)

    def make_omni_output(self, hidden: torch.Tensor) -> OmniOutput:
        return OmniOutput(
            text_hidden_states=hidden, multimodal_outputs=self._multimodal_outputs
        )


class _FakeTalkerModel:
    """Talker model supporting both Qwen3-TTS (sender) and Qwen3-Omni (receiver)."""

    has_preprocess = True
    has_postprocess = True
    talker_config = SimpleNamespace(num_code_groups=16)

    def __init__(self, *, emit_client_audio: bool = False) -> None:
        self.emit_client_audio = emit_client_audio
        self.forward_calls: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        self.seen_thinker_layers: list[torch.Tensor] = []

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.ones((input_ids.shape[0], 4), dtype=torch.float32)

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None,
        **info: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        if info["_omni_is_prefill"]:
            # Mutate in place like Qwen3-TTS Talker under MRv2 to verify clone safety.
            input_ids.fill_(-1)
            thinker_h = info.get("hidden_states", {}).get("layer_24")
            if isinstance(thinker_h, torch.Tensor):
                self.seen_thinker_layers.append(thinker_h)
            fill_val = 4.0 if thinker_h is not None else 2.0
            return (
                input_ids,
                torch.full((input_ids.shape[0], 4), fill_val),
                {
                    "codes": {
                        "audio": torch.zeros((input_ids.shape[0], 16), dtype=torch.long)
                    }
                },
            )
        return (
            input_ids,
            torch.full((1, 4), 3.0),
            {"mtp_inputs": (info["hidden_states"]["last"], torch.ones((1, 4)))},
        )

    def talker_mtp(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        last_hidden: torch.Tensor,
        text_step: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del input_ids
        return (
            input_embeds + last_hidden + text_step,
            torch.full((1, 16), 9, dtype=torch.long),
        )

    def __call__(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del positions, kwargs
        self.forward_calls.append((input_ids, inputs_embeds))
        return torch.full((4, 4), 5.0)

    def postprocess(self, hidden_states: torch.Tensor, **_: Any) -> dict[str, Any]:
        return {"hidden_states": {"last": hidden_states[-1:].detach()}}

    def make_omni_output(
        self,
        hidden: torch.Tensor,
        *,
        model_intermediate_buffer: list[dict[str, Any]],
        request_token_spans: list[tuple[int, int]],
    ) -> OmniOutput:
        del request_token_spans
        codes = torch.cat(
            [buf["codes"]["audio"] for buf in model_intermediate_buffer], dim=0
        )
        mm: dict[str, Any] = {"codes": {"audio": codes}}
        if self.emit_client_audio:
            mm["audio"] = [torch.ones(8)]
            mm["sr"] = 24000
        # Simulate Talker slicing text_hidden_states to unpadded code length.
        return OmniOutput(
            text_hidden_states=hidden[: codes.shape[0]], multimodal_outputs=mm
        )


def _make_runner(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model_config: OmniModelConfig | None = None,
    adapter: _FakeAdapter | None = None,
    supports_mm_inputs: bool = False,
    async_scheduling: bool = False,
) -> TPUARModelRunner:
    def _fake_init(self: Any, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.speculative_config = vllm_config.speculative_config
        self.scheduler_config = vllm_config.scheduler_config
        self.parallel_config = vllm_config.parallel_config
        self.enforce_eager = False
        self.supports_mm_inputs = supports_mm_inputs
        self.is_driver_worker = True
        self.requests = {}
        self.model = None
        if adapter is not None:
            self.data_plane_adapter = adapter

    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_init)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.apply_omni_ar_model_patches",
        lambda *_, **__: False,
    )
    vc = SimpleNamespace(
        model_config=model_config if model_config is not None else _stage_config(),
        speculative_config=None,
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    return TPUARModelRunner(vc, torch.device("cpu"))


def _set_single_req_batch(
    runner: TPUARModelRunner,
    req_id: str,
    *,
    num_computed: int = 0,
    num_prompt: int = 2,
    chunk_tokens: int = 2,
) -> None:
    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=[req_id],
        num_computed_tokens_cpu=np.array([num_computed], dtype=np.int32),
        num_prompt_tokens=np.array([num_prompt], dtype=np.int32),
    )
    runner.query_start_loc_np = np.array([0, chunk_tokens], dtype=np.int32)
    runner._omni_chunk_req_slice = (0, 1)


def _sched_output(
    *,
    new_req_ids: list[str] | None = None,
    cached_req_ids: list[str] | None = None,
    finished_req_ids: set[str] | None = None,
    num_scheduled_tokens: dict[str, int] | None = None,
) -> SimpleNamespace:
    scheduled_tokens = dict(num_scheduled_tokens or {})
    return SimpleNamespace(
        finished_req_ids=set(finished_req_ids or ()),
        scheduled_new_reqs=[SimpleNamespace(req_id=rid) for rid in (new_req_ids or ())],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=list(cached_req_ids or ()),
            additional_information=None,
        ),
        num_scheduled_tokens=scheduled_tokens,
        total_num_scheduled_tokens=sum(scheduled_tokens.values()),
    )


def _wire_fake_tpu_execution(
    monkeypatch: pytest.MonkeyPatch,
    next_input_ids_box: list[torch.Tensor],
    sampled_box: list[list[list[int]]],
    *,
    return_embeds_from_base: bool = False,
) -> None:
    def _base_update(self: Any, sched: Any) -> bool:
        adapter = getattr(self, "data_plane_adapter", None)
        if adapter is not None:
            adapter.begin_step(sched)
        return True

    def _base_prepare(
        self: Any,
        sched: Any,
        start_index: int,
        num_decode_reqs: int,
        num_windowed_reqs: int | None = None,
    ) -> tuple[Any, ...]:
        del sched, num_decode_reqs, num_windowed_reqs
        return (None, None, None, self.input_batch.num_reqs, self.input_batch.num_reqs)

    def _base_get_inputs(
        self: Any, input_ids: torch.Tensor, mm_inputs: Any
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        del mm_inputs
        if return_embeds_from_base:
            return None, torch.ones((input_ids.shape[0], 4), dtype=torch.float32)
        return input_ids, None

    def _base_execute(
        self: Any, sched: Any, intermediate_tensors: Any = None
    ) -> ModelRunnerOutput | None:
        del intermediate_tensors
        self._update_states(sched)
        self._prepare_inputs(sched, 0, 0)
        in_ids, in_embeds = self._get_model_inputs(next_input_ids_box[0], None)
        hidden, _ = self.forward_model(
            in_ids, torch.arange(4, dtype=torch.long), inputs_embeds=in_embeds
        )
        # Runner must preserve full padded bucket tensor for logits indexing.
        assert hidden.shape == (4, 4)
        return None

    def _base_sample(self: Any, grammar_output: Any = None) -> ModelRunnerOutput:
        del grammar_output
        return ModelRunnerOutput(
            req_ids=list(self.input_batch.req_ids),
            sampled_token_ids=list(sampled_box[0]),
        )

    monkeypatch.setattr(TPUModelRunner, "_update_states", _base_update)
    monkeypatch.setattr(TPUModelRunner, "_prepare_inputs", _base_prepare)
    monkeypatch.setattr(TPUModelRunner, "_get_model_inputs", _base_get_inputs)
    monkeypatch.setattr(TPUModelRunner, "execute_model", _base_execute)
    monkeypatch.setattr(TPUModelRunner, "sample_tokens", _base_sample)


def test_qwen3_tts_talker_prefill_and_decode_steps_publish_codecs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _FakeAdapter()
    adapter.req_additional_info["r1"] = {"meta": {"speaker": "vivian"}}
    cfg = _stage_config(
        model_stage="talker",
        stage_id=0,
        custom_process_next_stage_input_func="pkg.mod.talker2code2wav",
    )
    runner = _make_runner(
        monkeypatch, model_config=cfg, adapter=adapter, supports_mm_inputs=False
    )
    talker = _FakeTalkerModel()
    runner.model = talker
    runner.requests = {"r1": SimpleNamespace(additional_information_cpu=None)}
    _set_single_req_batch(runner, "r1", num_computed=0, num_prompt=2, chunk_tokens=2)

    prefill_ids = torch.tensor([5, 6, 0, 0], dtype=torch.long)
    next_ids_box = [prefill_ids]
    sampled_box = [[[12]]]
    _wire_fake_tpu_execution(monkeypatch, next_ids_box, sampled_box)

    # Step 0: prefill.
    assert (
        runner.execute_model(
            _sched_output(new_req_ids=["r1"], num_scheduled_tokens={"r1": 2})
        )
        is None
    )
    assert prefill_ids[:2].tolist() == [5, 6]
    assert talker.forward_calls[-1][0] is None
    assert talker.forward_calls[-1][1] is not None
    assert torch.all(talker.forward_calls[-1][1][:2] == 2.0)

    out0 = runner.sample_tokens()
    assert isinstance(out0, OmniModelRunnerOutput)
    assert out0.omni_connector_output is adapter.data_plane.connector_output
    assert out0.inter_stage_outputs is None
    assert out0.multimodal_outputs is None
    pub0 = adapter.data_plane.events[-1]
    assert pub0[0] == "publish_output"
    assert pub0[1] == ["r1"]
    assert pub0[3][0]["codes.audio"].shape == (2, 16)
    assert pub0[4] == {"r1": (0, 2)}
    assert pub0[6] is True

    # Step 1: decode runs talker_mtp (3 + 5 + 1 = 9) and publishes 16-group frame.
    _set_single_req_batch(runner, "r1", num_computed=2, num_prompt=2, chunk_tokens=1)
    next_ids_box[0] = torch.tensor([12, 0, 0, 0], dtype=torch.long)
    sampled_box[0] = [[13]]

    assert (
        runner.execute_model(
            _sched_output(cached_req_ids=["r1"], num_scheduled_tokens={"r1": 1})
        )
        is None
    )
    dec_ids, dec_embeds = talker.forward_calls[-1]
    assert dec_ids is None
    assert dec_embeds is not None
    assert torch.allclose(dec_embeds[0], torch.full((4,), 9.0))

    out1 = runner.sample_tokens()
    assert isinstance(out1, OmniModelRunnerOutput)
    pub1 = adapter.data_plane.events[-1]
    assert pub1[0] == "publish_output"
    assert pub1[2] == [[13]]
    assert torch.all(pub1[3][0]["codes.audio"] == 9)
    assert pub1[4] == {"r1": (2, 3)}


def test_qwen3_omni_receiving_talker_consumes_thinker_payload_and_splits_client_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thinker_hidden = torch.full((2, 8), 3.0)
    adapter = _FakeAdapter(
        received_payloads={"r_omni": {"hidden_states": {"layer_24": thinker_hidden}}}
    )
    cfg = _stage_config(
        model_stage="talker",
        stage_id=1,
        requires_full_payload_input=True,
        custom_process_next_stage_input_func="pkg.mod.talker2code2wav",
    )
    runner = _make_runner(
        monkeypatch, model_config=cfg, adapter=adapter, supports_mm_inputs=True
    )
    talker = _FakeTalkerModel(emit_client_audio=True)
    runner.model = talker
    runner.requests = {"r_omni": SimpleNamespace(additional_information_cpu=None)}
    _set_single_req_batch(
        runner, "r_omni", num_computed=0, num_prompt=2, chunk_tokens=2
    )

    _wire_fake_tpu_execution(
        monkeypatch,
        [torch.tensor([1, 2, 0, 0], dtype=torch.long)],
        [[[7]]],
        return_embeds_from_base=True,
    )
    assert (
        runner.execute_model(
            _sched_output(new_req_ids=["r_omni"], num_scheduled_tokens={"r_omni": 2})
        )
        is None
    )
    assert len(talker.seen_thinker_layers) == 1
    assert torch.equal(talker.seen_thinker_layers[0], thinker_hidden)
    assert torch.all(talker.forward_calls[-1][1][:2] == 4.0)

    out = runner.sample_tokens()
    assert isinstance(out, OmniModelRunnerOutput)
    assert out.omni_connector_output is adapter.data_plane.connector_output
    assert out.inter_stage_outputs is None
    assert out.multimodal_outputs is not None
    assert set(out.multimodal_outputs[0].keys()) == {"audio", "sr"}
    pub = adapter.data_plane.events[-1]
    assert set(pub[3][0].keys()) == {"codes.audio"}
    assert pub[4] == {"r_omni": (0, 2)}


def test_thinker_async_multichunk_reserves_before_get_output_and_publishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _FakeAdapter()
    adapter.req_additional_info["r1"] = {"_duplex_perf": (2, 5)}
    cfg = _stage_config(
        model_stage="thinker",
        stage_id=0,
        custom_process_next_stage_input_func="pkg.mod.thinker2talker",
    )
    runner = _make_runner(
        monkeypatch,
        model_config=cfg,
        adapter=adapter,
        supports_mm_inputs=True,
        async_scheduling=True,
    )
    runner.model = _StaticOmniModel(
        (4, 8), {"hidden_states": {"layers": {24: torch.ones(4, 8)}}}
    )

    # Two chunks for the same request within one step: [0, 2) then [0, 1)
    # alongside a warmup span that must stay out of full_payload_token_ranges.
    _set_single_req_batch(runner, "r1", num_computed=3, chunk_tokens=2)
    runner.forward_model(torch.zeros(4, dtype=torch.long), torch.arange(4))
    runner.input_batch = SimpleNamespace(
        num_reqs=2,
        req_ids=["r1", "_warmup_0"],
        num_computed_tokens_cpu=np.array([3, 0], dtype=np.int32),
        num_prompt_tokens=np.array([4, 1], dtype=np.int32),
    )
    runner.query_start_loc_np = np.array([0, 1, 2], dtype=np.int32)
    runner._omni_chunk_req_slice = (0, 2)
    runner.forward_model(torch.zeros(4, dtype=torch.long), torch.arange(4))

    pending_out = ModelRunnerOutput(req_ids=["r1"], sampled_token_ids=[])
    materialized_out = ModelRunnerOutput(req_ids=["r1"], sampled_token_ids=[[99]])
    kv_sentinel = SimpleNamespace(tag="kv")
    async_out = AsyncTPUModelRunnerOutput.__new__(AsyncTPUModelRunnerOutput)
    async_out._model_runner_output = pending_out
    async_out.get_output = lambda: materialized_out  # type: ignore[method-assign]
    async_out.get_kv_connector_output = (  # type: ignore[method-assign]
        lambda: kv_sentinel
    )

    wrapped = runner._with_omni_connector_output(async_out)
    assert isinstance(wrapped, _OmniAsyncTPUModelRunnerOutput)
    assert wrapped.get_kv_connector_output() is kv_sentinel
    # Reserved on main thread BEFORE get_output() runs; not published yet.
    assert adapter.data_plane.events == [("reserve", ["r1"])]

    final = wrapped.get_output()
    assert isinstance(final, OmniModelRunnerOutput)
    assert final.sampled_token_ids == [[99]]
    assert final.omni_connector_output is adapter.data_plane.connector_output
    pub = adapter.data_plane.events[1]
    assert pub[0] == "publish_output"
    assert pub[1] == ["r1"]
    assert pub[2] == [[99]]
    assert pub[3][0]["hidden_states.layer_24"].shape == (3, 8)
    assert pub[4] == {"r1": (3, 6)}
    assert pub[5] == {"r1": (2, 5)}
    assert pub[6] is True


def test_sync_step_without_extra_meta_uses_adapter_publish_step_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _FakeAdapter()
    cfg = _stage_config(custom_process_next_stage_input_func="pkg.mod.thinker2talker")
    runner = _make_runner(monkeypatch, model_config=cfg, adapter=adapter)
    base_out = ModelRunnerOutput(req_ids=["r1"], sampled_token_ids=[[5]])
    result = runner._with_omni_connector_output(base_out)
    assert isinstance(result, OmniModelRunnerOutput)
    assert result.omni_connector_output is adapter.data_plane.connector_output
    assert adapter.events == [("publish_step_outputs", ["r1"], [[5]], None)]


def test_idle_step_promotes_connector_output_for_ipc_without_double_pumping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _FakeAdapter()
    cfg = _stage_config(custom_process_next_stage_input_func="pkg.mod.thinker2talker")
    runner = _make_runner(monkeypatch, model_config=cfg, adapter=adapter)
    sched_out = _sched_output()

    def _base_idle(
        self: Any, sched: Any, intermediate: Any = None
    ) -> ModelRunnerOutput:
        del intermediate
        return adapter.build_idle_output(sched, EMPTY_MODEL_RUNNER_OUTPUT)

    monkeypatch.setattr(OmniTPUModelRunner, "execute_model", _base_idle)
    out = runner.execute_model(sched_out)
    assert isinstance(out, OmniModelRunnerOutput)
    assert out is not EMPTY_MODEL_RUNNER_OUTPUT
    assert out.omni_connector_output is adapter.data_plane.connector_output
    assert getattr(EMPTY_MODEL_RUNNER_OUTPUT, "omni_connector_output", None) is None
    assert adapter.events == [("build_idle_output", sched_out)]

    monkeypatch.setattr(
        OmniTPUModelRunner,
        "execute_model",
        lambda self, *a, **kw: EMPTY_MODEL_RUNNER_OUTPUT,
    )
    assert runner.execute_model(sched_out) is EMPTY_MODEL_RUNNER_OUTPUT


def test_non_transfer_rank_skips_d2h_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _FakeAdapter(transfer_rank=False)
    cfg = _stage_config(custom_process_next_stage_input_func="pkg.mod.thinker2talker")
    runner = _make_runner(monkeypatch, model_config=cfg, adapter=adapter)
    assert runner._is_data_transfer_rank() is False
    _set_single_req_batch(runner, "r1", num_computed=0, chunk_tokens=2)
    runner.model = _StaticOmniModel(
        (4, 4), {"hidden_states": {"layers": {0: torch.ones(4, 4)}}}
    )
    runner.forward_model(torch.zeros(4, dtype=torch.long), torch.arange(4))
    out = runner._with_omni_connector_output(
        ModelRunnerOutput(req_ids=["r1"], sampled_token_ids=[[3]])
    )
    assert isinstance(out, OmniModelRunnerOutput)
    assert adapter.data_plane.events[-1][3] is None


def test_single_stage_thinker_path_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _make_runner(monkeypatch, adapter=None, supports_mm_inputs=True)
    _set_single_req_batch(runner, "r1", num_computed=0, chunk_tokens=2)
    runner.model = _StaticOmniModel((4, 8), {"embed": {"tts": torch.ones(4, 8)}})

    # Thinker has no Talker hooks, so _update_states must not populate buffers.
    monkeypatch.setattr(TPUModelRunner, "_update_states", lambda self, s: True)
    sched = _sched_output(new_req_ids=["r1"], num_scheduled_tokens={"r1": 2})
    sched.scheduled_new_reqs[0].additional_information = {"speaker": "vivian"}
    runner._update_states(sched)
    assert runner._talker_hooks.buffers == {}

    hidden, aux = runner.forward_model(
        torch.zeros(4, dtype=torch.long), torch.arange(4)
    )
    assert hidden.shape == (4, 8)
    assert aux is None
    assert runner._omni_chunk_outputs == []

    base_out = ModelRunnerOutput(req_ids=["r1"], sampled_token_ids=[[42]])
    monkeypatch.setattr(TPUModelRunner, "execute_model", lambda self, *a, **kw: None)
    monkeypatch.setattr(
        TPUModelRunner, "sample_tokens", lambda self, *a, **kw: base_out
    )
    assert runner.execute_model(_sched_output(num_scheduled_tokens={"r1": 2})) is None
    assert runner.sample_tokens() is base_out

    async_out = AsyncTPUModelRunnerOutput.__new__(AsyncTPUModelRunnerOutput)
    assert runner._with_omni_connector_output(async_out) is async_out


def test_single_stage_client_multimodal_output_is_attached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _make_runner(monkeypatch, adapter=None)
    _set_single_req_batch(runner, "r1", num_computed=0, chunk_tokens=1)
    runner.model = _StaticOmniModel((2, 4), {"audio": [torch.ones(16)], "sr": 24000})

    runner.forward_model(torch.zeros(2, dtype=torch.long), torch.arange(2))
    out = runner._with_omni_connector_output(
        ModelRunnerOutput(req_ids=["r1"], sampled_token_ids=[[1]])
    )
    assert isinstance(out, OmniModelRunnerOutput)
    assert out.inter_stage_outputs is None
    assert out.multimodal_outputs is not None
    assert set(out.multimodal_outputs[0].keys()) == {"audio", "sr"}


def test_execute_model_clears_staging_on_error_and_shutdown_chains_to_super(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _make_runner(monkeypatch, adapter=None)
    runner._talker_hooks.buffers["r1"] = {"k": 1}
    runner._omni_chunk_req_slice = (0, 1)
    runner._omni_chunk_outputs.append(([], {"x": 1}))
    runner._omni_step_token_ranges["r1"] = (0, 1)

    def _boom(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("step boom")

    monkeypatch.setattr(OmniTPUModelRunner, "execute_model", _boom)
    with pytest.raises(RuntimeError, match="step boom"):
        runner.execute_model(_sched_output())
    assert runner._omni_chunk_req_slice is None
    assert runner._omni_chunk_outputs == []
    assert runner._omni_step_token_ranges == {}

    events: list[str] = []
    monkeypatch.setattr(
        OmniTPUModelRunner,
        "shutdown",
        lambda self: events.append("base_shutdown"),
        raising=False,
    )
    runner.shutdown()
    assert runner._talker_hooks.buffers == {}
    assert events == ["base_shutdown"]
