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
"""Unit tests for src/vllm_omni_torchtpu/worker/tpu_ar_model_runner.py."""

from contextlib import nullcontext
from copy import copy
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm_omni.config import OmniModelConfig
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.outputs import OmniConnectorOutput, OmniModelRunnerOutput
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput

from vllm_omni_torchtpu.worker.inter_stage_payload import (
    ChunkReqSpan,
    decode_additional_info,
    merge_chunk_payload,
    slice_inter_stage_payload,
    to_omni_model_runner_output,
)
from vllm_omni_torchtpu.worker.tpu_ar_model_runner import (
    TPUARModelRunner,
    _OmniAsyncTPUModelRunnerOutput,
)
from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner


def _stage_config(**fields: Any) -> OmniModelConfig:
    defaults = dict(
        model_arch_config=SimpleNamespace(
            architectures=["Qwen3OmniMoeForConditionalGeneration"]
        ),
        model_stage="thinker",
        stage_id=0,
        async_chunk=False,
        use_v2_model_runner=True,
        supports_native_mrv2_data_plane=False,
        requires_full_payload_input=False,
        custom_process_next_stage_input_func=None,
        stage_connector_config=None,
        multimodal_config=None,
    )
    config = OmniModelConfig.__new__(OmniModelConfig)
    for name, value in {**defaults, **fields}.items():
        object.__setattr__(config, name, value)
    return config


def _make_base_output(
    req_ids: list[str],
    sampled_token_ids: list[list[int]] | None = None,
) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[] if sampled_token_ids is None else sampled_token_ids,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
    )


def _make_async_output(base_output: ModelRunnerOutput) -> AsyncTPUModelRunnerOutput:
    return AsyncTPUModelRunnerOutput(
        model_runner_output=base_output,
        copy_state=None,
        discard_sampled_tokens_req_indices=[],
    )


class _FakeDataPlane:
    """In-memory stand-in for ``OmniRunnerDataPlane`` recording lifecycle order."""

    def __init__(
        self,
        signals: OmniConnectorOutput | None = None,
        *,
        is_transfer_rank: bool = True,
    ) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.payloads: dict[str, dict[str, Any]] = {}
        self.signals = signals
        self.is_transfer_rank = is_transfer_rank
        self.closed = False

    def is_data_transfer_rank(self) -> bool:
        return self.is_transfer_rank

    def register_request(self, req: Any) -> None:
        self.events.append(("register", req.req_id))

    def register_receivers(self, handles: list[Any]) -> None:
        self.events.append(("receivers", list(handles)))

    def recv_full_payload_inputs(self, _sched: Any) -> None:
        self.events.append(("recv_full",))

    def request_terminal(self, req_ids: set[str]) -> None:
        self.events.append(("terminal", set(req_ids)))

    def abort_requests(self, req_ids: set[str]) -> None:
        self.events.append(("abort", set(req_ids)))

    def pop_local_stage_payload(self, req_id: str) -> dict[str, Any] | None:
        return self.payloads.pop(req_id, None)

    def reserve_outputs(self, req_ids: list[str]) -> None:
        self.events.append(("reserve", list(req_ids)))

    def publish_output(self, output: OmniModelRunnerOutput) -> None:
        self.events.append(
            (
                "publish",
                list(output.req_ids),
                output.sampled_token_ids,
                output.sampled_token_ids_materialized,
                output.inter_stage_outputs,
                output._duplex_perf_chunks,
                output.full_payload_token_ranges,
            )
        )
        output.inter_stage_outputs = None

    def get_omni_connector_output(self) -> OmniConnectorOutput | None:
        return self.signals

    def attach_omni_connector_output(self, result: Any) -> Any:
        if self.signals is None:
            return result
        wrapped = copy(result)
        wrapped.omni_connector_output = self.signals
        return wrapped

    def release_shm_resources(self, req_ids: list[str]) -> int:
        self.events.append(("release_shm", list(req_ids)))
        return len(req_ids)

    def close(self) -> None:
        self.closed = True
        self.events.append(("close",))


@pytest.fixture(autouse=True)
def _stub_tpu_model_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_init(self: Any, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.speculative_config = vllm_config.speculative_config
        self.enforce_eager = bool(getattr(self.model_config, "enforce_eager", False))
        self.supports_mm_inputs = True
        self.requests: dict[str, Any] = {}
        self.model = SimpleNamespace()

    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_init)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.apply_omni_ar_model_patches",
        lambda *_, **__: False,
    )


@pytest.fixture
def tpu_ar_model_runner(request: pytest.FixtureRequest) -> TPUARModelRunner:
    model_config = getattr(request, "param", None)
    if model_config is None:
        model_config = _stage_config()
    vllm_config = SimpleNamespace(
        model_config=model_config,
        speculative_config=None,
    )
    return TPUARModelRunner(
        vllm_config,
        torch.device("tpu"),
        profiler_rank=0,
        profiler_world_size=1,
    )


class _StageModel:
    def __init__(
        self,
        result: Any,
        *,
        has_preprocess: bool = False,
        has_postprocess: bool = False,
        multimodal_outputs: dict[str, Any] | None = None,
    ):
        self.result = result
        self.has_preprocess = has_preprocess
        self.has_postprocess = has_postprocess
        self.multimodal_outputs = (
            {"embed": {}} if multimodal_outputs is None else multimodal_outputs
        )
        self.wrapped: list[Any] = []
        self.kwargs: dict[str, Any] = {}

    def __call__(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.result

    def make_omni_output(self, model_outputs: Any, **kwargs: Any) -> OmniOutput:
        self.wrapped.append(model_outputs)
        hidden = model_outputs[0] if isinstance(model_outputs, tuple) else model_outputs
        return OmniOutput(
            text_hidden_states=hidden, multimodal_outputs=self.multimodal_outputs
        )


@pytest.mark.parametrize(
    ("tpu_ar_model_runner", "expected"),
    [
        (_stage_config(model_stage="thinker", stage_id=0), ("thinker", 0)),
        (SimpleNamespace(architectures=[]), (None, None)),
    ],
    indirect=["tpu_ar_model_runner"],
    ids=["omni_stage_config", "plain_vllm_config"],
)
def test_tpu_ar_model_runner_stage_metadata(
    tpu_ar_model_runner: TPUARModelRunner,
    expected: tuple[str | None, int | None],
) -> None:
    assert (tpu_ar_model_runner.model_stage, tpu_ar_model_runner.stage_id) == expected


@pytest.mark.parametrize(
    ("model_config", "speculative_config", "match"),
    [
        (
            _stage_config(
                use_v2_model_runner=True,
                supports_native_mrv2_data_plane=False,
                custom_process_next_stage_input_func="pkg.mod.thinker2talker",
            ),
            None,
            "native MRv2 data plane",
        ),
        (
            _stage_config(
                use_v2_model_runner=False,
                supports_native_mrv2_data_plane=True,
                custom_process_next_stage_input_func="pkg.mod.thinker2talker",
            ),
            None,
            "native MRv2 data plane",
        ),
        (
            _stage_config(),
            SimpleNamespace(method="eagle3"),
            "speculative_config",
        ),
    ],
    ids=["no_native_mrv2_flag", "v1_flag_with_connectors", "speculative_config"],
)
def test_tpu_ar_model_runner_init_rejects_unsupported_config_before_super(
    monkeypatch: pytest.MonkeyPatch,
    model_config: Any,
    speculative_config: Any,
    match: str,
) -> None:
    super_called = False

    def _fail_if_called(self: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal super_called
        super_called = True

    monkeypatch.setattr(TPUModelRunner, "__init__", _fail_if_called)
    vllm_config = SimpleNamespace(
        model_config=model_config,
        speculative_config=speculative_config,
    )
    with pytest.raises(NotImplementedError, match=match):
        TPUARModelRunner(
            vllm_config,
            torch.device("tpu"),
            profiler_rank=0,
            profiler_world_size=1,
        )
    assert super_called is False


@pytest.mark.parametrize("async_chunk", [True, False], ids=["async_chunk", "full_mode"])
def test_tpu_ar_runner_init_wires_native_mrv2_data_plane(
    monkeypatch: pytest.MonkeyPatch,
    async_chunk: bool,
) -> None:
    created: list[tuple[Any, Any]] = []
    fake_plane = _FakeDataPlane()

    def _create_plane(vllm_cfg: Any, model_cfg: Any) -> _FakeDataPlane:
        created.append((vllm_cfg, model_cfg))
        return fake_plane

    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_model_runner.OmniRunnerDataPlane",
        _create_plane,
    )
    cfg = _stage_config(
        use_v2_model_runner=True,
        supports_native_mrv2_data_plane=True,
        async_chunk=async_chunk,
        custom_process_next_stage_input_func="pkg.mod.thinker2talker",
    )
    vllm_cfg = SimpleNamespace(model_config=cfg, speculative_config=None)
    runner = TPUARModelRunner(vllm_cfg, torch.device("tpu"))
    assert runner._omni_data_plane is fake_plane
    assert created == [(vllm_cfg, cfg)]


@pytest.mark.parametrize(
    ("has_preprocess", "has_postprocess"),
    [
        (False, False),
        (True, True),
    ],
    ids=["thinker", "talker"],
)
def test_load_model_loads_thinker_and_talker_stages(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    has_preprocess: bool,
    has_postprocess: bool,
) -> None:
    model = _StageModel(
        torch.zeros(1, 4),
        has_preprocess=has_preprocess,
        has_postprocess=has_postprocess,
    )
    monkeypatch.setattr(
        TPUModelRunner,
        "load_model",
        lambda self: setattr(self, "model", model),
    )
    tpu_ar_model_runner.load_model()
    loaded = tpu_ar_model_runner.get_model()
    assert loaded is model
    assert (loaded.has_preprocess, loaded.has_postprocess) == (
        has_preprocess,
        has_postprocess,
    )


@pytest.mark.parametrize("enforce_eager", [False, True])
def test_load_model_forwards_enforce_eager_to_thinker_patch(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    enforce_eager: bool,
) -> None:
    events: list[tuple[Any, ...]] = []
    model = _StageModel(torch.zeros(1, 4))

    def _record_patch(archs: Any, *, enforce_eager: bool = False) -> bool:
        events.append(("patch", archs, enforce_eager))
        return False

    def _record_super_load(self: Any) -> None:
        events.append(("super_load",))
        self.model = model

    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.apply_omni_ar_model_patches",
        _record_patch,
    )
    monkeypatch.setattr(TPUModelRunner, "load_model", _record_super_load)
    tpu_ar_model_runner.enforce_eager = enforce_eager
    tpu_ar_model_runner.load_model()
    assert events == [
        ("patch", ["Qwen3OmniMoeForConditionalGeneration"], enforce_eager),
        ("super_load",),
    ]


_HIDDEN = torch.arange(8.0).reshape(2, 4)
_AUX = torch.ones(2, 4)
_STAGED = (_HIDDEN, {"layer_0": torch.zeros(2, 4)})
_INTERMEDIATE = IntermediateTensors({"hidden_states": _HIDDEN})


class _PlainVllmModel:
    def __init__(self, result: Any) -> None:
        self.result = result

    def __call__(self, **kwargs: Any) -> Any:
        return self.result


@pytest.mark.parametrize(
    ("raw_output", "intermediate_tensors", "expected_out", "expected_wrapped"),
    [
        (_HIDDEN, None, _HIDDEN, [_HIDDEN]),
        ([_HIDDEN], None, _HIDDEN, [_HIDDEN]),
        (_STAGED, None, _HIDDEN, [_STAGED]),
        (OmniOutput(text_hidden_states=_HIDDEN), None, _HIDDEN, []),
        (_INTERMEDIATE, _INTERMEDIATE, _INTERMEDIATE, []),
    ],
    ids=[
        "tensor",
        "single_elem_list",
        "staged_tuple",
        "omni_output",
        "intermediate_tensors",
    ],
)
def test_forward_model_normalizes_stage_outputs(
    tpu_ar_model_runner: TPUARModelRunner,
    raw_output: Any,
    intermediate_tensors: IntermediateTensors | None,
    expected_out: Any,
    expected_wrapped: list[Any],
) -> None:
    ids, pos = torch.tensor([1, 2]), torch.tensor([0, 1])
    model = _StageModel(raw_output)
    tpu_ar_model_runner.model = model

    out, aux = tpu_ar_model_runner.forward_model(
        ids, pos, intermediate_tensors=intermediate_tensors
    )
    assert out is expected_out
    assert aux is None
    assert model.wrapped == expected_wrapped
    if intermediate_tensors is None:
        assert "intermediate_tensors" not in model.kwargs
    else:
        assert model.kwargs["intermediate_tensors"] is intermediate_tensors


@pytest.mark.parametrize(
    ("raw_output", "expected_out", "expected_aux"),
    [
        (_HIDDEN, _HIDDEN, None),
        ([_HIDDEN], _HIDDEN, None),
        ((_HIDDEN, _AUX), _HIDDEN, _AUX),
        (_INTERMEDIATE, _INTERMEDIATE, None),
    ],
    ids=["tensor", "single_elem_list", "draft_aux_tuple", "intermediate_tensors"],
)
def test_forward_model_supports_plain_vllm_models(
    tpu_ar_model_runner: TPUARModelRunner,
    raw_output: Any,
    expected_out: Any,
    expected_aux: Any,
) -> None:
    ids, pos = torch.tensor([1, 2]), torch.tensor([0, 1])
    tpu_ar_model_runner.model = _PlainVllmModel(raw_output)

    out, aux = tpu_ar_model_runner.forward_model(ids, pos)
    assert out is expected_out
    assert aux is expected_aux


@pytest.mark.parametrize(
    (
        "mm_budget_tokens",
        "max_model_len",
        "enforce_eager",
        "pp_is_first",
        "supports_mm_inputs",
        "expected",
    ),
    [
        pytest.param(512, 8192, False, True, True, 512, id="mm_budget_512"),
        pytest.param(
            None, 416, False, True, True, 4096, id="unclamped_scheduler_budget"
        ),
        pytest.param(2048, 8192, True, True, True, None, id="skip_enforce_eager"),
        pytest.param(2048, 8192, False, False, True, None, id="skip_not_pp_first"),
        pytest.param(2048, 8192, False, True, False, None, id="skip_no_mm_inputs"),
    ],
)
def test_capture_model_audio_warmup(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    mm_budget_tokens: int | None,
    max_model_len: int,
    enforce_eager: bool,
    pp_is_first: bool,
    supports_mm_inputs: bool,
    expected: int | None,
) -> None:
    events: list[tuple[Any, ...]] = []

    def _record_super_capture(_self: Any) -> None:
        events.append(("super_capture",))

    def _record_precompile(
        model_arg: Any,
        max_tokens: int,
        *,
        multimodal_config: Any = None,
        timed: Any = None,
    ) -> None:
        events.append(("precompile", model_arg, max_tokens, multimodal_config, timed))

    def _timed(_label: str) -> Any:
        return nullcontext()

    monkeypatch.setattr(TPUModelRunner, "capture_model", _record_super_capture)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.precompile_omni_ar_encoders",
        _record_precompile,
    )
    mm_config = SimpleNamespace(get_limit_per_prompt=lambda m: 1 if m == "audio" else 0)
    unwrapped_model = SimpleNamespace()
    tpu_ar_model_runner.enforce_eager = enforce_eager
    tpu_ar_model_runner._pp_is_first = pp_is_first
    tpu_ar_model_runner.supports_mm_inputs = supports_mm_inputs
    tpu_ar_model_runner._precompile_timed = _timed
    tpu_ar_model_runner.model = SimpleNamespace(wrapped=unwrapped_model)
    monkeypatch.setattr(tpu_ar_model_runner, "get_model", lambda: unwrapped_model)
    tpu_ar_model_runner.model_config = _stage_config(
        max_model_len=max_model_len, multimodal_config=mm_config
    )
    tpu_ar_model_runner.mm_budget = (
        SimpleNamespace(get_encoder_budget=lambda: mm_budget_tokens)
        if mm_budget_tokens is not None
        else None
    )
    tpu_ar_model_runner.scheduler_config = SimpleNamespace(
        max_num_encoder_input_tokens=4096
    )
    tpu_ar_model_runner.capture_model()
    want: list[tuple[Any, ...]] = [("super_capture",)]
    if expected is not None:
        want.append(("precompile", unwrapped_model, expected, mm_config, _timed))
    assert events == want


def test_update_states_syncs_buffers_and_native_payloads_and_cleans_finished(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    plane = _FakeDataPlane()
    plane.payloads["req-1"] = {
        "embed": {"decode": torch.ones(1, 4)},
        "meta": {"from_plane": True},
    }
    tpu_ar_model_runner._omni_data_plane = plane  # type: ignore[assignment]
    tpu_ar_model_runner.model = SimpleNamespace(
        gpu_resident_buffer_keys={("hidden_states", "last")}
    )
    tpu_ar_model_runner.model_intermediate_buffer["done-req"] = {"meta": {"old": 1}}
    tpu_ar_model_runner.model_intermediate_buffer["req-1"] = {
        "meta": {"decode_flag": True},
    }
    req_state = SimpleNamespace(additional_information_cpu=None)
    tpu_ar_model_runner.requests["req-1"] = req_state

    monkeypatch.setattr(TPUModelRunner, "_update_states", lambda self, _s: True)
    sched = SimpleNamespace(
        finished_req_ids={"done-req"},
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-1",
                additional_information={"meta.speaker": "ethan"},
                model_intermediate_buffer={
                    "hidden_states": {"last": torch.arange(4.0)}
                },
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-1"],
            additional_information={"req-1": {"meta.step": 2}},
        ),
        num_scheduled_tokens={"req-1": 1},
    )

    assert tpu_ar_model_runner._update_states(sched) is True
    assert "done-req" not in tpu_ar_model_runner.model_intermediate_buffer
    buf = tpu_ar_model_runner.model_intermediate_buffer["req-1"]
    assert buf["meta"] == {
        "decode_flag": True,
        "speaker": "ethan",
        "step": 2,
        "from_plane": True,
    }
    assert torch.equal(buf["hidden_states"]["last"], torch.arange(4.0))
    assert torch.equal(buf["embed"]["decode"], torch.ones(1, 4))
    assert req_state.additional_information_cpu is buf


@pytest.mark.parametrize("async_chunk", [True, False], ids=["async_chunk", "full_mode"])
def test_prepare_native_data_plane_registers_skips_warmup_and_routes_terminals(
    tpu_ar_model_runner: TPUARModelRunner,
    async_chunk: bool,
) -> None:
    plane = _FakeDataPlane()
    tpu_ar_model_runner._omni_data_plane = plane  # type: ignore[assignment]
    tpu_ar_model_runner.model_config = _stage_config(async_chunk=async_chunk)
    sched = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id="_warmup_0"),
            SimpleNamespace(req_id="req-1"),
        ],
        pending_input_registrations=["handle-1"],
        data_plane_terminal_req_ids={"done-ok", "done-discarded"},
        discarded_req_ids={"done-discarded"},
        finished_req_ids={"done-ok", "done-discarded", "aborted-1"},
    )
    tpu_ar_model_runner._prepare_native_data_plane(sched)
    assert ("register", "req-1") in plane.events
    assert ("register", "_warmup_0") not in plane.events
    assert ("receivers", ["handle-1"]) in plane.events
    assert (("recv_full",) in plane.events) is (not async_chunk)
    assert ("terminal", {"done-ok"}) in plane.events
    assert ("abort", {"done-discarded", "aborted-1"}) in plane.events


def test_async_sample_tokens_defers_native_publish_and_forwards_token_ranges(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    signals = OmniConnectorOutput(chunk_ready_req_ids={"r0"})
    plane = _FakeDataPlane(signals=signals)
    tpu_ar_model_runner._omni_data_plane = plane  # type: ignore[assignment]
    tpu_ar_model_runner.model_intermediate_buffer["r0"] = {
        "duplex": {"perf_chunk": [2, 7]}
    }
    tpu_ar_model_runner._omni_chunk_outputs = [
        (
            [ChunkReqSpan("r0", batch_idx=0, tok_start=0, tok_end=2)],
            {"codes": {"audio": torch.tensor([[1, 2], [3, 4]])}},
        )
    ]
    tpu_ar_model_runner._omni_step_token_ranges = {"r0": (4, 6)}

    base_out = _make_base_output(["r0"])
    inner_async = _make_async_output(base_out)

    def _materialize(self: Any) -> ModelRunnerOutput:
        plane.events.append(("materialize",))
        self._model_runner_output.sampled_token_ids = [[42]]
        return self._model_runner_output

    inner_async.get_output = MethodType(_materialize, inner_async)  # type: ignore[method-assign]
    monkeypatch.setattr(TPUModelRunner, "sample_tokens", lambda self, _g: inner_async)

    wrapped = tpu_ar_model_runner.sample_tokens(None)
    assert isinstance(wrapped, _OmniAsyncTPUModelRunnerOutput)
    assert plane.events == [("reserve", ["r0"])]

    final = wrapped.get_output()
    assert isinstance(final, OmniModelRunnerOutput)
    assert final.sampled_token_ids == [[42]]
    assert final.sampled_token_ids_materialized is True
    assert final.omni_connector_output is signals
    assert final.inter_stage_outputs is None
    assert final.full_payload_token_ranges == {"r0": (4, 6)}
    assert [ev[0] for ev in plane.events] == ["reserve", "materialize", "publish"]
    publish_ev = plane.events[2]
    assert publish_ev[1] == ["r0"]
    assert publish_ev[2] == [[42]]
    assert publish_ev[3] is True
    assert torch.equal(
        publish_ev[4][0]["codes"]["audio"], torch.tensor([[1, 2], [3, 4]])
    )
    assert publish_ev[5] == {"r0": (2, 7)}
    assert publish_ev[6] == {"r0": (4, 6)}


def test_sync_native_output_and_empty_step_do_not_mutate_singleton(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    signals = OmniConnectorOutput(chunk_ready_req_ids={"r0"})
    plane = _FakeDataPlane(signals=signals)
    tpu_ar_model_runner._omni_data_plane = plane  # type: ignore[assignment]

    empty_out = tpu_ar_model_runner._with_omni_connector_output(
        EMPTY_MODEL_RUNNER_OUTPUT
    )
    assert isinstance(empty_out, OmniModelRunnerOutput)
    assert empty_out.omni_connector_output is signals
    assert getattr(EMPTY_MODEL_RUNNER_OUTPUT, "omni_connector_output", None) is None

    tpu_ar_model_runner._omni_chunk_outputs = [
        (
            [ChunkReqSpan("r0", batch_idx=0, tok_start=0, tok_end=1)],
            {"codes": {"audio": torch.tensor([[9, 8]])}},
        )
    ]
    tpu_ar_model_runner._omni_step_token_ranges = {"r0": (0, 1)}
    sync_out = tpu_ar_model_runner._with_omni_connector_output(
        _make_base_output(["r0"], [[7]])
    )
    assert isinstance(sync_out, OmniModelRunnerOutput)
    assert sync_out.sampled_token_ids_materialized is True
    assert sync_out.omni_connector_output is signals
    assert sync_out.full_payload_token_ranges == {"r0": (0, 1)}
    assert [ev[0] for ev in plane.events] == ["reserve", "publish"]


def test_finalize_native_data_plane_rejects_unmaterialized_tokens(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    tpu_ar_model_runner._omni_data_plane = _FakeDataPlane()  # type: ignore[assignment]
    unmaterialized = OmniModelRunnerOutput(
        req_ids=["r0"],
        sampled_token_ids=[[1]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        sampled_token_ids_materialized=False,
    )
    with pytest.raises(RuntimeError, match="non-materialized sampled_token_ids"):
        tpu_ar_model_runner._finalize_native_data_plane_output(unmaterialized)


def test_single_stage_without_chunk_outputs_returns_async_output_unwrapped(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    inner = _make_async_output(_make_base_output(["r0"]))
    assert tpu_ar_model_runner._with_omni_connector_output(inner) is inner


def test_release_shm_and_shutdown_delegate_to_native_data_plane(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    plane = _FakeDataPlane()
    tpu_ar_model_runner._omni_data_plane = plane  # type: ignore[assignment]
    parent_called = False

    def _record_parent(self: Any) -> None:
        nonlocal parent_called
        parent_called = True

    monkeypatch.setattr(TPUModelRunner, "shutdown", _record_parent, raising=False)
    assert tpu_ar_model_runner.release_omni_shm_resources(["r0", "r1"]) == 2
    tpu_ar_model_runner.shutdown()
    assert plane.closed is True
    assert tpu_ar_model_runner._omni_data_plane is None
    assert parent_called is True
    assert tpu_ar_model_runner.release_omni_shm_resources(["r0"]) == 0


def test_forward_model_multi_chunk_slicing_and_dummy_run_isolation(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    tpu_ar_model_runner.input_batch = SimpleNamespace(
        num_reqs=2,
        req_ids=["r0", "r1"],
        num_computed_tokens_cpu=np.array([0, 3], dtype=np.int32),
    )
    tpu_ar_model_runner.query_start_loc_np = np.array([0, 2, 3], dtype=np.int32)
    tpu_ar_model_runner.model = _StageModel(
        torch.zeros(3, 4),
        multimodal_outputs={
            "hidden_states": {"layers": {0: torch.arange(12.0).reshape(3, 4)}},
            "embed": {"tts_bos": [torch.ones(1, 1, 4)]},
        },
    )
    tpu_ar_model_runner._omni_chunk_req_slice = (0, 2)
    tpu_ar_model_runner.forward_model(torch.zeros(3, dtype=torch.long), torch.arange(3))
    assert tpu_ar_model_runner._omni_chunk_req_slice is None

    # Follow-up _dummy_run must not append stale request spans.
    tpu_ar_model_runner.forward_model(torch.zeros(3, dtype=torch.long), torch.arange(3))
    assert len(tpu_ar_model_runner._omni_chunk_outputs) == 1
    assert tpu_ar_model_runner._omni_step_token_ranges == {"r0": (0, 2), "r1": (3, 4)}

    out = tpu_ar_model_runner._with_omni_connector_output(
        _make_base_output(["r0", "r1"], [[10], [20]])
    )
    assert isinstance(out, ModelRunnerOutput)
    payloads = out.inter_stage_outputs  # type: ignore[attr-defined]
    assert len(payloads) == 2
    assert torch.equal(
        payloads[0]["hidden_states"]["layers"][0], torch.arange(8.0).reshape(2, 4)
    )
    assert torch.equal(
        payloads[1]["hidden_states"]["layers"][0], torch.arange(8.0, 12.0).reshape(1, 4)
    )
    assert torch.equal(payloads[0]["embed"]["tts_bos"], torch.ones(1, 1, 4))
    assert torch.equal(payloads[1]["embed"]["tts_bos"], torch.ones(1, 1, 4))


def test_inter_stage_payload_helpers() -> None:
    assert decode_additional_info({"meta.speaker": "ethan", "codes.audio": [1]}) == {
        "meta": {"speaker": "ethan"},
        "codes": {"audio": [1]},
    }
    raw = {
        "codes": {"audio": torch.tensor([[1, 2], [3, 4], [5, 6]])},
        "embed": {
            "shared": [torch.tensor([9.0])],
            "aligned": [torch.tensor([1.0]), torch.tensor([2.0])],
            "misaligned": [torch.tensor([1.0]), torch.tensor([2.0])],
        },
    }
    p1 = slice_inter_stage_payload(raw, req_idx=1, tok_start=1, tok_end=3)
    assert torch.equal(p1["codes"]["audio"], torch.tensor([[3, 4], [5, 6]]))
    assert torch.equal(p1["embed"]["shared"], torch.tensor([9.0]))
    assert torch.equal(p1["embed"]["aligned"], torch.tensor([2.0]))

    p_misaligned = slice_inter_stage_payload(raw, req_idx=2, tok_start=0, tok_end=1)
    assert "misaligned" not in p_misaligned["embed"]
    assert torch.equal(p_misaligned["embed"]["shared"], torch.tensor([9.0]))

    with pytest.raises(ValueError, match="smaller than slice end"):
        slice_inter_stage_payload(raw, req_idx=0, tok_start=0, tok_end=4)

    merged = merge_chunk_payload(
        {"codes": {"audio": torch.tensor([[1, 2]])}},
        {"codes": {"audio": torch.tensor([[3, 4]])}},
    )
    assert torch.equal(merged["codes"]["audio"], torch.tensor([[1, 2], [3, 4]]))

    base = _make_base_output(["r0"], [[5]])
    base.omni_connector_output = OmniConnectorOutput(chunk_ready_req_ids={"r0"})  # type: ignore[attr-defined]
    promoted = to_omni_model_runner_output(base)
    assert isinstance(promoted, OmniModelRunnerOutput)
    assert promoted.req_ids == ["r0"]
    assert promoted.omni_connector_output is base.omni_connector_output  # type: ignore[attr-defined]
    assert to_omni_model_runner_output(promoted) is promoted


def test_stage_chunk_outputs_flushes_all_ranks_and_copies_only_transfer_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu.worker import inter_stage_payload as payload_mod

    synced: list[list[Any]] = []
    copy_calls: list[bool] = []
    event_ops: list[str] = []

    class _FakeTPUTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor) -> "_FakeTPUTensor":
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def device(self) -> Any:  # type: ignore[override]
            return SimpleNamespace(type="tpu")

        def detach(self) -> "_FakeTPUTensor":
            return self

        def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
            copy_calls.append(bool(kwargs.get("non_blocking", False)))
            return torch.as_tensor(self.as_subclass(torch.Tensor).clone())

    class _FakeEvent:
        def record(self) -> None:
            event_ops.append("record")

        def synchronize(self) -> None:
            event_ops.append("synchronize")

    monkeypatch.setattr(
        payload_mod,
        "synchronize_tensors",
        lambda tensors, *, wait=True: synced.append((list(tensors), wait)),
    )
    monkeypatch.setattr(torch, "tpu", SimpleNamespace(Event=_FakeEvent), raising=False)

    span = payload_mod.ChunkReqSpan("r0", 0, 0, 2)
    tpu_hidden = _FakeTPUTensor(torch.arange(16.0).reshape(4, 4))
    tpu_embed = _FakeTPUTensor(torch.ones(1, 4))
    chunks = [
        (
            [span],
            {
                "hidden_states": {"layers": {0: tpu_hidden}},
                "embed": {"tts_bos": [tpu_embed]},
            },
        )
    ]

    # Non-transfer TP rank: flushes collectives in lockstep, skips D2H copy.
    staged_peer = payload_mod.stage_chunk_outputs_d2h(chunks, needs_d2h=False)
    assert staged_peer is None
    assert len(synced) == 1
    assert synced[0][1] is False
    assert len(synced[0][0]) == 2
    assert copy_calls == []
    assert event_ops == []

    # Driver / transfer TP rank: flushes, enqueues non_blocking D2H, records event.
    staged_driver = payload_mod.stage_chunk_outputs_d2h(chunks, needs_d2h=True)
    assert staged_driver is not None
    assert len(synced) == 2
    assert copy_calls == [True, True]
    assert event_ops == ["record"]

    # Background thread wait() only synchronizes the event and releases device refs.
    cpu_chunks = staged_driver.wait()
    assert event_ops == ["record", "synchronize"]
    assert staged_driver._device_refs is None
    sliced = slice_inter_stage_payload(
        cpu_chunks[0][1], req_idx=0, tok_start=0, tok_end=2
    )
    assert sliced["hidden_states"]["layers"][0].device.type == "cpu"
    assert torch.equal(
        sliced["hidden_states"]["layers"][0], torch.arange(8.0).reshape(2, 4)
    )
    # Cloned slice owns its own narrow storage (does not retain 4-row staging buffer).
    assert sliced["hidden_states"]["layers"][0].untyped_storage().nbytes() == 8 * 4


class _DummyTalkerStage:
    has_preprocess = True
    has_postprocess = True
    gpu_resident_buffer_keys = {("hidden_states", "last"), ("codes", "audio")}

    def __init__(
        self,
        *,
        out: Any | None = None,
        truncate_output: bool = True,
        num_code_groups: int = 16,
    ) -> None:
        self._out = out if out is not None else torch.full((16, 8), 9.0)
        self._truncate_output = truncate_output
        self.talker = SimpleNamespace(num_code_groups=num_code_groups)
        self.preprocess_calls: list[dict[str, Any]] = []
        self.mtp_calls: list[tuple[torch.dtype, torch.dtype]] = []
        self.postprocess_spans: list[int] = []
        self.make_kwargs: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        return self._out

    def preprocess(
        self, input_ids: Any, input_embeds: Any = None, **req_info: Any
    ) -> tuple[Any, torch.Tensor, dict[str, Any]]:
        self.preprocess_calls.append(dict(req_info))
        n = input_ids.shape[0]
        if req_info["_omni_is_prefill"]:
            return (
                input_ids,
                torch.full((n, 8), 4.0),
                {"codes": {"audio": torch.zeros((n, 16), dtype=torch.long)}},
            )
        return (
            input_ids,
            torch.ones((n, 8), dtype=torch.bfloat16),
            {
                "mtp_inputs": (
                    torch.full((n, 8), 2.0, dtype=torch.float32),
                    torch.full((n, 8), 3.0, dtype=torch.float32),
                )
            },
        )

    def talker_mtp(
        self,
        input_ids: Any,
        input_embeds: torch.Tensor,
        last_hidden: torch.Tensor,
        text_step: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.mtp_calls.append((last_hidden.dtype, text_step.dtype))
        return (
            input_embeds + last_hidden + text_step,
            torch.arange(16, dtype=torch.long).unsqueeze(0),
        )

    def postprocess(self, hidden_states: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        self.postprocess_spans.append(hidden_states.shape[0])
        return {"hidden_states": {"last": hidden_states[-1].detach()}}

    def make_omni_output(
        self, model_outputs: torch.Tensor, **kwargs: Any
    ) -> OmniOutput:
        self.make_kwargs.append(kwargs)
        bufs = kwargs["model_intermediate_buffer"]
        audio_codes = torch.cat([b["codes"]["audio"] for b in bufs], dim=0)
        text_hidden = (
            model_outputs[: audio_codes.shape[0]]
            if self._truncate_output
            else model_outputs * 2.0
        )
        return OmniOutput(
            text_hidden_states=text_hidden,
            multimodal_outputs={"codes": {"audio": audio_codes}},
        )


@pytest.mark.parametrize(
    ("num_computed", "prompt_len", "n_tok", "expect_prefill"),
    [
        (0, 6, 6, True),
        (2, 6, 4, True),
        (6, 6, 1, False),
    ],
    ids=["full_prefill", "chunked_prefill", "decode"],
)
def test_talker_get_model_inputs_prefill_chunked_and_decode(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    num_computed: int,
    prompt_len: int,
    n_tok: int,
    expect_prefill: bool,
) -> None:
    """Verify prompt_embeds-only prompt_len, transient key hygiene, and mtp_inputs."""
    runner = tpu_ar_model_runner
    runner.supports_mm_inputs = False
    # No prompt_token_ids attribute on req_state (prompt_embeds-only request).
    runner.requests = {"req-0": SimpleNamespace()}
    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["req-0"],
        num_computed_tokens_cpu=[num_computed],
        num_prompt_tokens=[prompt_len],
    )
    runner.query_start_loc_np = [0, n_tok]
    runner._omni_chunk_req_slice = (0, 1)
    model = _DummyTalkerStage()
    runner.model = model

    monkeypatch.setattr(
        OmniTPUModelRunner,
        "_get_model_inputs",
        lambda self, ids, mm: (ids, None),
    )
    out_ids, out_embeds = runner._get_model_inputs(
        torch.arange(n_tok, dtype=torch.long), None
    )
    assert out_ids is None
    assert out_embeds is not None
    assert model.preprocess_calls == [
        {
            "_omni_prompt_len": prompt_len,
            "_omni_num_computed_tokens": num_computed,
            "_omni_is_prefill": expect_prefill,
        }
    ]
    buf = runner.model_intermediate_buffer["req-0"]
    # Transient _omni_* metadata and mtp_inputs must not leak into persistent buffers.
    assert not any(k.startswith("_omni_") for k in buf)
    assert "mtp_inputs" not in buf
    if expect_prefill:
        assert model.mtp_calls == []
        assert torch.equal(out_embeds, torch.full((n_tok, 8), 4.0))
    else:
        assert model.mtp_calls == [(torch.bfloat16, torch.bfloat16)]
        assert torch.equal(out_embeds, torch.full((1, 8), 6.0, dtype=torch.bfloat16))
        assert torch.equal(
            buf["codes"]["audio"], torch.arange(16, dtype=torch.long).unsqueeze(0)
        )


def test_talker_get_model_inputs_skips_clone_for_fresh_embed_input_ids(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    runner = tpu_ar_model_runner
    runner.supports_mm_inputs = False
    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["req-0"],
        num_computed_tokens_cpu=[0],
        num_prompt_tokens=[2],
    )
    runner.query_start_loc_np = [0, 2]
    runner._omni_chunk_req_slice = (0, 1)
    fresh = torch.zeros((2, 8))
    model = _DummyTalkerStage()
    model.embed_input_ids = lambda ids: fresh  # type: ignore[attr-defined]
    runner.model = model
    monkeypatch.setattr(
        OmniTPUModelRunner,
        "_get_model_inputs",
        lambda self, ids, mm: (ids, None),
    )
    _, out_embeds = runner._get_model_inputs(torch.tensor([1, 2]), None)
    assert out_embeds is fresh


def test_talker_skips_warmup_and_empty_spans_and_zero_fills_mixed_batch(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    runner = tpu_ar_model_runner
    runner.supports_mm_inputs = False
    runner.input_batch = SimpleNamespace(
        num_reqs=3,
        req_ids=["_warmup_0", "req-empty", "req-real"],
        num_computed_tokens_cpu=[0, 0, 4],
        num_prompt_tokens=[2, 0, 4],
    )
    runner.query_start_loc_np = [0, 2, 2, 3]
    runner._omni_chunk_req_slice = (0, 3)
    model = _DummyTalkerStage()
    runner.model = model
    monkeypatch.setattr(
        OmniTPUModelRunner,
        "_get_model_inputs",
        lambda self, ids, mm: (ids, None),
    )
    _, out_embeds = runner._get_model_inputs(torch.arange(3, dtype=torch.long), None)
    assert len(model.preprocess_calls) == 1

    fwd_out, fwd_aux = runner.forward_model(None, torch.arange(16), out_embeds)
    assert fwd_aux is None
    assert fwd_out.shape == (16, 8)
    assert model.postprocess_spans == [1]
    assert len(model.make_kwargs) == 1
    assert model.make_kwargs[0]["request_token_spans"] == [(0, 2), (2, 2), (2, 3)]
    warmup_codes = model.make_kwargs[0]["model_intermediate_buffer"][0]["codes"][
        "audio"
    ]
    assert warmup_codes.device.type == "cpu"
    assert torch.equal(warmup_codes, torch.zeros((2, 16), dtype=torch.long))

    inner_out = _make_base_output(["_warmup_0", "req-empty", "req-real"])
    monkeypatch.setattr(
        OmniTPUModelRunner,
        "sample_tokens",
        lambda self, grammar_output=None: _make_async_output(inner_out),
    )
    wrapped = runner.sample_tokens()
    assert getattr(inner_out, "inter_stage_outputs", None) is None
    wrapped.get_output()
    assert torch.equal(
        inner_out.inter_stage_outputs[2]["codes"]["audio"],  # type: ignore[attr-defined]
        torch.arange(16, dtype=torch.long).unsqueeze(0),
    )


@pytest.mark.parametrize(
    ("raw_out", "expected"),
    [
        ((torch.ones(2, 4), torch.zeros(2, 4)), torch.ones(2, 4)),
        ([torch.full((2, 4), 3.0), torch.zeros(2, 4)], torch.full((2, 4), 3.0)),
    ],
    ids=["tuple_out", "list_out"],
)
def test_talker_dummy_run_and_pure_warmup_skip_make_omni_output(
    tpu_ar_model_runner: TPUARModelRunner,
    raw_out: Any,
    expected: torch.Tensor,
) -> None:
    runner = tpu_ar_model_runner
    model = _DummyTalkerStage(out=raw_out)
    runner.model = model
    runner._omni_chunk_req_slice = None
    out, aux = runner.forward_model(torch.tensor([0, 1]), torch.arange(2))
    assert aux is None
    assert torch.equal(out, expected)
    assert model.make_kwargs == []
    assert runner._omni_chunk_outputs == []

    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["_warmup_0"],
        num_computed_tokens_cpu=[0],
        num_prompt_tokens=[2],
    )
    runner.query_start_loc_np = [0, 2]
    runner._omni_chunk_req_slice = (0, 1)
    out_w, aux_w = runner.forward_model(torch.tensor([0, 1]), torch.arange(2))
    assert aux_w is None
    assert torch.equal(out_w, expected)
    assert model.make_kwargs == []
    assert runner._omni_chunk_outputs == []


def test_talker_forward_model_preserves_non_truncated_text_hidden(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    runner = tpu_ar_model_runner
    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["req-0"],
        num_computed_tokens_cpu=[0],
        num_prompt_tokens=[2],
    )
    runner.query_start_loc_np = [0, 2]
    runner._omni_chunk_req_slice = (0, 1)
    runner.model_intermediate_buffer["req-0"] = {
        "codes": {"audio": torch.zeros((2, 16), dtype=torch.long)}
    }
    raw = torch.full((2, 8), 5.0)
    runner.model = _DummyTalkerStage(out=raw, truncate_output=False)
    out, aux = runner.forward_model(torch.tensor([0, 1]), torch.arange(2))
    assert aux is None
    assert torch.equal(out, raw * 2.0)
