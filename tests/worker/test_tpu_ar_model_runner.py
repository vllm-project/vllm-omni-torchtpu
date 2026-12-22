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
from types import SimpleNamespace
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

from vllm_omni_torchtpu.worker.tpu_ar_model_runner import (
    TPUARModelRunner,
    _OmniAsyncTPUModelRunnerOutput,
)


def _stage_config(**fields: Any) -> OmniModelConfig:
    defaults = dict(
        model_arch_config=SimpleNamespace(
            architectures=["Qwen3OmniMoeForConditionalGeneration"]
        ),
        model_stage="thinker",
        stage_id=0,
        requires_full_payload_input=False,
        custom_process_next_stage_input_func=None,
        stage_connector_config=None,
        multimodal_config=None,
    )
    config = OmniModelConfig.__new__(OmniModelConfig)
    for name, value in {**defaults, **fields}.items():
        object.__setattr__(config, name, value)
    return config


@pytest.fixture(autouse=True)
def _stub_tpu_model_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_init(self: Any, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.speculative_config = vllm_config.speculative_config
        self.enforce_eager = bool(getattr(self.model_config, "enforce_eager", False))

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
    ):
        self.result = result
        self.has_preprocess = has_preprocess
        self.has_postprocess = has_postprocess
        self.wrapped: list[Any] = []
        self.kwargs: dict[str, Any] = {}

    def __call__(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.result

    def make_omni_output(self, model_outputs: Any, **kwargs: Any) -> OmniOutput:
        self.wrapped.append(model_outputs)
        hidden = model_outputs[0] if isinstance(model_outputs, tuple) else model_outputs
        return OmniOutput(text_hidden_states=hidden, multimodal_outputs={"embed": {}})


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
                custom_process_next_stage_input_func="pkg.mod.thinker2talker",
                use_v2_model_runner=False,
                supports_native_mrv2_data_plane=False,
            ),
            None,
            "native MRv2",
        ),
        (
            _stage_config(),
            SimpleNamespace(method="eagle3"),
            "speculative_config",
        ),
    ],
    ids=["connectors_without_native_mrv2", "speculative_config"],
)
def test_tpu_ar_model_runner_init_rejects_unsupported_config(
    monkeypatch: pytest.MonkeyPatch,
    model_config: Any,
    speculative_config: Any,
    match: str,
) -> None:
    called_super = False

    def _fail_if_super_called(self: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal called_super
        called_super = True

    monkeypatch.setattr(TPUModelRunner, "__init__", _fail_if_super_called)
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
    assert called_super is False


@pytest.mark.parametrize(
    ("has_preprocess", "has_postprocess", "eager_frames_active", "error_match"),
    [
        (False, False, False, None),
        (True, False, False, None),
        (False, True, False, None),
        (True, True, False, None),
        (True, True, True, "eager_frames_active"),
    ],
    ids=[
        "thinker",
        "preprocess_only",
        "postprocess_only",
        "talker_both",
        "eager_stream_decode_rejected",
    ],
)
def test_load_model_checks_per_step_hook_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    has_preprocess: bool,
    has_postprocess: bool,
    eager_frames_active: bool,
    error_match: str | None,
) -> None:
    model = _StageModel(
        torch.zeros(1, 4),
        has_preprocess=has_preprocess,
        has_postprocess=has_postprocess,
    )
    model.eager_frames_active = eager_frames_active  # type: ignore[attr-defined]
    monkeypatch.setattr(
        TPUModelRunner,
        "load_model",
        lambda self: setattr(self, "model", model),
    )
    if error_match is None:
        tpu_ar_model_runner.load_model()
        assert tpu_ar_model_runner.get_model() is model
    else:
        with pytest.raises(NotImplementedError, match=error_match):
            tpu_ar_model_runner.load_model()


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
        pytest.param(2048, 8192, False, True, False, None, id="skip_non_mm_talker"),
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
                output.sampled_token_ids_materialized,
            )
        )
        output.inter_stage_outputs = None

    def get_omni_connector_output(self) -> OmniConnectorOutput:
        return self.connector_output

    def attach_omni_connector_output(
        self, output: ModelRunnerOutput
    ) -> ModelRunnerOutput:
        out = ModelRunnerOutput(
            req_ids=list(output.req_ids),
            sampled_token_ids=list(output.sampled_token_ids),
        )
        out.omni_connector_output = self.connector_output  # type: ignore[attr-defined]
        return out


class _FakeAdapter:
    def __init__(self, *, transfer_rank: bool = True) -> None:
        self.data_plane = _FakeDataPlane(transfer_rank=transfer_rank)
        self.req_additional_info: dict[str, dict[str, Any]] = {}
        self.events: list[tuple[Any, ...]] = []

    def begin_step(self, scheduler_output: Any) -> None:
        self.events.append(("begin_step", scheduler_output))

    def build_idle_output(
        self, scheduler_output: Any, base_output: ModelRunnerOutput | None = None
    ) -> ModelRunnerOutput:
        self.events.append(("build_idle_output", scheduler_output))
        return self.data_plane.attach_omni_connector_output(
            base_output if base_output is not None else EMPTY_MODEL_RUNNER_OUTPUT
        )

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

    def release_shm_resources(self, request_ids: list[str]) -> int:
        self.events.append(("release_shm", list(request_ids)))
        return len(request_ids)

    def shutdown(self) -> None:
        self.events.append(("shutdown",))


def test_init_creates_omni_data_plane_adapter_for_native_mrv2_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[tuple[Any, Any]] = []

    def _fake_adapter_cls(vllm_config: Any, model_config: Any) -> _FakeAdapter:
        created.append((vllm_config, model_config))
        return _FakeAdapter()

    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_model_runner.OmniDataPlaneAdapter",
        _fake_adapter_cls,
    )
    cfg = _stage_config(
        custom_process_next_stage_input_func="pkg.mod.thinker2talker",
        use_v2_model_runner=True,
        supports_native_mrv2_data_plane=True,
    )
    vllm_config = SimpleNamespace(model_config=cfg, speculative_config=None)
    runner = TPUARModelRunner(vllm_config, torch.device("cpu"))
    assert runner._omni_data_plane_adapter is not None
    assert runner._omni_data_plane is runner._omni_data_plane_adapter.data_plane
    assert created == [(vllm_config, cfg)]


def test_idle_step_pumps_adapter_and_promotes_to_omni_output(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    adapter = _FakeAdapter()
    tpu_ar_model_runner._omni_data_plane_adapter = adapter  # type: ignore[assignment]
    sched_out = SimpleNamespace(finished_req_ids=set(), scheduled_new_reqs=[])
    monkeypatch.setattr(
        TPUModelRunner,
        "execute_model",
        lambda self, *args, **kwargs: EMPTY_MODEL_RUNNER_OUTPUT,
    )

    out = tpu_ar_model_runner.execute_model(sched_out)
    assert isinstance(out, OmniModelRunnerOutput)
    assert out is not EMPTY_MODEL_RUNNER_OUTPUT
    assert out.omni_connector_output is adapter.data_plane.connector_output
    assert getattr(EMPTY_MODEL_RUNNER_OUTPUT, "omni_connector_output", None) is None
    assert adapter.events == [
        ("begin_step", sched_out),
        ("build_idle_output", sched_out),
    ]


def test_sync_step_publishes_via_adapter_and_splits_client_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    adapter = _FakeAdapter()
    tpu_ar_model_runner._omni_data_plane_adapter = adapter  # type: ignore[assignment]
    tpu_ar_model_runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["r1"],
        num_computed_tokens_cpu=np.array([0], dtype=np.int32),
    )
    tpu_ar_model_runner.query_start_loc_np = np.array([0, 2], dtype=np.int32)
    tpu_ar_model_runner._omni_chunk_req_slice = (0, 1)

    class _MixedStageModel:
        def __call__(self, **kwargs: Any) -> torch.Tensor:
            return torch.zeros(4, 8)

        def make_omni_output(self, hidden: torch.Tensor) -> OmniOutput:
            return OmniOutput(
                text_hidden_states=hidden,
                multimodal_outputs={
                    "codes": {"audio": torch.arange(8).reshape(2, 4)},
                    "audio": [torch.ones(16)],
                    "sr": 24000,
                },
            )

    tpu_ar_model_runner.model = _MixedStageModel()
    tpu_ar_model_runner.forward_model(torch.zeros(4, dtype=torch.long), torch.arange(4))

    base_out = ModelRunnerOutput(
        req_ids=["r1"],
        sampled_token_ids=[[7]],
    )
    sched_out = SimpleNamespace(finished_req_ids=set(), scheduled_new_reqs=[])
    monkeypatch.setattr(TPUModelRunner, "execute_model", lambda self, *a, **kw: None)
    monkeypatch.setattr(
        TPUModelRunner, "sample_tokens", lambda self, *a, **kw: base_out
    )

    # execute_model returning None must preserve staged chunk outputs for sample_tokens.
    tpu_ar_model_runner._begin_omni_data_plane_step(sched_out)
    assert tpu_ar_model_runner._with_omni_connector_output(None) is None
    result = tpu_ar_model_runner.sample_tokens()

    assert isinstance(result, OmniModelRunnerOutput)
    assert result.omni_connector_output is adapter.data_plane.connector_output
    assert result.inter_stage_outputs is None
    assert result.multimodal_outputs is not None
    assert set(result.multimodal_outputs[0].keys()) == {"audio", "sr"}
    # full_payload_token_ranges present -> routed via data_plane.publish_output
    assert len(adapter.data_plane.events) == 2
    assert adapter.data_plane.events[0] == ("reserve", ["r1"])
    pub = adapter.data_plane.events[1]
    assert pub[0] == "publish_output"
    assert pub[1] == ["r1"]
    assert pub[2] == [[7]]
    assert set(pub[3][0].keys()) == {"codes.audio"}
    assert pub[4] == {"r1": (0, 2)}
    assert pub[5] is True


def test_sync_step_without_token_ranges_calls_adapter_publish_step_outputs(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    adapter = _FakeAdapter()
    tpu_ar_model_runner._omni_data_plane_adapter = adapter  # type: ignore[assignment]
    base_out = ModelRunnerOutput(
        req_ids=["r1"],
        sampled_token_ids=[[5]],
    )
    result = tpu_ar_model_runner._with_omni_connector_output(base_out)
    assert isinstance(result, OmniModelRunnerOutput)
    assert result.omni_connector_output is adapter.data_plane.connector_output
    assert adapter.events == [("publish_step_outputs", ["r1"], [[5]], None)]


def test_async_step_reserves_before_returning_and_publishes_on_get_output(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    adapter = _FakeAdapter()
    tpu_ar_model_runner._omni_data_plane_adapter = adapter  # type: ignore[assignment]
    tpu_ar_model_runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["r1"],
        num_computed_tokens_cpu=np.array([3], dtype=np.int32),
    )
    tpu_ar_model_runner.query_start_loc_np = np.array([0, 1], dtype=np.int32)
    tpu_ar_model_runner._omni_chunk_req_slice = (0, 1)

    class _ThinkerModel:
        def __call__(self, **kwargs: Any) -> torch.Tensor:
            return torch.zeros(4, 8)

        def make_omni_output(self, hidden: torch.Tensor) -> OmniOutput:
            return OmniOutput(
                text_hidden_states=hidden,
                multimodal_outputs={
                    "hidden_states": {"layers": {24: torch.ones(4, 8)}}
                },
            )

    tpu_ar_model_runner.model = _ThinkerModel()
    tpu_ar_model_runner.forward_model(torch.zeros(4, dtype=torch.long), torch.arange(4))

    pending_out = ModelRunnerOutput(
        req_ids=["r1"],
        sampled_token_ids=[],
    )
    materialized_out = ModelRunnerOutput(
        req_ids=["r1"],
        sampled_token_ids=[[99]],
    )
    async_out = AsyncTPUModelRunnerOutput.__new__(AsyncTPUModelRunnerOutput)
    async_out._model_runner_output = pending_out
    async_out.get_output = lambda: materialized_out  # type: ignore[method-assign]

    wrapped = tpu_ar_model_runner._with_omni_connector_output(async_out)
    assert isinstance(wrapped, _OmniAsyncTPUModelRunnerOutput)
    # Main thread reserved output BEFORE get_output() ran, without publishing yet.
    assert adapter.data_plane.events == [("reserve", ["r1"])]

    final = wrapped.get_output()
    assert isinstance(final, OmniModelRunnerOutput)
    assert final.sampled_token_ids == [[99]]
    assert final.omni_connector_output is adapter.data_plane.connector_output
    assert len(adapter.data_plane.events) == 2
    pub = adapter.data_plane.events[1]
    assert pub[0] == "publish_output"
    assert pub[1] == ["r1"]
    assert pub[2] == [[99]]
    assert pub[3][0]["hidden_states.layer_24"].shape == (1, 8)
    assert pub[4] == {"r1": (3, 4)}
    assert pub[5] is True


def test_release_shm_resources_and_shutdown_delegate_to_adapter(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    adapter = _FakeAdapter()
    tpu_ar_model_runner._omni_data_plane_adapter = adapter  # type: ignore[assignment]
    assert tpu_ar_model_runner.release_omni_shm_resources(["r1", "r2"]) == 2
    tpu_ar_model_runner.shutdown()
    assert tpu_ar_model_runner._omni_data_plane_adapter is None
    assert tpu_ar_model_runner._omni_data_plane is None
    assert tpu_ar_model_runner.release_omni_shm_resources(["r3"]) == 0
    assert adapter.events == [("release_shm", ["r1", "r2"]), ("shutdown",)]


def test_single_stage_skips_inter_stage_only_capture_and_non_driver_d2h(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    assert tpu_ar_model_runner._omni_data_plane_adapter is None
    assert tpu_ar_model_runner._omni_data_plane is None
    tpu_ar_model_runner.is_driver_worker = False
    assert tpu_ar_model_runner._is_omni_data_transfer_rank() is False
    tpu_ar_model_runner.is_driver_worker = True
    assert tpu_ar_model_runner._is_omni_data_transfer_rank() is True

    tpu_ar_model_runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["r1"],
        num_computed_tokens_cpu=np.array([0], dtype=np.int32),
    )
    tpu_ar_model_runner.query_start_loc_np = np.array([0, 2], dtype=np.int32)
    tpu_ar_model_runner._omni_chunk_req_slice = (0, 1)
    tpu_ar_model_runner.model = _StageModel(torch.zeros(4, 8))

    tpu_ar_model_runner.forward_model(torch.zeros(4, dtype=torch.long), torch.arange(4))
    assert tpu_ar_model_runner._omni_chunk_outputs == []


def test_talker_step_wires_hooks_embedding_injection_and_codec_publish(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    adapter = _FakeAdapter()
    adapter.req_additional_info["r1"] = {"meta": {"speaker": "vivian"}}
    adapter.pop_received_payload = lambda rid: None  # type: ignore[attr-defined]
    tpu_ar_model_runner._omni_data_plane_adapter = adapter  # type: ignore[assignment]
    tpu_ar_model_runner.requests = {
        "r1": SimpleNamespace(additional_information_cpu=None)
    }

    class _FakeTalker:
        has_preprocess = True
        has_postprocess = True
        has_talker_mtp = True
        talker_config = SimpleNamespace(num_code_groups=16)

        def __init__(self) -> None:
            self.forward_calls: list[tuple[Any, Any]] = []

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            return torch.ones((input_ids.shape[0], 4), dtype=torch.float32)

        def preprocess(
            self,
            input_ids: torch.Tensor,
            input_embeds: torch.Tensor | None,
            **info: Any,
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
            if info["_omni_is_prefill"]:
                return (
                    input_ids,
                    torch.full((input_ids.shape[0], 4), 2.0),
                    {
                        "codes": {
                            "audio": torch.zeros(
                                (input_ids.shape[0], 16), dtype=torch.long
                            )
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
            return (
                input_embeds + last_hidden + text_step,
                torch.full((1, 16), 9, dtype=torch.long),
            )

        def __call__(
            self,
            input_ids: torch.Tensor | None = None,
            positions: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            self.forward_calls.append((input_ids, inputs_embeds))
            return torch.full((4, 4), 5.0)

        def postprocess(
            self, hidden_states: torch.Tensor, **kwargs: Any
        ) -> dict[str, Any]:
            return {"hidden_states": {"last": hidden_states[-1:].detach()}}

        def make_omni_output(
            self,
            hidden: torch.Tensor,
            *,
            model_intermediate_buffer: list[dict[str, Any]],
            request_token_spans: list[tuple[int, int]],
        ) -> OmniOutput:
            codes = torch.cat(
                [buf["codes"]["audio"] for buf in model_intermediate_buffer], dim=0
            )
            # Simulate Talker slicing text_hidden_states to unpadded span length.
            return OmniOutput(
                text_hidden_states=hidden[: codes.shape[0]],
                multimodal_outputs={"codes": {"audio": codes}},
            )

    talker = _FakeTalker()
    tpu_ar_model_runner.model = talker

    monkeypatch.setattr(TPUModelRunner, "_update_states", lambda self, s: True)
    monkeypatch.setattr(
        TPUModelRunner, "_get_model_inputs", lambda self, ids, mm: (ids, None)
    )

    # _dummy_run with supports_mm_inputs=False passes input_ids without chunk_spans;
    # forward_model must convert dummy input_ids to inputs_embeds to match serving.
    tpu_ar_model_runner._omni_chunk_req_slice = None
    dummy_hidden, _ = tpu_ar_model_runner.forward_model(
        torch.zeros(4, dtype=torch.long), torch.arange(4)
    )
    assert dummy_hidden.shape == (4, 4)
    assert talker.forward_calls[-1][0] is None
    assert talker.forward_calls[-1][1] is not None

    # Step 0 (prefill) + Step 1 (decode)
    sched0 = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[SimpleNamespace(req_id="r1")],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"r1": 2},
    )
    tpu_ar_model_runner._update_states(sched0)
    tpu_ar_model_runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["r1"],
        num_computed_tokens_cpu=np.array([0], dtype=np.int32),
        num_prompt_tokens=np.array([2], dtype=np.int32),
    )
    tpu_ar_model_runner.query_start_loc_np = np.array([0, 2], dtype=np.int32)
    tpu_ar_model_runner._omni_chunk_req_slice = (0, 1)

    in_ids, in_embeds = tpu_ar_model_runner._get_model_inputs(
        torch.zeros(4, dtype=torch.long), None
    )
    assert in_ids is None
    assert in_embeds is not None
    assert torch.all(in_embeds[:2] == 2.0)

    # Keep padded hidden tensor (4 rows) even when make_omni_output slices to 2.
    prefill_hidden, _ = tpu_ar_model_runner.forward_model(
        in_ids, torch.arange(4), inputs_embeds=in_embeds
    )
    assert prefill_hidden.shape == (4, 4)

    # Decode step: talker_mtp produces codec frame of 9s and publishes via adapter.
    tpu_ar_model_runner._omni_chunk_outputs.clear()
    tpu_ar_model_runner._omni_step_token_ranges.clear()
    tpu_ar_model_runner.input_batch.num_computed_tokens_cpu = np.array(
        [2], dtype=np.int32
    )
    tpu_ar_model_runner.query_start_loc_np = np.array([0, 1], dtype=np.int32)
    tpu_ar_model_runner._omni_chunk_req_slice = (0, 1)
    dec_ids, dec_embeds = tpu_ar_model_runner._get_model_inputs(
        torch.tensor([12, 0, 0, 0], dtype=torch.long), None
    )
    assert dec_ids is None
    assert dec_embeds is not None
    assert torch.allclose(dec_embeds[0], torch.full((4,), 9.0))
    tpu_ar_model_runner.forward_model(
        dec_ids, torch.arange(4), inputs_embeds=dec_embeds
    )

    step_out = ModelRunnerOutput(
        req_ids=["r1"],
        sampled_token_ids=[[12]],
    )
    final = tpu_ar_model_runner._with_omni_connector_output(step_out)
    assert isinstance(final, OmniModelRunnerOutput)
    pub = adapter.data_plane.events[-1]
    assert pub[0] == "publish_output"
    assert torch.all(pub[3][0]["codes.audio"] == 9)
    assert pub[4] == {"r1": (2, 3)}


def test_init_mrope_positions_falls_back_when_model_lacks_supports_mrope(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    tpu_ar_model_runner.model = SimpleNamespace()
    req_state = SimpleNamespace(
        prompt_token_ids=[10, 11, 12, 13],
        prompt_embeds=None,
        mrope_positions=None,
        mrope_position_delta=None,
    )
    tpu_ar_model_runner._init_mrope_positions(req_state)
    expected = torch.arange(4, dtype=torch.int64).unsqueeze(0).expand(3, 4)
    assert torch.equal(req_state.mrope_positions, expected)
    assert req_state.mrope_position_delta == 0

    delegated: list[Any] = []
    monkeypatch.setattr(
        "vllm.model_executor.models.interfaces.supports_mrope", lambda _m: True
    )
    monkeypatch.setattr(
        TPUModelRunner,
        "_init_mrope_positions",
        lambda self, state: delegated.append(state),
    )
    tpu_ar_model_runner._init_mrope_positions(req_state)
    assert delegated == [req_state]
