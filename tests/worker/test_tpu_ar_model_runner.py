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
from types import MethodType, SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.multimodal.utils import set_mm_embedding_modality
from vllm.sequence import IntermediateTensors
from vllm_omni.config import OmniModelConfig
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    OmniKVTransferManager,
)
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUModelRunnerOutput

from tests.omni_test_utils import build_qwen3_omni_thinker_stub
from vllm_omni_torchtpu.worker.inter_stage_payload import (
    decode_additional_info,
    merge_chunk_payload,
    slice_inter_stage_payload,
)
from vllm_omni_torchtpu.worker.tpu_ar_model_runner import (
    TPUARModelRunner,
    _slice_mm_embeds_by_row_indices,
)
from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner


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
        self.supports_mm_inputs = True
        self.requests = {}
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


def _async_output(inner: Any) -> AsyncTPUModelRunnerOutput:
    out = AsyncTPUModelRunnerOutput.__new__(AsyncTPUModelRunnerOutput)
    out._model_runner_output = inner
    out.get_output = MethodType(lambda self: self._model_runner_output, out)
    out.get_kv_connector_output = MethodType(lambda self: None, out)
    return out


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
        (_stage_config(model_stage="talker", stage_id=1), ("talker", 1)),
        (SimpleNamespace(architectures=[]), (None, None)),
    ],
    indirect=["tpu_ar_model_runner"],
    ids=["thinker_stage_config", "talker_stage_config", "plain_vllm_config"],
)
def test_tpu_ar_model_runner_stage_metadata(
    tpu_ar_model_runner: TPUARModelRunner,
    expected: tuple[str | None, int | None],
) -> None:
    assert (tpu_ar_model_runner.model_stage, tpu_ar_model_runner.stage_id) == expected


def test_tpu_ar_model_runner_init_connectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_kv_mgr = object()
    kv_calls: list[tuple[Any, Any]] = []
    init_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        OmniKVTransferManager,
        "from_vllm_config",
        classmethod(
            lambda cls, vllm_cfg, model_cfg: kv_calls.append((vllm_cfg, model_cfg))
            or fake_kv_mgr
        ),
    )
    monkeypatch.setattr(
        TPUARModelRunner,
        "init_omni_connectors",
        lambda self, **kwargs: init_calls.append(kwargs),
    )

    conn_cfg = _stage_config(
        custom_process_next_stage_input_func="pkg.mod.thinker2talker"
    )
    vllm_cfg = SimpleNamespace(model_config=conn_cfg, speculative_config=None)
    conn_runner = TPUARModelRunner(
        vllm_cfg,
        torch.device("tpu"),
        profiler_rank=0,
        profiler_world_size=1,
    )
    assert kv_calls == [(conn_runner.vllm_config, conn_cfg)]
    assert init_calls == [
        {"model_config": conn_cfg, "kv_transfer_manager": fake_kv_mgr}
    ]


@pytest.mark.parametrize(
    ("model_cfg_fields", "speculative_config", "error_match"),
    [
        (
            {"custom_process_next_stage_input_func": "pkg.mod.thinker2talker"},
            SimpleNamespace(method="eagle3"),
            "speculative_config",
        ),
        (
            {
                "custom_process_next_stage_input_func": "pkg.mod.thinker2talker",
                "async_chunk": True,
            },
            None,
            "async_chunk=True",
        ),
    ],
    ids=["speculative_config", "async_chunk_with_connector"],
)
def test_tpu_ar_model_runner_rejects_unsupported_config_before_init(
    monkeypatch: pytest.MonkeyPatch,
    model_cfg_fields: dict[str, Any],
    speculative_config: Any,
    error_match: str,
) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        TPUModelRunner,
        "__init__",
        lambda self, *args, **kwargs: events.append("super_init"),
    )
    monkeypatch.setattr(
        TPUARModelRunner,
        "init_omni_connectors",
        lambda self, **kwargs: events.append("init_connectors"),
    )
    with pytest.raises(NotImplementedError, match=error_match):
        TPUARModelRunner(
            SimpleNamespace(
                model_config=_stage_config(**model_cfg_fields),
                speculative_config=speculative_config,
            ),
            torch.device("tpu"),
            profiler_rank=0,
            profiler_world_size=1,
        )
    assert events == []


def test_tpu_ar_model_runner_shutdown_closes_connectors(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    events: list[str] = []
    tpu_ar_model_runner._omni_connector_initialized = True
    monkeypatch.setattr(
        tpu_ar_model_runner,
        "shutdown_omni_connectors",
        lambda: events.append("shutdown_connectors"),
    )
    monkeypatch.setattr(
        OmniTPUModelRunner,
        "shutdown",
        lambda self: events.append("super_shutdown"),
    )
    tpu_ar_model_runner.shutdown()
    assert events == ["shutdown_connectors", "super_shutdown"]
    assert tpu_ar_model_runner._omni_connector_initialized is False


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


@pytest.mark.parametrize(
    ("limits", "expect_audio", "expect_vision"),
    [
        pytest.param(None, True, True, id="no_mm_config"),
        pytest.param(
            {"audio": 0, "image": 1, "video": 0}, False, True, id="image_only"
        ),
        pytest.param(
            {"audio": 0, "image": 0, "video": 1}, False, True, id="video_only"
        ),
        pytest.param({"audio": 0, "image": 0, "video": 0}, False, False, id="all_off"),
    ],
)
def test_capture_model_gates_vision_and_audio_precompile_by_limits(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    limits: dict[str, int] | None,
    expect_audio: bool,
    expect_vision: bool,
) -> None:
    events: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        TPUModelRunner,
        "capture_model",
        lambda self: events.append(("super_capture",)),
    )

    def _record_audio(
        _model: Any, budget: int, *, timed: Any = None
    ) -> tuple[int, ...]:
        del timed
        events.append(("audio", budget))
        return ()

    def _record_vision(
        _model: Any, budget: int, *, timed: Any = None
    ) -> tuple[int, ...]:
        del timed
        events.append(("vision", budget))
        return ()

    monkeypatch.setattr(
        "vllm_omni_torchtpu.patches.qwen3omni_thinker."
        "maybe_precompile_qwen3_omni_audio_encoder",
        _record_audio,
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.patches.qwen3omni_thinker."
        "maybe_precompile_qwen3_omni_vision_encoder",
        _record_vision,
    )
    mm_config = (
        SimpleNamespace(get_limit_per_prompt=lambda m: limits[m])
        if limits is not None
        else None
    )
    runner = tpu_ar_model_runner
    runner.enforce_eager = False
    runner._pp_is_first = True
    runner.supports_mm_inputs = True
    runner._precompile_timed = lambda _label: nullcontext()
    runner.model = SimpleNamespace()
    runner.model_config = _stage_config(max_model_len=256, multimodal_config=mm_config)
    runner.mm_budget = None
    runner.scheduler_config = SimpleNamespace(max_num_encoder_input_tokens=4096)

    runner.capture_model()
    expected: list[tuple[Any, ...]] = [("super_capture",)]
    if expect_audio:
        expected.append(("audio", 4096))
    if expect_vision:
        expected.append(("vision", 4096))
    assert events == expected


def test_tpu_ar_model_runner_multi_chunk_inter_stage_outputs_deferred(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    """Multi-chunk step defers D2H slicing until AsyncModelRunnerOutput.get_output."""
    runner = tpu_ar_model_runner
    runner.input_batch = SimpleNamespace(
        num_reqs=2,
        req_ids=["req-decode", "req-prefill"],
        num_computed_tokens_cpu=[3, 0],
    )

    class MultiChunkThinker:
        has_preprocess = False
        has_postprocess = False

        def __init__(self) -> None:
            self.call_idx = 0

        def __call__(self, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
            self.call_idx += 1
            if self.call_idx == 1:
                # Chunk 0: 1 decode token for req-decode (padded to 4)
                hs = torch.full((4, 4), 10.0)
                layer = torch.arange(16, dtype=torch.float32).reshape(4, 4)
                return hs, {"hidden_states": {"layers": {"24": layer}}}
            # Chunk 1: 3 prefill tokens for req-prefill (padded to 4)
            hs = torch.full((4, 4), 20.0)
            layer = torch.arange(100, 116, dtype=torch.float32).reshape(4, 4)
            return hs, {"hidden_states": {"layers": {"24": layer}}}

        def make_omni_output(
            self, model_outputs: tuple[torch.Tensor, dict[str, Any]], **kwargs: Any
        ) -> OmniOutput:
            hs, sidecar = model_outputs
            return OmniOutput(text_hidden_states=hs, multimodal_outputs=sidecar)

    runner.model = MultiChunkThinker()

    # Chunk 0: req-decode [0:1]
    runner._omni_chunk_req_slice = (0, 1)
    runner.query_start_loc_np = [0, 1]
    runner.forward_model(torch.zeros(4, dtype=torch.int32), torch.arange(4))
    assert runner._omni_chunk_req_slice is None

    # Chunk 1: req-prefill [1:2] with 3 tokens
    runner._omni_chunk_req_slice = (1, 2)
    runner.query_start_loc_np = [0, 3]
    runner.forward_model(torch.zeros(4, dtype=torch.int32), torch.arange(4))
    assert runner._omni_chunk_req_slice is None

    # Warmup / _dummy_run with _omni_chunk_req_slice=None must not append outputs
    runner.forward_model(torch.zeros(4, dtype=torch.int32), torch.arange(4))
    assert len(runner._omni_chunk_outputs) == 2

    inner_out = SimpleNamespace(
        req_ids=["req-decode", "req-prefill"],
        sampled_token_ids=[[42], [99]],
        inter_stage_outputs=None,
    )
    monkeypatch.setattr(
        OmniTPUModelRunner,
        "sample_tokens",
        lambda self, grammar_output=None: _async_output(inner_out),
    )
    wrapped = runner.sample_tokens()

    # Deferred: D2H slicing must not run until get_output() is invoked.
    assert inner_out.inter_stage_outputs is None
    assert runner._materialized_output_tokens == {}

    finalized = wrapped.get_output()
    assert finalized is inner_out
    assert runner._materialized_output_tokens == {
        "req-decode": [42],
        "req-prefill": [99],
    }
    assert len(inner_out.inter_stage_outputs) == 2
    assert torch.equal(
        inner_out.inter_stage_outputs[0]["hidden_states"]["layers"]["24"],
        torch.arange(16, dtype=torch.float32).reshape(4, 4)[:1],
    )
    assert torch.equal(
        inner_out.inter_stage_outputs[1]["hidden_states"]["layers"]["24"],
        torch.arange(100, 116, dtype=torch.float32).reshape(4, 4)[:3],
    )


def test_sync_output_accumulates_full_payload_with_token_range(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    runner = tpu_ar_model_runner
    req_state = SimpleNamespace(prompt_token_ids=[1, 2])
    runner.requests = {"req-0": req_state}
    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["req-0"],
        num_computed_tokens_cpu=[5],
    )
    runner._omni_connector_initialized = True
    accumulated: list[tuple[Any, ...]] = []
    attached: list[Any] = []
    monkeypatch.setattr(runner, "_should_accumulate_full_payload_output", lambda: True)
    monkeypatch.setattr(
        runner,
        "accumulate_full_payload_output",
        lambda rid, payload, state, *, token_range=None: accumulated.append(
            (rid, payload, state, token_range)
        ),
    )

    def _record_attach(out: Any) -> Any:
        attached.append(out)
        return out

    monkeypatch.setattr(runner, "attach_omni_connector_output", _record_attach)

    layer = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    runner.model = _StageModel(
        OmniOutput(
            text_hidden_states=layer,
            multimodal_outputs={"hidden_states": {"layers": {"0": layer}}},
        )
    )
    runner._omni_chunk_req_slice = (0, 1)
    runner.query_start_loc_np = [0, 2]
    runner.forward_model(torch.zeros(3, dtype=torch.int32), torch.arange(3))

    sync_out = SimpleNamespace(
        req_ids=["req-0"],
        sampled_token_ids=[[7]],
        inter_stage_outputs=None,
    )
    monkeypatch.setattr(
        OmniTPUModelRunner,
        "sample_tokens",
        lambda self, grammar_output=None: sync_out,
    )
    result = runner.sample_tokens()
    assert result is sync_out
    assert attached == [sync_out]
    assert len(accumulated) == 1
    rid, flat_payload, state, token_range = accumulated[0]
    assert rid == "req-0"
    assert state is req_state
    assert token_range == (5, 7)
    assert torch.equal(flat_payload["hidden_states.layer_0"], layer[:2])


def test_prepare_inputs_records_chunk_req_slice(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    sentinel = (0, 1, 2, 3, 5)
    monkeypatch.setattr(
        OmniTPUModelRunner,
        "_prepare_inputs",
        lambda self, sched, start, dec, win=None: sentinel,
    )
    assert tpu_ar_model_runner._prepare_inputs(SimpleNamespace(), 2, 1) is sentinel
    assert tpu_ar_model_runner._omni_chunk_req_slice == (2, 5)


def test_tpu_ar_model_runner_full_payload_connector_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = TPUARModelRunner(
        SimpleNamespace(
            model_config=_stage_config(
                model_stage="talker", stage_id=1, async_chunk=False
            ),
            speculative_config=None,
        ),
        torch.device("tpu"),
        profiler_rank=0,
        profiler_world_size=1,
    )
    runner._omni_connector_initialized = True
    runner._local_stage_payload_cache = {}
    runner._full_payload_pending_broadcast_req_ids = set()
    runner._pending_full_payload_send = {
        "req-done": ("payload-done",),
        "req-preempted": ("payload-preempted",),
        "req-discarded": ("payload-discarded",),
    }
    runner._materialized_output_tokens = {
        "req-done": [11, 12],
        "req-discarded": [99],
    }
    # req-preempted is intentionally absent from runner.requests (preempted mid-gen).
    runner.requests = {"req-done": SimpleNamespace(prompt_token_ids=[1, 2, 3])}
    registered: list[Any] = []
    recvd: list[Any] = []
    flushed: list[tuple[set[str], Any]] = []
    monkeypatch.setattr(runner, "register_chunk_recv", registered.append)
    monkeypatch.setattr(runner, "recv_full_payload_inputs", recvd.append)
    monkeypatch.setattr(
        runner,
        "flush_full_payload_outputs",
        lambda ids, *, finished_req_output_token_ids=None: flushed.append(
            (ids, finished_req_output_token_ids)
        ),
    )
    monkeypatch.setattr(runner, "attach_omni_connector_output", lambda x: x)

    sched_out = SimpleNamespace(
        pending_input_registrations=["reg-0"],
        finished_req_ids={"req-done", "req-discarded"},
        discarded_req_ids={"req-discarded"},
    )
    monkeypatch.setattr(
        OmniTPUModelRunner, "execute_model", lambda self, s, it=None: None
    )
    assert runner.execute_model(sched_out) is None

    assert registered == ["reg-0"]
    assert recvd == [sched_out]
    assert flushed == [({"req-done"}, {"req-done": [11, 12]})]
    assert "req-preempted" in runner._pending_full_payload_send
    assert "req-discarded" not in runner._pending_full_payload_send
    assert "req-discarded" not in runner._materialized_output_tokens


def test_sync_local_stage_payloads_moves_ready_active_payloads() -> None:
    runner = TPUARModelRunner(
        SimpleNamespace(
            model_config=_stage_config(
                model_stage="talker", stage_id=1, async_chunk=False
            ),
            speculative_config=None,
        ),
        torch.device("tpu"),
        profiler_rank=0,
        profiler_world_size=1,
    )
    runner.model = SimpleNamespace(gpu_resident_buffer_keys=set())
    runner.requests = {"req-ready": SimpleNamespace(), "req-pending": SimpleNamespace()}
    runner._local_stage_payload_cache = {
        "req-ready": {"embed": {"prefill": torch.ones(2, 4)}},
        "req-pending": {"embed": {"prefill": torch.zeros(2, 4)}},
        "req-unknown": {"embed": {"prefill": torch.ones(1, 4)}},
    }
    runner._full_payload_pending_broadcast_req_ids = {"req-pending"}

    runner._sync_local_stage_payloads()

    assert "req-ready" not in runner._local_stage_payload_cache
    assert "req-pending" in runner._local_stage_payload_cache
    assert "req-unknown" in runner._local_stage_payload_cache
    assert torch.equal(
        runner.model_intermediate_buffer["req-ready"]["embed"]["prefill"],
        torch.ones(2, 4),
    )
    assert "req-pending" not in runner.model_intermediate_buffer


def test_replace_intermediate_buffer_preserves_meta_and_rebinds_on_empty(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    req_state = SimpleNamespace()
    tpu_ar_model_runner.requests = {"req-0": req_state}
    tpu_ar_model_runner.model_intermediate_buffer["req-0"] = {
        "embed": {"old": torch.ones(1)},
        "meta": {"speaker": "serena", "global_request_id": "g-1"},
    }

    tpu_ar_model_runner._replace_intermediate_buffer("req-0", {})
    buf = tpu_ar_model_runner.model_intermediate_buffer["req-0"]
    assert "embed" not in buf
    assert buf["meta"] == {"speaker": "serena", "global_request_id": "g-1"}
    assert req_state.additional_information_cpu is buf


def test_store_buffer_value_clones_resident_tensor_list(
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    t0 = torch.tensor([1.0, 2.0])
    t1 = torch.tensor([3.0, 4.0])
    dest: dict[str, Any] = {}
    tpu_ar_model_runner._store_buffer_value(dest, "kv", [t0, t1, "tag"], {"kv"})
    t0.fill_(99.0)
    t1.fill_(88.0)
    assert torch.equal(dest["kv"][0], torch.tensor([1.0, 2.0]))
    assert torch.equal(dest["kv"][1], torch.tensor([3.0, 4.0]))
    assert dest["kv"][2] == "tag"


def test_update_states_manages_intermediate_buffer_and_connector_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    runner = tpu_ar_model_runner
    runner.model = SimpleNamespace(gpu_resident_buffer_keys=set())
    runner._omni_connector_initialized = True
    cleaned: list[str] = []
    monkeypatch.setattr(runner, "cleanup_finished_request", cleaned.append)
    runner.model_intermediate_buffer["req-old"] = {"embed": {"prefill": torch.ones(1)}}
    runner._materialized_output_tokens["req-old"] = [1, 2]
    req_state_new = SimpleNamespace()
    runner.requests = {"req-new": req_state_new, "req-cached": SimpleNamespace()}

    sched_out = SimpleNamespace(
        finished_req_ids={"req-old"},
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-new",
                additional_information={"meta": {"num_processed_tokens": 4}},
                model_intermediate_buffer={"embed": {"prefill": torch.zeros(2, 4)}},
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req-cached"],
            additional_information={"req-cached": {"meta": {"resumable": True}}},
        ),
    )
    monkeypatch.setattr(OmniTPUModelRunner, "_update_states", lambda self, s: True)
    assert runner._update_states(sched_out) is True

    assert "req-old" not in runner.model_intermediate_buffer
    assert "req-old" not in runner._materialized_output_tokens
    assert cleaned == ["req-old"]
    assert runner.model_intermediate_buffer["req-new"]["meta"] == {
        "num_processed_tokens": 4
    }
    assert torch.equal(
        runner.model_intermediate_buffer["req-new"]["embed"]["prefill"],
        torch.zeros(2, 4),
    )
    assert (
        req_state_new.additional_information_cpu
        is runner.model_intermediate_buffer["req-new"]
    )
    assert runner.model_intermediate_buffer["req-cached"]["meta"] == {"resumable": True}


def test_slice_inter_stage_payload_embed_lists_and_codes_validation() -> None:
    shared = torch.tensor([1.0, 2.0])
    first_embed = torch.tensor([10.0])
    second_embed = torch.tensor([20.0])
    raw = {
        "embed": {
            "shared": [shared],
            "per_req": [first_embed, second_embed],
        },
        "codes": {"audio": torch.arange(6).reshape(3, 2)},
    }
    out0 = slice_inter_stage_payload(raw, req_idx=0, tok_start=0, tok_end=1)
    out1 = slice_inter_stage_payload(raw, req_idx=1, tok_start=1, tok_end=3)
    assert torch.equal(out0["embed"]["shared"], shared)
    assert torch.equal(out1["embed"]["shared"], shared)
    assert torch.equal(out0["embed"]["per_req"], first_embed)
    assert torch.equal(out1["embed"]["per_req"], second_embed)
    assert torch.equal(out1["codes"]["audio"], torch.tensor([[2, 3], [4, 5]]))

    # Misaligned non-singleton embed list is dropped without crashing.
    misaligned = slice_inter_stage_payload(
        {"embed": {"bad": [first_embed, second_embed]}},
        req_idx=2,
        tok_start=0,
        tok_end=1,
    )
    assert "bad" not in misaligned["embed"]

    # Undersized codes tensor fails fast instead of leaking full batch.
    with pytest.raises(ValueError, match="smaller than slice end 4"):
        slice_inter_stage_payload(
            {"codes": {"audio": torch.zeros(2, 4)}},
            req_idx=0,
            tok_start=0,
            tok_end=4,
        )


def test_merge_chunk_payload_concatenates_hidden_states_and_codes() -> None:
    first = {
        "hidden_states": {"layers": {"0": torch.ones(2, 4)}},
        "codes": {"audio": torch.tensor([[1, 2]])},
    }
    second = {
        "hidden_states": {"layers": {"0": torch.zeros(3, 4)}},
        "codes": {"audio": torch.tensor([[3, 4], [5, 6]])},
    }
    merged = merge_chunk_payload(first, second)
    assert merged["hidden_states"]["layers"]["0"].shape == (5, 4)
    assert torch.equal(merged["codes"]["audio"], torch.tensor([[1, 2], [3, 4], [5, 6]]))


def test_decode_additional_info_unflattens_dotted_keys() -> None:
    decoded = decode_additional_info({"meta.speaker": "serena", "embed.prefill": [1]})
    assert decoded == {"meta": {"speaker": "serena"}, "embed": {"prefill": [1]}}
    assert decode_additional_info(None) == {}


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

    inner_out = SimpleNamespace(
        req_ids=["_warmup_0", "req-empty", "req-real"], inter_stage_outputs=None
    )
    monkeypatch.setattr(
        OmniTPUModelRunner,
        "sample_tokens",
        lambda self, grammar_output=None: _async_output(inner_out),
    )
    wrapped = runner.sample_tokens()
    assert inner_out.inter_stage_outputs is None
    wrapped.get_output()
    assert torch.equal(
        inner_out.inter_stage_outputs[2]["codes"]["audio"],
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


@pytest.mark.parametrize(
    ("row_indices", "match"),
    [
        pytest.param(torch.zeros((2, 2), dtype=torch.long), "1D", id="non_1d"),
        pytest.param(torch.tensor([0, 2]), "invalid", id="gap"),
        pytest.param(torch.tensor([2, 1]), "invalid", id="descending"),
        pytest.param(torch.tensor([1, 1]), "invalid", id="duplicate"),
        pytest.param(torch.tensor([0, 2, 1, 3]), "contiguous", id="permuted"),
        pytest.param(torch.tensor([-1, 0]), "invalid", id="negative"),
        pytest.param(torch.tensor([5, 6, 7]), "invalid", id="out_of_bounds"),
    ],
)
def test_slice_mm_embeds_by_row_indices_rejects_invalid_indices(
    row_indices: torch.Tensor, match: str
) -> None:
    with pytest.raises(AssertionError, match=match):
        _slice_mm_embeds_by_row_indices(
            [torch.zeros(4, 32), torch.zeros(3, 8)], row_indices
        )


def test_tpu_ar_model_runner_mixed_dim_mm_slicing(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
) -> None:
    """Verify gather + multi-chunk slicing preserves rows, widths, and modalities."""
    vid = set_mm_embedding_modality(torch.arange(4 * 32.0).reshape(4, 32), "video")
    aud = set_mm_embedding_modality(
        torch.arange(1000.0, 1000.0 + 3 * 8).reshape(3, 8), "audio"
    )
    img = set_mm_embedding_modality(
        torch.arange(2000.0, 2000.0 + 2 * 32).reshape(2, 32), "image"
    )
    mask = torch.ones(10, dtype=torch.bool)
    seen_shifts: list[int] = []

    def _fake_gather(_self: Any, _sched: Any, shift: int = 0) -> Any:
        seen_shifts.append(shift)
        return [vid, aud, img], mask

    monkeypatch.setattr(TPUModelRunner, "_gather_mm_embeddings", _fake_gather)
    idx_list, out_mask = tpu_ar_model_runner._gather_mm_embeddings(
        SimpleNamespace(), shift_computed_tokens=3
    )
    assert seen_shifts == [3]
    assert out_mask is mask
    assert len(idx_list) == 1
    assert torch.equal(idx_list[0], torch.arange(9))

    captured_mm: list[Any] = []

    def _fake_get_model_inputs(_self: Any, ids: Any, mm: Any) -> Any:
        captured_mm.append(mm)
        return None, ids

    monkeypatch.setattr(TPUModelRunner, "_get_model_inputs", _fake_get_model_inputs)
    for start, end in ((0, 0), (0, 2), (2, 6), (6, 9)):
        tpu_ar_model_runner._get_model_inputs(
            torch.zeros(10, dtype=torch.long), ([idx_list[0][start:end]], mask)
        )

    assert captured_mm[0] == ([], mask)
    expected_chunks = [
        [(vid[0:2], "video")],
        [(vid[2:4], "video"), (aud[0:2], "audio")],
        [(aud[2:3], "audio"), (img[0:2], "image")],
    ]
    for (embeds, chunk_mask), exp in zip(captured_mm[1:], expected_chunks, strict=True):
        assert chunk_mask is mask
        assert len(embeds) == len(exp)
        for got, (exp_t, exp_mod) in zip(embeds, exp, strict=True):
            assert torch.equal(got, exp_t)
            assert got.modality == exp_mod

    monkeypatch.setattr(
        TPUModelRunner, "_gather_mm_embeddings", lambda self, sched, shift=0: ([], mask)
    )
    assert tpu_ar_model_runner._gather_mm_embeddings(SimpleNamespace()) == ([], mask)
    assert tpu_ar_model_runner._omni_mm_embeds_list is None


@pytest.mark.parametrize(
    ("mm_embed_inputs", "cached"),
    [
        pytest.param(None, None, id="none"),
        pytest.param(
            ([], torch.zeros(4, dtype=torch.bool)), [torch.ones(2, 8)], id="empty"
        ),
        pytest.param(
            ([torch.ones(2, 8)], torch.ones(4, dtype=torch.bool)),
            [torch.ones(2, 8)],
            id="2d",
        ),
        pytest.param(
            ([torch.arange(2)], torch.ones(4, dtype=torch.bool)), None, id="uncached"
        ),
    ],
)
def test_get_model_inputs_passthrough(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    mm_embed_inputs: Any,
    cached: list[torch.Tensor] | None,
) -> None:
    tpu_ar_model_runner._omni_mm_embeds_list = cached
    captured: list[Any] = []
    monkeypatch.setattr(
        TPUModelRunner,
        "_get_model_inputs",
        lambda self, ids, mm: (captured.append(mm), (None, ids))[1],
    )
    tpu_ar_model_runner._get_model_inputs(
        torch.zeros(4, dtype=torch.long), mm_embed_inputs
    )
    assert captured == [mm_embed_inputs]


@pytest.mark.parametrize("should_raise", [False, True], ids=["normal", "exception"])
def test_execute_model_always_clears_mm_cache(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    should_raise: bool,
) -> None:
    sentinel = SimpleNamespace(req_ids=[], kv_connector_output=None)

    def _fake_execute_model(
        self: Any,
        scheduler_output: Any,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> Any:
        self._omni_mm_embeds_list = [torch.ones(2, 8)]
        if should_raise:
            raise RuntimeError("boom")
        return sentinel

    monkeypatch.setattr(TPUModelRunner, "execute_model", _fake_execute_model)
    if should_raise:
        with pytest.raises(RuntimeError, match="boom"):
            tpu_ar_model_runner.execute_model(SimpleNamespace())
    else:
        assert tpu_ar_model_runner.execute_model(SimpleNamespace()) is sentinel
    assert tpu_ar_model_runner._omni_mm_embeds_list is None


@pytest.mark.parametrize(
    "wrap_thinker",
    [
        pytest.param(False, id="standalone_thinker"),
        pytest.param(True, id="wrapped_omni_model"),
    ],
)
@pytest.mark.parametrize(
    ("step_kind", "stale_tokens"),
    [
        pytest.param("vision", 0, id="vision_clean_updates"),
        pytest.param("vision", 4, id="vision_stale_clears_and_updates"),
        pytest.param("text_only", 4, id="text_clears_stale"),
        pytest.param("text_only", 0, id="text_clean_noop"),
    ],
)
def test_get_model_inputs_deepstack_clear_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    wrap_thinker: bool,
    step_kind: str,
    stale_tokens: int,
) -> None:
    """Verify DeepStack clear/write semantics on real CPU tensors (no TPU sync)."""
    hidden_size = 8
    thinker = build_qwen3_omni_thinker_stub(hidden_size=hidden_size, max_tokens=8)
    if stale_tokens:
        for buf in thinker.deepstack_input_embeds:
            buf[:stale_tokens].fill_(7.0)
    thinker.deepstack_input_embeds_num_tokens = stale_tokens
    tpu_ar_model_runner.model = (
        SimpleNamespace(thinker=thinker, embed_input_ids=thinker.embed_input_ids)
        if wrap_thinker
        else thinker
    )
    orig_embed = thinker.embed_input_ids
    monkeypatch.setattr(
        TPUModelRunner,
        "_get_model_inputs",
        lambda self, ids, mm_in: (
            None,
            orig_embed(
                ids,
                multimodal_embeddings=(mm_in[0] if mm_in else None),
                is_multimodal=(mm_in[1] if mm_in else None),
            ),
        ),
    )
    sync_calls: list[Any] = []
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.synchronize_tensors",
        lambda tensors, wait=True: sync_calls.append((tensors, wait)),
    )

    gen = torch.Generator().manual_seed(17)
    vis_feats = torch.randn(2, hidden_size * 3, generator=gen)
    if step_kind == "vision":
        ids = torch.tensor([1, 12, 12, 2], dtype=torch.long)
        mm_in: Any = (
            [set_mm_embedding_modality(vis_feats, "image")],
            torch.tensor([False, True, True, False]),
        )
    else:
        ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        mm_in = None

    tpu_ar_model_runner._get_model_inputs(ids, mm_in)
    if step_kind == "text_only":
        assert thinker.deepstack_input_embeds_num_tokens == 0
        for buf in thinker.deepstack_input_embeds:
            assert torch.equal(buf[:4], torch.zeros(4, hidden_size))
    else:
        assert thinker.deepstack_input_embeds_num_tokens == 4
        for layer_idx, buf in enumerate(thinker.deepstack_input_embeds):
            col = (layer_idx + 1) * hidden_size
            assert torch.equal(buf[[0, 3]], torch.zeros(2, hidden_size))
            assert torch.equal(buf[[1, 2]], vis_feats[:, col : col + hidden_size])
    assert sync_calls == []


@pytest.mark.parametrize(
    "model",
    [
        pytest.param(SimpleNamespace(use_deepstack=True), id="audio_only_thinker"),
        pytest.param(
            SimpleNamespace(thinker=SimpleNamespace(use_deepstack=True)),
            id="wrapped_audio_only_thinker",
        ),
        pytest.param(SimpleNamespace(thinker=None), id="talker_thinker_none"),
    ],
)
def test_get_model_inputs_skips_deepstack_without_buffers(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    model: Any,
) -> None:
    """Skip DeepStack clear/sync when buffers are unallocated or thinker is None."""
    tpu_ar_model_runner.model = model
    cpu_embeds = torch.zeros(2, 8)
    monkeypatch.setattr(
        TPUModelRunner,
        "_get_model_inputs",
        lambda self, ids, mm_in: (None, cpu_embeds),
    )
    sync_calls: list[Any] = []
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.synchronize_tensors",
        lambda tensors, wait=True: sync_calls.append((tensors, wait)),
    )

    out_ids, inputs_embeds = tpu_ar_model_runner._get_model_inputs(
        torch.tensor([1, 2], dtype=torch.long), None
    )
    assert out_ids is None
    assert inputs_embeds is cpu_embeds
    assert sync_calls == []
