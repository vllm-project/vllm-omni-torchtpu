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

import pytest
import torch
from vllm.sequence import IntermediateTensors
from vllm_omni.config import OmniModelConfig
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

from vllm_omni_torchtpu.worker.tpu_ar_model_runner import TPUARModelRunner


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
                custom_process_next_stage_input_func="pkg.mod.thinker2talker"
            ),
            None,
            "connectors",
        ),
        (
            _stage_config(),
            SimpleNamespace(method="eagle3"),
            "speculative_config",
        ),
    ],
    ids=["connectors", "speculative_config"],
)
def test_tpu_ar_model_runner_init_rejects_unsupported_config(
    model_config: Any,
    speculative_config: Any,
    match: str,
) -> None:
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


@pytest.mark.parametrize(
    ("has_preprocess", "has_postprocess", "error_match"),
    [
        (False, False, None),
        (True, False, "has_preprocess"),
        (False, True, "has_postprocess"),
        (True, True, "has_preprocess, has_postprocess"),
    ],
    ids=["thinker", "preprocess_only", "postprocess_only", "talker_both"],
)
def test_load_model_checks_per_step_hook_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    has_preprocess: bool,
    has_postprocess: bool,
    error_match: str | None,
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
    ("mm_budget_tokens", "max_model_len", "enforce_eager", "pp_is_first", "expected"),
    [
        pytest.param(512, 8192, False, True, 512, id="mm_budget_512"),
        pytest.param(None, 416, False, True, 4096, id="unclamped_scheduler_budget"),
        pytest.param(2048, 8192, True, True, None, id="skip_enforce_eager"),
        pytest.param(2048, 8192, False, False, None, id="skip_not_pp_first"),
    ],
)
def test_capture_model_audio_warmup(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    mm_budget_tokens: int | None,
    max_model_len: int,
    enforce_eager: bool,
    pp_is_first: bool,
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

    def _record_row_buckets(_self: Any, max_tokens: int) -> None:
        events.append(("row_buckets", max_tokens))

    monkeypatch.setattr(TPUModelRunner, "capture_model", _record_super_capture)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.precompile_omni_ar_encoders",
        _record_precompile,
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner._static_merge_active",
        lambda: True,
    )
    monkeypatch.setattr(
        TPUARModelRunner, "_precompile_mm_row_buckets", _record_row_buckets
    )
    tpu_ar_model_runner.supports_mm_inputs = True
    tpu_ar_model_runner.device = torch.device("tpu")
    mm_config = SimpleNamespace(get_limit_per_prompt=lambda m: 1 if m == "audio" else 0)
    unwrapped_model = SimpleNamespace()
    tpu_ar_model_runner.enforce_eager = enforce_eager
    tpu_ar_model_runner._pp_is_first = pp_is_first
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
        want.append(("row_buckets", expected))
    assert events == want


@pytest.mark.parametrize(
    ("supports_mm_inputs", "device", "static_merge"),
    [
        pytest.param(False, "tpu", True, id="no_mm_inputs"),
        pytest.param(True, "cpu", True, id="not_tpu"),
        pytest.param(True, "tpu", False, id="upstream_merge"),
    ],
)
def test_capture_model_skips_row_buckets(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    supports_mm_inputs: bool,
    device: str,
    static_merge: bool,
) -> None:
    def _fail_row_buckets(_self: Any, _max_tokens: int) -> None:
        raise AssertionError("row-bucket warmup must be skipped")

    monkeypatch.setattr(TPUModelRunner, "capture_model", lambda _self: None)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.precompile_omni_ar_encoders",
        lambda *_, **__: None,
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner._static_merge_active",
        lambda: static_merge,
    )
    monkeypatch.setattr(
        TPUARModelRunner, "_precompile_mm_row_buckets", _fail_row_buckets
    )
    monkeypatch.setattr(tpu_ar_model_runner, "get_model", lambda: SimpleNamespace())
    tpu_ar_model_runner.enforce_eager = False
    tpu_ar_model_runner._pp_is_first = True
    tpu_ar_model_runner._precompile_timed = lambda _label: nullcontext()
    tpu_ar_model_runner.supports_mm_inputs = supports_mm_inputs
    tpu_ar_model_runner.device = torch.device(device)
    tpu_ar_model_runner.mm_budget = None
    tpu_ar_model_runner.scheduler_config = SimpleNamespace(
        max_num_encoder_input_tokens=4096
    )
    tpu_ar_model_runner.capture_model()


def _mm_runner(
    monkeypatch: pytest.MonkeyPatch,
    runner: TPUARModelRunner,
    *,
    static_merge: bool = True,
) -> list[tuple[list[torch.Tensor], torch.Tensor]]:
    """Stub the base merge and record what the override hands to it."""
    seen: list[tuple[list[torch.Tensor], torch.Tensor]] = []

    def _record_get_model_inputs(
        _self: Any, input_ids: torch.Tensor, mm_embed_inputs: Any
    ) -> tuple[None, torch.Tensor]:
        seen.append(mm_embed_inputs)
        return None, torch.zeros((input_ids.shape[0], 8))

    monkeypatch.setattr(TPUModelRunner, "_get_model_inputs", _record_get_model_inputs)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner._static_merge_active",
        lambda: static_merge,
    )
    runner.device = torch.device("tpu")
    object.__setattr__(runner.model_config, "get_hidden_size", lambda: 8)
    return seen


@pytest.mark.parametrize("static_merge", [True, False])
def test_get_model_inputs_pads_rows_only_for_static_merge(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    static_merge: bool,
) -> None:
    seen = _mm_runner(monkeypatch, tpu_ar_model_runner, static_merge=static_merge)
    flat = torch.randn(256, 8)
    chunk = [flat[3:73]]
    is_mm = torch.ones(70, dtype=torch.bool)
    tpu_ar_model_runner._get_model_inputs(torch.zeros(70), (chunk, is_mm))
    ((mm_embeds, mask),) = seen
    assert mask is is_mm
    if static_merge:
        assert len(mm_embeds) == 1 and mm_embeds[0].shape == (128, 8)
        torch.testing.assert_close(mm_embeds[0][:70], chunk[0], rtol=0, atol=0)
    else:
        assert mm_embeds is chunk


def test_get_model_inputs_keeps_deepstack_rows(
    monkeypatch: pytest.MonkeyPatch, tpu_ar_model_runner: TPUARModelRunner
) -> None:
    seen = _mm_runner(monkeypatch, tpu_ar_model_runner)
    # DeepStack vision rows are wider than the hidden size and split downstream.
    chunk = [torch.randn(70, 32)]
    tpu_ar_model_runner._get_model_inputs(
        torch.zeros(70), (chunk, torch.ones(70, dtype=torch.bool))
    )
    assert seen[0][0] is chunk


def test_precompile_mm_row_buckets_covers_buckets(
    monkeypatch: pytest.MonkeyPatch, tpu_ar_model_runner: TPUARModelRunner
) -> None:
    seen = _mm_runner(monkeypatch, tpu_ar_model_runner)
    gathers: list[tuple[tuple[int, ...], tuple[int, ...], int, torch.device]] = []

    def _record_gather(
        source_rows: Any, buckets: Any, width: int, dtype: Any, device: Any
    ) -> int:
        gathers.append((tuple(source_rows), tuple(buckets), width, device))
        return 0

    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.precompile_gather_rows_padded",
        _record_gather,
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.omni_ar_encoder_output_rows",
        lambda *_, **__: (104, 208),
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.synchronize_tensors",
        lambda *_, **__: None,
    )
    monkeypatch.setattr(tpu_ar_model_runner, "get_model", lambda: SimpleNamespace())
    object.__setattr__(tpu_ar_model_runner.model_config, "dtype", torch.float32)
    # Run on host tensors; only the shapes matter here.
    tpu_ar_model_runner.device = torch.device("cpu")
    tpu_ar_model_runner.num_tokens_paddings = [16, 128, 256]
    monkeypatch.setattr(
        TPUARModelRunner,
        "_pad_mm_rows",
        lambda _self, embeds: embeds[0],
    )
    tpu_ar_model_runner._precompile_mm_row_buckets(512)
    assert gathers == [
        ((104, 208, 64, 128, 256, 512), (64, 128, 256, 512), 8, torch.device("cpu"))
    ]
    merged = [(mask.shape[0], embeds[0].shape[0]) for embeds, mask in seen]
    assert merged == [
        (16, 64),
        (128, 64),
        (128, 128),
        (256, 64),
        (256, 128),
        (256, 256),
    ]


def _strict_merge(
    inputs_embeds: torch.Tensor, mm_embeds: list[torch.Tensor], is_mm: torch.Tensor
) -> torch.Tensor:
    if mm_embeds[0].shape[0] != int(is_mm.sum()):
        raise ValueError("Attempted to assign rows to placeholders")
    return inputs_embeds


def _padded_merge(
    inputs_embeds: torch.Tensor, mm_embeds: list[torch.Tensor], is_mm: torch.Tensor
) -> torch.Tensor:
    return inputs_embeds


@pytest.mark.parametrize(
    ("installed", "merge", "expected"),
    [
        pytest.param(True, _padded_merge, True, id="padding_tolerant"),
        pytest.param(True, _strict_merge, False, id="exact_count"),
        pytest.param(False, _padded_merge, False, id="upstream"),
    ],
)
def test_static_merge_active_probes_padding_support(
    monkeypatch: pytest.MonkeyPatch, installed: bool, merge: Any, expected: bool
) -> None:
    import vllm.model_executor.models.utils as vllm_model_utils

    from vllm_omni_torchtpu.worker import tpu_ar_model_runner

    monkeypatch.setattr(
        vllm_model_utils, "_tpu_static_merge_mm_patch", installed, raising=False
    )
    monkeypatch.setattr(vllm_model_utils, "_merge_multimodal_embeddings", merge)
    tpu_ar_model_runner._static_merge_active.cache_clear()
    try:
        assert tpu_ar_model_runner._static_merge_active() is expected
    finally:
        tpu_ar_model_runner._static_merge_active.cache_clear()
