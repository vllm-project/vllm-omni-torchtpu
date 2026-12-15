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

import sys
from collections.abc import Iterator
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch
from vllm.sequence import IntermediateTensors
from vllm_omni.config import OmniModelConfig
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

from vllm_omni_torchtpu.worker.tpu_ar_model_runner import (
    TPUARModelRunner,
    _row_handles_supported,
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
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner._row_handles_supported",
        lambda _device: True,
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.patched_audio_tower",
        lambda _model: object(),
    )
    monkeypatch.setattr(
        TPUARModelRunner, "_precompile_mm_row_handles", _record_row_buckets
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
    ("supports_mm_inputs", "row_handles", "audio_tower"),
    [
        pytest.param(False, True, object(), id="no_mm_inputs"),
        pytest.param(True, False, object(), id="no_row_handles"),
        pytest.param(True, True, None, id="no_patched_audio_encoder"),
    ],
)
def test_capture_model_skips_row_handle_warmup(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    supports_mm_inputs: bool,
    row_handles: bool,
    audio_tower: Any,
) -> None:
    def _fail_row_handles(_self: Any, _max_tokens: int) -> None:
        raise AssertionError("row-handle warmup must be skipped")

    monkeypatch.setattr(TPUModelRunner, "capture_model", lambda _self: None)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.precompile_omni_ar_encoders",
        lambda *_, **__: None,
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner._row_handles_supported",
        lambda _device: row_handles,
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.patched_audio_tower",
        lambda _model: audio_tower,
    )
    monkeypatch.setattr(
        TPUARModelRunner, "_precompile_mm_row_handles", _fail_row_handles
    )
    monkeypatch.setattr(tpu_ar_model_runner, "get_model", lambda: SimpleNamespace())
    tpu_ar_model_runner.enforce_eager = False
    tpu_ar_model_runner._pp_is_first = True
    tpu_ar_model_runner._precompile_timed = lambda _label: nullcontext()
    tpu_ar_model_runner.supports_mm_inputs = supports_mm_inputs
    tpu_ar_model_runner.device = torch.device("tpu")
    tpu_ar_model_runner.mm_budget = None
    tpu_ar_model_runner.scheduler_config = SimpleNamespace(
        max_num_encoder_input_tokens=4096
    )
    tpu_ar_model_runner.capture_model()


@pytest.fixture
def fresh_row_handle_probe() -> Iterator[None]:
    _row_handles_supported.cache_clear()
    yield
    _row_handles_supported.cache_clear()


@pytest.mark.parametrize(
    ("device", "has_module", "static_merge", "expected"),
    [
        pytest.param("tpu", True, True, True, id="supported"),
        pytest.param("cpu", True, True, False, id="off_tpu"),
        pytest.param("tpu", False, True, False, id="core_without_row_handles"),
        pytest.param("tpu", True, False, False, id="no_static_merge"),
    ],
)
def test_row_handles_supported(
    monkeypatch: pytest.MonkeyPatch,
    fresh_row_handle_probe: None,
    device: str,
    has_module: bool,
    static_merge: bool,
    expected: bool,
) -> None:
    if has_module:
        pytest.importorskip("vllm_torchtpu.runner.mm_encoder_rows")
    else:
        # ``None`` in ``sys.modules`` makes the import raise ImportError.
        monkeypatch.setitem(sys.modules, "vllm_torchtpu.runner.mm_encoder_rows", None)
    monkeypatch.setattr(
        "vllm.model_executor.models.utils._tpu_static_merge_mm_patch",
        static_merge,
        raising=False,
    )
    assert _row_handles_supported(torch.device(device)) is expected


def _row_handle_runner(
    monkeypatch: pytest.MonkeyPatch,
    runner: TPUARModelRunner,
    mm_embeds: list[Any],
    *,
    audio_tower: Any = "patched",
) -> None:
    """Stub the base gather to return ``mm_embeds`` on a TPU runner."""
    monkeypatch.setattr(
        TPUModelRunner,
        "_gather_mm_embeddings",
        lambda _self, *_a, **_k: (mm_embeds, torch.ones(4, dtype=torch.bool)),
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner._row_handles_supported",
        lambda _device: True,
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.patched_audio_tower",
        lambda _model: audio_tower,
    )
    monkeypatch.setattr(runner, "get_model", lambda: SimpleNamespace())
    runner.supports_mm_inputs = True
    runner.device = torch.device("tpu")


def _tagged(embeds: torch.Tensor, modality: str = "audio") -> torch.Tensor:
    """``embeds`` with the tag vLLM's gather puts on each item."""
    embeds.modality = modality  # type: ignore[attr-defined]
    return embeds


def test_gather_mm_embeddings_returns_row_handles(
    monkeypatch: pytest.MonkeyPatch, tpu_ar_model_runner: TPUARModelRunner
) -> None:
    mm_encoder_rows = pytest.importorskip("vllm_torchtpu.runner.mm_encoder_rows")
    # Two items of one encoder output and one of another, as vLLM slices them,
    # around one that an MMEncoderManager already returned as a handle.
    first, second = torch.randn(416, 8), torch.randn(104, 8)
    core_item = mm_encoder_rows.EncoderRows(torch.randn(64, 8), np.arange(2, 6))
    items = [
        _tagged(first[10:40]),
        core_item,
        _tagged(second[0:50]),
        _tagged(first[60:61]),
    ]
    _row_handle_runner(monkeypatch, tpu_ar_model_runner, items)
    handles, _ = tpu_ar_model_runner._gather_mm_embeddings(SimpleNamespace())
    assert all(isinstance(h, mm_encoder_rows.EncoderRows) for h in handles)
    # Items of one encoder output share one source (EncoderEmbeds groups by it).
    assert handles[0].source is handles[3].source is first
    assert handles[1] is core_item
    assert handles[2].source is second
    embeds = mm_encoder_rows.EncoderEmbeds(handles)
    gathered = embeds.gather(128, 256, lambda host: host)
    want = torch.cat([first[10:40], core_item.source[2:6], second[:50], first[60:61]])
    torch.testing.assert_close(gathered[:85], want, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("items", "audio_tower"),
    [
        pytest.param([_tagged(torch.randn(8, 16).t())], object(), id="not_a_row_slice"),
        pytest.param([_tagged(torch.randn(70, 8), "video")], object(), id="video"),
        pytest.param([torch.randn(70, 8)], object(), id="untagged"),
        pytest.param([_tagged(torch.randn(70, 8))], None, id="no_patched_encoder"),
    ],
)
def test_gather_mm_embeddings_keeps_other_rows(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    items: list[torch.Tensor],
    audio_tower: Any,
) -> None:
    pytest.importorskip("vllm_torchtpu.runner.mm_encoder_rows")
    _row_handle_runner(monkeypatch, tpu_ar_model_runner, items, audio_tower=audio_tower)
    mm_embeds, _ = tpu_ar_model_runner._gather_mm_embeddings(SimpleNamespace())
    assert mm_embeds is items


class _Reserves(NamedTuple):
    kv_connector: int = 5
    encoder_rows: int = 0


@pytest.mark.parametrize(
    ("core_rows", "audio_tower", "pp_is_first", "audio_limit", "expected"),
    [
        pytest.param(0, object(), True, 1, 100 * 8 * 2, id="audio"),
        pytest.param(7, object(), True, 1, 7, id="core_reserves"),
        pytest.param(0, None, True, 1, 0, id="no_patched_encoder"),
        pytest.param(0, object(), False, 1, 0, id="later_pp_stage"),
        pytest.param(0, object(), True, 0, 0, id="audio_disabled"),
    ],
)
def test_hbm_reserve_covers_audio_row_padding(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    core_rows: int,
    audio_tower: Any,
    pp_is_first: bool,
    audio_limit: int,
    expected: int,
) -> None:
    _row_handle_runner(monkeypatch, tpu_ar_model_runner, [], audio_tower=audio_tower)
    monkeypatch.setattr(
        TPUModelRunner,
        "post_profile_hbm_reserves",
        lambda _self: _Reserves(encoder_rows=core_rows),
    )
    config = _stage_config(
        multimodal_config=SimpleNamespace(
            get_limit_per_prompt=lambda m: audio_limit if m == "audio" else 1
        )
    )
    tpu_ar_model_runner.model_config = config
    object.__setattr__(config, "get_hidden_size", lambda: 8)
    object.__setattr__(config, "dtype", torch.bfloat16)
    tpu_ar_model_runner._pp_is_first = pp_is_first
    tpu_ar_model_runner.mm_budget = SimpleNamespace(encoder_cache_size=100)
    reserves = tpu_ar_model_runner.post_profile_hbm_reserves()
    assert reserves == _Reserves(encoder_rows=expected)


def test_precompile_mm_row_handles_covers_sources_and_buckets(
    monkeypatch: pytest.MonkeyPatch, tpu_ar_model_runner: TPUARModelRunner
) -> None:
    mm_encoder_rows = pytest.importorskip("vllm_torchtpu.runner.mm_encoder_rows")
    merges: list[tuple[tuple[int, ...], int]] = []
    events: list[str] = []

    def _record_get_model_inputs(
        _self: Any, input_ids: torch.Tensor, mm_embed_inputs: Any
    ) -> tuple[None, torch.Tensor]:
        (embeds,), is_mm = mm_embed_inputs
        assert isinstance(embeds, mm_encoder_rows.EncoderEmbeds)
        assert int(is_mm.sum()) == len(embeds)
        rows = tuple(int(p.source.shape[0]) for p in embeds.parts)
        # Two outputs, not one read twice (which gathers as one source).
        assert len({id(p.source) for p in embeds.parts}) == len(rows)
        merges.append((rows, input_ids.shape[0]))
        events.append("merge")
        return None, torch.zeros((input_ids.shape[0], 8))

    monkeypatch.setattr(TPUModelRunner, "_get_model_inputs", _record_get_model_inputs)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.omni_ar_encoder_output_rows",
        lambda *_, **__: (104, 64),
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.synchronize_tensors",
        lambda *_, **__: events.append("sync"),
    )
    monkeypatch.setattr(tpu_ar_model_runner, "get_model", lambda: SimpleNamespace())
    object.__setattr__(tpu_ar_model_runner.model_config, "get_hidden_size", lambda: 8)
    object.__setattr__(tpu_ar_model_runner.model_config, "dtype", torch.float32)
    tpu_ar_model_runner._wait_input_staging_fence = lambda: events.append("wait")
    tpu_ar_model_runner._record_input_staging_fence = lambda: events.append("record")
    tpu_ar_model_runner.device = torch.device("cpu")
    tpu_ar_model_runner.num_tokens_paddings = [1, 16, 128]
    tpu_ar_model_runner._precompile_mm_row_handles(512)
    assert merges == [
        ((64,), 1),
        ((64,), 16),
        ((64,), 128),
        ((64, 64), 16),
        ((104,), 1),
        ((104,), 16),
        ((104,), 128),
        ((104, 104), 16),
        ((64, 64), 128),
    ]
    # Every merge stages host uploads, which only the fence after it covers.
    assert events == ["wait", "merge", "sync", "record"] * len(merges)
