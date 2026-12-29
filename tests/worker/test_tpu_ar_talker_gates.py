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
"""Unit tests for TPUARModelRunner startup gates, warmup, M-RoPE, and mode checks."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.sequence import IntermediateTensors
from vllm_omni.config import OmniModelConfig
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

from vllm_omni_torchtpu.worker.tpu_ar_model_runner import TPUARModelRunner


def _stage_config(**fields: Any) -> OmniModelConfig:
    defaults: dict[str, Any] = {
        "model_arch_config": SimpleNamespace(
            architectures=["Qwen3TTSTalkerForConditionalGeneration"]
        ),
        "model_stage": "talker",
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


def _vllm_config(
    model_config: Any = None,
    *,
    speculative_config: Any = None,
    async_scheduling: bool = False,
    pipeline_parallel_size: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=model_config if model_config is not None else _stage_config(),
        speculative_config=speculative_config,
        scheduler_config=SimpleNamespace(
            async_scheduling=async_scheduling,
            max_num_encoder_input_tokens=4096,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pipeline_parallel_size,
        ),
    )


def _stub_base_runner(
    monkeypatch: pytest.MonkeyPatch,
    *,
    adapter: Any = None,
    supports_mm_inputs: bool = False,
) -> None:
    def _fake_init(self: Any, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.speculative_config = vllm_config.speculative_config
        self.scheduler_config = vllm_config.scheduler_config
        self.parallel_config = vllm_config.parallel_config
        self.enforce_eager = False
        self.supports_mm_inputs = supports_mm_inputs
        self.requests = {}
        self.model = None
        if adapter is not None:
            self.data_plane_adapter = adapter

    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_init)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.apply_omni_ar_model_patches",
        lambda *_, **__: False,
    )


class _DummyHookModel:
    """Minimal stage model configurable for hook and warmup capability checks."""

    def __init__(
        self,
        *,
        has_preprocess: bool = False,
        has_postprocess: bool = False,
        with_preprocess_fn: bool = True,
        with_postprocess_fn: bool = True,
        eager_frames_active: bool = False,
    ) -> None:
        self.has_preprocess = has_preprocess
        self.has_postprocess = has_postprocess
        self.eager_frames_active = eager_frames_active
        self.embed_calls: list[torch.Tensor] = []
        self.forward_calls: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        if with_preprocess_fn:
            self.preprocess = self._preprocess
        if with_postprocess_fn:
            self.postprocess = self._postprocess

    def _preprocess(
        self, input_ids: torch.Tensor, input_embeds: torch.Tensor | None, **_: Any
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        return input_ids, input_embeds, {}

    def _postprocess(self, hidden: torch.Tensor, **_: Any) -> dict[str, Any]:
        return {"hidden_states": {"last": hidden[-1:].detach()}}

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.embed_calls.append(input_ids)
        return torch.full((input_ids.shape[0], 4), 7.0, dtype=torch.float32)

    def __call__(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        del positions
        self.forward_calls.append((input_ids, inputs_embeds))
        if "intermediate_tensors" in kwargs:
            return kwargs["intermediate_tensors"]
        n_tok = (
            inputs_embeds.shape[0]
            if inputs_embeds is not None
            else (input_ids.shape[0] if input_ids is not None else 1)
        )
        return torch.zeros((n_tok, 4), dtype=torch.float32)


@pytest.mark.parametrize(
    ("model_config", "speculative_config", "match"),
    [
        (
            _stage_config(),
            SimpleNamespace(method="eagle3"),
            "speculative_config",
        ),
        (
            _stage_config(
                custom_process_next_stage_input_func="pkg.mod.thinker2talker",
                use_v2_model_runner=False,
                supports_native_mrv2_data_plane=True,
            ),
            None,
            "native runner data plane",
        ),
        (
            _stage_config(
                requires_full_payload_input=True,
                use_v2_model_runner=True,
                supports_native_mrv2_data_plane=False,
            ),
            None,
            "native runner data plane",
        ),
    ],
    ids=[
        "speculative_config",
        "connector_without_mrv2",
        "connector_without_native_data_plane",
    ],
)
def test_init_fails_fast_before_super_init(
    monkeypatch: pytest.MonkeyPatch,
    model_config: OmniModelConfig,
    speculative_config: Any,
    match: str,
) -> None:
    called_super = False

    def _fail_if_called(self: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal called_super
        called_super = True

    monkeypatch.setattr(TPUModelRunner, "__init__", _fail_if_called)
    vc = _vllm_config(model_config, speculative_config=speculative_config)
    with pytest.raises(NotImplementedError, match=match):
        TPUARModelRunner(vc, torch.device("cpu"))
    assert called_super is False


def test_init_rejects_multi_stage_when_base_runner_omits_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_base_runner(monkeypatch, adapter=None)
    cfg = _stage_config(
        custom_process_next_stage_input_func="pkg.mod.talker2code2wav",
        use_v2_model_runner=True,
        supports_native_mrv2_data_plane=True,
    )
    with pytest.raises(NotImplementedError, match="data_plane_adapter"):
        TPUARModelRunner(_vllm_config(cfg), torch.device("cpu"))


def test_init_accepts_multi_stage_when_base_runner_provides_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_adapter = SimpleNamespace(data_plane=SimpleNamespace())
    _stub_base_runner(monkeypatch, adapter=fake_adapter)
    cfg = _stage_config(
        custom_process_next_stage_input_func="pkg.mod.talker2code2wav",
        use_v2_model_runner=True,
        supports_native_mrv2_data_plane=True,
    )
    runner = TPUARModelRunner(_vllm_config(cfg), torch.device("cpu"))
    assert runner.data_plane_adapter is fake_adapter  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    (
        "model_stage",
        "stage_id",
        "requires_full_payload_input",
        "supports_mm_inputs",
        "has_preprocess",
        "has_postprocess",
        "async_scheduling",
        "pipeline_parallel_size",
    ),
    [
        ("thinker", 0, False, True, False, False, True, 1),
        ("thinker", 0, False, True, False, False, False, 2),
        ("talker", 0, False, False, True, True, False, 1),
        ("talker", 1, True, True, True, True, False, 1),
    ],
    ids=[
        "thinker_async_allowed",
        "thinker_pp2_allowed",
        "qwen3_tts_talker_sync_allowed",
        "qwen3_omni_receiving_talker_sync_allowed",
    ],
)
def test_load_model_accepts_supported_thinker_and_talker_modes(
    monkeypatch: pytest.MonkeyPatch,
    model_stage: str,
    stage_id: int,
    requires_full_payload_input: bool,
    supports_mm_inputs: bool,
    has_preprocess: bool,
    has_postprocess: bool,
    async_scheduling: bool,
    pipeline_parallel_size: int,
) -> None:
    fake_adapter = SimpleNamespace(data_plane=SimpleNamespace())
    _stub_base_runner(
        monkeypatch, adapter=fake_adapter, supports_mm_inputs=supports_mm_inputs
    )
    cfg = _stage_config(
        model_stage=model_stage,
        stage_id=stage_id,
        requires_full_payload_input=requires_full_payload_input,
    )
    vc = _vllm_config(
        cfg,
        async_scheduling=async_scheduling,
        pipeline_parallel_size=pipeline_parallel_size,
    )
    runner = TPUARModelRunner(vc, torch.device("cpu"))
    model = _DummyHookModel(
        has_preprocess=has_preprocess,
        has_postprocess=has_postprocess,
    )
    monkeypatch.setattr(
        TPUModelRunner, "load_model", lambda self: setattr(self, "model", model)
    )
    runner.load_model()
    assert runner.get_model() is model


@pytest.mark.parametrize(
    (
        "model_kwargs",
        "wrap_compiled",
        "async_scheduling",
        "pipeline_parallel_size",
        "match",
    ),
    [
        (
            {
                "has_preprocess": True,
                "has_postprocess": True,
                "eager_frames_active": True,
            },
            False,
            False,
            1,
            "eager_frames_active",
        ),
        (
            {
                "has_preprocess": True,
                "has_postprocess": True,
                "eager_frames_active": True,
            },
            True,
            False,
            1,
            "eager_frames_active",
        ),
        (
            {"has_preprocess": True, "with_preprocess_fn": False},
            False,
            False,
            1,
            "has_preprocess",
        ),
        (
            {"has_postprocess": True, "with_postprocess_fn": False},
            False,
            False,
            1,
            "has_postprocess",
        ),
        (
            {
                "has_preprocess": True,
                "has_postprocess": True,
                "with_preprocess_fn": False,
                "with_postprocess_fn": False,
            },
            False,
            False,
            1,
            "has_preprocess, has_postprocess",
        ),
        (
            {"has_preprocess": True, "has_postprocess": True},
            False,
            True,
            1,
            r"async_scheduling=True.*async_scheduling: false",
        ),
        (
            {"has_preprocess": True, "has_postprocess": False},
            False,
            True,
            1,
            "async_scheduling=True",
        ),
        (
            {"has_preprocess": True, "has_postprocess": True},
            False,
            False,
            2,
            "pipeline_parallel_size > 1",
        ),
    ],
    ids=[
        "eager_frames_active",
        "eager_frames_active_compiled_wrapper",
        "missing_preprocess_callable",
        "missing_postprocess_callable",
        "missing_both_callables",
        "talker_async_scheduling_rejected",
        "preprocess_only_async_scheduling_rejected",
        "talker_pp2_rejected",
    ],
)
def test_load_model_rejects_unsupported_talker_modes(
    monkeypatch: pytest.MonkeyPatch,
    model_kwargs: dict[str, Any],
    wrap_compiled: bool,
    async_scheduling: bool,
    pipeline_parallel_size: int,
    match: str,
) -> None:
    _stub_base_runner(monkeypatch)
    vc = _vllm_config(
        async_scheduling=async_scheduling,
        pipeline_parallel_size=pipeline_parallel_size,
    )
    runner = TPUARModelRunner(vc, torch.device("cpu"))
    raw_model = _DummyHookModel(**model_kwargs)
    loaded = SimpleNamespace(_orig_mod=raw_model) if wrap_compiled else raw_model
    monkeypatch.setattr(
        TPUModelRunner, "load_model", lambda self: setattr(self, "model", loaded)
    )
    with pytest.raises(NotImplementedError, match=match):
        runner.load_model()


@pytest.mark.parametrize(
    (
        "has_preprocess",
        "wrap_compiled",
        "pass_embeds",
        "pass_intermediate",
        "expect_embed_called",
    ),
    [
        (True, False, False, False, True),
        (True, True, False, False, True),
        (False, False, False, False, False),
        (True, False, True, False, False),
        (True, False, False, True, False),
    ],
    ids=[
        "talker_dummy_run_embeds_ids",
        "talker_compiled_wrapper_dummy_run_embeds_ids",
        "thinker_dummy_run_keeps_input_ids",
        "talker_existing_embeds_preserved",
        "talker_pp_intermediate_skips_embed",
    ],
)
def test_forward_model_dummy_run_embedding_seam(
    monkeypatch: pytest.MonkeyPatch,
    has_preprocess: bool,
    wrap_compiled: bool,
    pass_embeds: bool,
    pass_intermediate: bool,
    expect_embed_called: bool,
) -> None:
    _stub_base_runner(monkeypatch)
    runner = TPUARModelRunner(_vllm_config(), torch.device("cpu"))
    raw_model = _DummyHookModel(has_preprocess=has_preprocess)
    if wrap_compiled:

        class _CompiledWrapper:
            _orig_mod = raw_model

            def __call__(self, **kwargs: Any) -> Any:
                return raw_model(**kwargs)

        runner.model = _CompiledWrapper()
    else:
        runner.model = raw_model

    ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    pos = torch.arange(4, dtype=torch.long)
    preset_embeds = torch.ones((4, 4), dtype=torch.float32) if pass_embeds else None
    inter = (
        IntermediateTensors({"hidden_states": torch.zeros((4, 4))})
        if pass_intermediate
        else None
    )

    out, aux = runner.forward_model(
        input_ids=ids,
        positions=pos,
        inputs_embeds=preset_embeds,
        intermediate_tensors=inter,
    )
    assert aux is None
    if expect_embed_called:
        assert len(raw_model.embed_calls) == 1
        assert torch.equal(raw_model.embed_calls[0], ids)
        seen_ids, seen_embeds = raw_model.forward_calls[-1]
        assert seen_ids is None
        assert seen_embeds is not None
        assert torch.all(seen_embeds == 7.0)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (4, 4)
    else:
        assert raw_model.embed_calls == []
        seen_ids, seen_embeds = raw_model.forward_calls[-1]
        assert seen_ids is ids
        assert seen_embeds is preset_embeds


@pytest.mark.parametrize(
    ("supports_mm_inputs", "expect_precompile"),
    [
        (True, True),
        (False, False),
    ],
    ids=["mm_thinker_precompiles", "non_mm_talker_skips_precompile"],
)
def test_capture_model_gates_encoder_precompile_on_supports_mm_inputs(
    monkeypatch: pytest.MonkeyPatch,
    supports_mm_inputs: bool,
    expect_precompile: bool,
) -> None:
    events: list[str] = []
    _stub_base_runner(monkeypatch, supports_mm_inputs=supports_mm_inputs)
    monkeypatch.setattr(
        TPUModelRunner,
        "capture_model",
        lambda self: events.append("super_capture"),
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.precompile_omni_ar_encoders",
        lambda *args, **kwargs: events.append("precompile"),
    )
    runner = TPUARModelRunner(_vllm_config(), torch.device("cpu"))
    runner._pp_is_first = True
    runner._precompile_timed = lambda _label: nullcontext()
    runner.mm_budget = SimpleNamespace(get_encoder_budget=lambda: 512)
    runner.model = SimpleNamespace()
    runner.capture_model()

    expected = (
        ["super_capture", "precompile"] if expect_precompile else ["super_capture"]
    )
    assert events == expected


@pytest.mark.parametrize(
    ("prompt_token_ids", "prompt_embeds", "expected_len"),
    [
        ([10, 11, 12, 13], None, 4),
        (None, torch.zeros((3, 8)), 3),
    ],
    ids=["from_prompt_token_ids", "from_prompt_embeds"],
)
def test_init_mrope_positions_3d_sequential_fallback(
    monkeypatch: pytest.MonkeyPatch,
    prompt_token_ids: list[int] | None,
    prompt_embeds: torch.Tensor | None,
    expected_len: int,
) -> None:
    _stub_base_runner(monkeypatch)
    runner = TPUARModelRunner(_vllm_config(), torch.device("cpu"))
    runner.model = SimpleNamespace()
    req_state = SimpleNamespace(
        prompt_token_ids=prompt_token_ids,
        prompt_embeds=prompt_embeds,
        mrope_positions=None,
        mrope_position_delta=None,
    )
    runner._init_mrope_positions(req_state)
    expected = (
        torch.arange(expected_len, dtype=torch.int64)
        .unsqueeze(0)
        .expand(3, expected_len)
    )
    assert torch.equal(req_state.mrope_positions, expected)
    assert req_state.mrope_positions.is_contiguous()
    assert req_state.mrope_position_delta == 0


def test_init_mrope_positions_raises_without_prompt_tokens_or_embeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_base_runner(monkeypatch)
    runner = TPUARModelRunner(_vllm_config(), torch.device("cpu"))
    runner.model = SimpleNamespace()
    req_state = SimpleNamespace(prompt_token_ids=None, prompt_embeds=None)
    with pytest.raises(ValueError, match="prompt_token_ids or prompt_embeds"):
        runner._init_mrope_positions(req_state)


def test_init_mrope_positions_delegates_when_model_supports_mrope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_base_runner(monkeypatch)
    runner = TPUARModelRunner(_vllm_config(), torch.device("cpu"))
    unwrapped = SimpleNamespace()
    runner.model = SimpleNamespace(_orig_mod=unwrapped)
    seen_models: list[Any] = []
    delegated: list[Any] = []
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.supports_mrope",
        lambda m: (seen_models.append(m), True)[1],
    )
    monkeypatch.setattr(
        TPUModelRunner,
        "_init_mrope_positions",
        lambda self, state: delegated.append(state),
    )
    req_state = SimpleNamespace(prompt_token_ids=[1, 2], prompt_embeds=None)
    runner._init_mrope_positions(req_state)
    assert seen_models == [unwrapped]
    assert delegated == [req_state]
