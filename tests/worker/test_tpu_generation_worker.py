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
"""Unit tests for TPUGenerationWorker and TPUGenerationModelRunner."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
from vllm_omni.config import OmniModelConfig
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.mixins import OmniWorkerMixin
from vllm_omni.worker.omni_connector_validation import validate_worker_omni_connector
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

from vllm_omni_torchtpu.platform import OmniTpuPlatform
from vllm_omni_torchtpu.worker.base import OmniTPUWorkerBase
from vllm_omni_torchtpu.worker.tpu_generation_model_runner import (
    TPUGenerationModelRunner,
)
from vllm_omni_torchtpu.worker.tpu_generation_worker import TPUGenerationWorker


def _gen_stage_config(**overrides: Any) -> OmniModelConfig:
    cfg = OmniModelConfig.__new__(OmniModelConfig)
    defaults: dict[str, Any] = {
        "model_stage": "code2wav",
        "stage_id": 2,
        "model_arch_config": SimpleNamespace(
            architectures=["Qwen2_5OmniForConditionalGeneration"]
        ),
        "requires_full_payload_input": True,
        "custom_process_next_stage_input_func": None,
        "stage_connector_config": None,
        "use_v2_model_runner": True,
        "supports_native_mrv2_data_plane": True,
        "async_chunk": False,
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        object.__setattr__(cfg, k, v)
    return cfg


class _FakeDataPlane:
    def __init__(self) -> None:
        self.registered: list[str] = []
        self.payloads: dict[str, dict[str, Any]] = {}
        self.reserved: list[list[str]] = []
        self.published: list[OmniModelRunnerOutput] = []
        self.aborted: list[set[str]] = []
        self.terminals: list[set[str]] = []
        self.recv_calls = 0
        self.connector_output: Any = SimpleNamespace(ready=True)

    def register_request(self, req: Any) -> None:
        self.registered.append(req.req_id)

    def register_receivers(self, _regs: list[Any]) -> None:
        pass

    def recv_full_payload_inputs(self, _sched: Any) -> None:
        self.recv_calls += 1

    def request_terminal(self, req_ids: set[str]) -> None:
        self.terminals.append(set(req_ids))

    def abort_requests(self, req_ids: set[str]) -> None:
        self.aborted.append(set(req_ids))

    def pop_local_stage_payload(self, req_id: str) -> dict[str, Any] | None:
        return self.payloads.pop(req_id, None)

    def reserve_outputs(self, req_ids: list[str]) -> None:
        self.reserved.append(list(req_ids))

    def publish_output(self, output: OmniModelRunnerOutput) -> None:
        self.published.append(output)

    def get_omni_connector_output(self) -> Any:
        return self.connector_output

    def attach_omni_connector_output(self, output: Any) -> Any:
        return output


def _make_runner(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model_config: OmniModelConfig | None = None,
    plane: _FakeDataPlane | None = None,
) -> TPUGenerationModelRunner:
    def _fake_init(self: Any, vllm_config: Any, device: Any, **_kw: Any) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.speculative_config = vllm_config.speculative_config
        self.device = device
        self.requests = {}

    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_init)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_model_runner.OmniRunnerDataPlane",
        lambda *_a, **_kw: plane if plane is not None else _FakeDataPlane(),
    )
    vllm_config = SimpleNamespace(
        model_config=model_config or _gen_stage_config(),
        speculative_config=None,
    )
    return TPUGenerationModelRunner(vllm_config, torch.device("cpu"))


def test_tpu_generation_worker_wiring() -> None:
    worker_cls = resolve_obj_by_qualname(
        OmniTpuPlatform.get_omni_generation_worker_cls()
    )
    assert worker_cls is TPUGenerationWorker
    assert TPUGenerationWorker.__bases__ == (OmniWorkerMixin, OmniTPUWorkerBase)
    assert TPUGenerationWorker.model_runner_cls is TPUGenerationModelRunner
    validate_worker_omni_connector(TPUGenerationWorker, required=True)


@pytest.mark.parametrize(
    ("cfg_overrides", "spec_cfg", "match"),
    [
        ({}, SimpleNamespace(), "speculative decoding"),
        ({"supports_native_mrv2_data_plane": False}, None, "native MRv2 data plane"),
        ({"async_chunk": True}, None, "async_chunk=True"),
    ],
    ids=["spec_decode", "no_native_mrv2", "async_chunk"],
)
def test_generation_runner_rejects_unsupported_configs_before_super(
    monkeypatch: pytest.MonkeyPatch,
    cfg_overrides: dict[str, Any],
    spec_cfg: Any,
    match: str,
) -> None:
    called = False

    def _fail_init(*_a: Any, **_kw: Any) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(TPUModelRunner, "__init__", _fail_init)
    vllm_config = SimpleNamespace(
        model_config=_gen_stage_config(**cfg_overrides),
        speculative_config=spec_cfg,
    )
    with pytest.raises(NotImplementedError, match=match):
        TPUGenerationModelRunner(vllm_config, torch.device("cpu"))
    assert not called


def test_generation_runner_kv_cache_and_warmup_are_noops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _make_runner(monkeypatch)
    syncs = 0

    def _sync() -> None:
        nonlocal syncs
        syncs += 1

    monkeypatch.setattr(torch.accelerator, "synchronize", _sync)
    assert runner.get_kv_cache_spec() == {}
    runner.initialize_kv_cache(SimpleNamespace())  # type: ignore[arg-type]
    runner.profile_run(32768)
    runner.capture_model()
    assert syncs == 2


def test_generation_runner_load_model_applies_patches_before_super(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _make_runner(monkeypatch)
    events: list[str] = []
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_generation_model_runner."
        "patch_kaiser_sinc_filter1d_cpu",
        lambda: events.append("kaiser"),
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_generation_model_runner."
        "maybe_patch_qwen2_5_omni",
        lambda archs: events.append(f"qwen:{list(archs)}"),
    )
    monkeypatch.setattr(
        TPUModelRunner, "load_model", lambda _self: events.append("super")
    )
    runner.load_model()
    assert events == [
        "kaiser",
        "qwen:['Qwen2_5OmniForConditionalGeneration']",
        "super",
    ]


def test_generation_runner_execute_and_sample_and_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plane = _FakeDataPlane()
    plane.payloads["req-1"] = {
        "codes": {"audio": [10, 20, 30]},
        "speaker": "Chelsie",
    }
    runner = _make_runner(monkeypatch, plane=plane)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_generation_model_runner.set_forward_context",
        lambda *_a, **_kw: nullcontext(),
    )

    seen_kwargs: dict[str, Any] = {}
    waveform = torch.linspace(-0.5, 0.5, 480, dtype=torch.float32)

    def _fake_model(**kwargs: Any) -> OmniOutput:
        seen_kwargs.update(kwargs)
        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={"model_outputs": waveform},
        )

    runner.model = _fake_model

    # Idle poll returns empty output without invoking model.
    idle_sched = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
    )
    assert runner.execute_model(idle_sched) is EMPTY_MODEL_RUNNER_OUTPUT  # type: ignore[arg-type]
    assert seen_kwargs == {}
    assert plane.recv_calls == 1

    # Active one-shot request (code2wav).
    sched = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-1",
                prompt_token_ids=[0, 0, 0],
                num_computed_tokens=0,
                additional_information=None,
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={"req-1": 3},
        total_num_scheduled_tokens=3,
    )
    assert runner.execute_model(sched) is None  # type: ignore[arg-type]
    assert seen_kwargs["input_ids"].tolist() == [0, 0, 0]
    assert seen_kwargs["positions"].tolist() == [0, 1, 2]
    assert seen_kwargs["seq_token_counts"] == [3]
    assert seen_kwargs["model_intermediate_buffer"] == [
        {"codes": {"audio": [10, 20, 30]}, "speaker": "Chelsie"}
    ]

    out = runner.sample_tokens()
    assert isinstance(out, OmniModelRunnerOutput)
    assert out.req_ids == ["req-1"]
    assert out.sampled_token_ids == [[]]
    assert out.pooler_output is None
    assert out.sampled_token_ids_materialized is True
    assert out.multimodal_outputs is not None
    assert len(out.multimodal_outputs) == 1
    assert torch.equal(out.multimodal_outputs[0]["model_outputs"], waveform)
    assert out.multimodal_outputs[0]["model_outputs"].device.type == "cpu"
    assert plane.reserved == [["req-1"]]
    assert plane.published == [out]
    assert out.omni_connector_output is plane.connector_output
    assert runner.sample_tokens() is None

    # Finish cleans up per-request state.
    finish_sched = SimpleNamespace(
        finished_req_ids={"req-1"},
        data_plane_terminal_req_ids={"req-1"},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
    )
    runner.execute_model(finish_sched)  # type: ignore[arg-type]
    assert "req-1" not in runner.model_intermediate_buffer
    assert "req-1" not in runner._gen_prompt_token_ids
    assert plane.terminals == [{"req-1"}]
