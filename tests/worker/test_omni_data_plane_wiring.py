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
"""Unit tests for OmniDataPlaneAdapter wiring on OmniTPUModelRunner and worker."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.worker.tpu_worker import TPUWorker

from vllm_omni_torchtpu.worker import omni_data_plane_adapter
from vllm_omni_torchtpu.worker.base import OmniTPUWorkerBase
from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner


def _stage_config(
    *,
    stage_id: int = 0,
    model_stage: str = "talker",
    requires_full_payload_input: bool = False,
    produces_full_payload_output: bool = False,
    async_chunk: bool = False,
    use_v2_model_runner: bool = True,
    supports_native_mrv2_data_plane: bool = True,
    stage_connector_config: dict[str, Any] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        stage_id=stage_id,
        model_stage=model_stage,
        requires_full_payload_input=requires_full_payload_input,
        produces_full_payload_output=produces_full_payload_output,
        async_chunk=async_chunk,
        use_v2_model_runner=use_v2_model_runner,
        supports_native_mrv2_data_plane=supports_native_mrv2_data_plane,
        stage_connector_config=stage_connector_config or {},
        input_connector_config=None,
        output_connector_config=None,
    )


def _new_request(
    req_id: str, additional_information: dict[str, Any] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        req_id=req_id,
        additional_information=additional_information,
    )


def _step(
    *,
    num_tokens: int = 0,
    scheduled_new_reqs: list[Any] | None = None,
    finished_req_ids: set[str] | None = None,
    data_plane_terminal_req_ids: set[str] | None = None,
    discarded_req_ids: set[str] | None = None,
) -> Any:
    return SimpleNamespace(
        total_num_scheduled_tokens=num_tokens,
        scheduled_new_reqs=scheduled_new_reqs or [],
        finished_req_ids=finished_req_ids or set(),
        data_plane_terminal_req_ids=data_plane_terminal_req_ids or set(),
        discarded_req_ids=discarded_req_ids or set(),
    )


@pytest.fixture(autouse=True)
def _stub_base_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_init(self: Any, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config

    def _fake_update_states(self: Any, scheduler_output: Any) -> None:
        return None

    def _fake_execute_model(
        self: Any, scheduler_output: Any, intermediate_tensors: Any = None
    ) -> Any:
        self._update_states(scheduler_output)
        if scheduler_output.total_num_scheduled_tokens == 0:
            return EMPTY_MODEL_RUNNER_OUTPUT
        return None

    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_init)
    monkeypatch.setattr(TPUModelRunner, "_update_states", _fake_update_states)
    monkeypatch.setattr(TPUModelRunner, "execute_model", _fake_execute_model)


@pytest.fixture
def data_plane(monkeypatch: pytest.MonkeyPatch) -> Mock:
    plane = Mock()
    plane.release_shm_resources.return_value = 0
    monkeypatch.setattr(
        omni_data_plane_adapter,
        "OmniRunnerDataPlane",
        Mock(return_value=plane),
    )
    return plane


def _runner(model_config: Any) -> OmniTPUModelRunner:
    return OmniTPUModelRunner(SimpleNamespace(model_config=model_config))


def test_single_stage_runner_creates_no_data_plane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create_data_plane = Mock()
    monkeypatch.setattr(
        omni_data_plane_adapter, "OmniRunnerDataPlane", create_data_plane
    )
    runner = _runner(_stage_config())

    assert runner.data_plane_adapter is None
    assert runner._omni_data_plane is None
    assert runner.req_additional_info == {}
    assert runner.release_omni_shm_resources(["req"]) == 0
    step = _step(scheduled_new_reqs=[_new_request("req", {"speaker": "vivian"})])
    assert runner.execute_model(step) is EMPTY_MODEL_RUNNER_OUTPUT
    assert runner.execute_model(_step(num_tokens=3)) is None
    assert runner.req_additional_info == {}
    runner.shutdown()
    create_data_plane.assert_not_called()


@pytest.mark.parametrize(
    "legacy_route",
    [
        {"supports_native_mrv2_data_plane": False},
        {"use_v2_model_runner": False},
    ],
    ids=["pipeline_without_native_data_plane", "model_runner_v1"],
)
def test_runner_refuses_a_connector_on_the_legacy_transport(
    monkeypatch: pytest.MonkeyPatch, legacy_route: dict[str, bool]
) -> None:
    create_data_plane = Mock()
    monkeypatch.setattr(
        omni_data_plane_adapter, "OmniRunnerDataPlane", create_data_plane
    )
    model_config = _stage_config(requires_full_payload_input=True, **legacy_route)

    with pytest.raises(NotImplementedError, match="native runner data plane"):
        _runner(model_config)
    create_data_plane.assert_not_called()


def test_multi_stage_runner_exposes_its_data_plane(data_plane: Mock) -> None:
    runner = _runner(_stage_config(requires_full_payload_input=True, stage_id=1))
    adapter = runner.data_plane_adapter

    assert adapter is not None
    assert runner._omni_data_plane is data_plane
    assert runner.req_additional_info is adapter.req_additional_info
    data_plane.release_shm_resources.return_value = 2
    assert runner.release_omni_shm_resources(["req"]) == 2
    data_plane.release_shm_resources.assert_called_once_with(["req"])


def test_runner_reports_connector_signals_only_on_idle_steps(
    data_plane: Mock,
) -> None:
    runner = _runner(_stage_config(requires_full_payload_input=True, stage_id=1))
    signalled = Mock()
    data_plane.attach_omni_connector_output.return_value = signalled
    busy_step = _step(
        num_tokens=3, scheduled_new_reqs=[_new_request("req", {"speaker": "vivian"})]
    )

    assert runner.execute_model(busy_step) is None
    data_plane.attach_omni_connector_output.assert_not_called()
    assert runner.req_additional_info == {"req": {"speaker": "vivian"}}

    idle_step = _step(finished_req_ids={"req"})
    assert runner.execute_model(idle_step) is signalled
    data_plane.abort_requests.assert_called_once_with({"req"})
    assert runner.req_additional_info == {}


def test_shutdown_closes_the_data_plane_once(data_plane: Mock) -> None:
    runner = _runner(_stage_config(requires_full_payload_input=True, stage_id=1))
    runner.execute_model(_step(scheduled_new_reqs=[_new_request("req", {"a": 1})]))

    runner.shutdown()
    runner.shutdown()

    data_plane.close.assert_called_once_with()
    assert runner.req_additional_info == {}


@pytest.mark.parametrize("has_runner", [True, False], ids=["runner", "no_runner"])
def test_worker_shutdown_closes_the_runner_data_plane(
    monkeypatch: pytest.MonkeyPatch, data_plane: Mock, has_runner: bool
) -> None:
    tpu_worker_shutdown = Mock()
    monkeypatch.setattr(TPUWorker, "shutdown", tpu_worker_shutdown)
    worker = OmniTPUWorkerBase.__new__(OmniTPUWorkerBase)
    worker.model_runner = (
        _runner(_stage_config(requires_full_payload_input=True, stage_id=1))
        if has_runner
        else None
    )

    worker.shutdown()

    assert data_plane.close.call_count == int(has_runner)
    tpu_worker_shutdown.assert_called_once_with()


def test_worker_shuts_down_even_if_closing_the_data_plane_fails(
    monkeypatch: pytest.MonkeyPatch, data_plane: Mock
) -> None:
    tpu_worker_shutdown = Mock()
    monkeypatch.setattr(TPUWorker, "shutdown", tpu_worker_shutdown)
    worker = OmniTPUWorkerBase.__new__(OmniTPUWorkerBase)
    worker.model_runner = _runner(
        _stage_config(requires_full_payload_input=True, stage_id=1)
    )
    data_plane.close.side_effect = RuntimeError("connector close failed")

    with pytest.raises(RuntimeError, match="connector close failed"):
        worker.shutdown()

    tpu_worker_shutdown.assert_called_once_with()
