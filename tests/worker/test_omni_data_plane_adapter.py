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
"""Unit tests for OmniDataPlaneAdapter (isolated from runner/worker wiring)."""

import dataclasses
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call, create_autospec

import pytest
import torch
from vllm import SamplingParams
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm_omni.core.sched.output import (
    OmniChunkRecvHandle,
    OmniNewRequestData,
    OmniSchedulerOutput,
)
from vllm_omni.outputs import OmniConnectorOutput
from vllm_omni.worker_v2.omni_data_plane import OmniRunnerDataPlane

from vllm_omni_torchtpu.worker import omni_data_plane_adapter
from vllm_omni_torchtpu.worker.omni_data_plane_adapter import OmniDataPlaneAdapter

_CODEC_EOS_TOKEN_ID = 2150


def _stage_config(**fields: Any) -> SimpleNamespace:
    """A stage's model config; a single-stage thinker unless overridden."""
    defaults = dict(
        model_stage="thinker",
        stage_id=0,
        worker_type="ar",
        async_chunk=False,
        requires_full_payload_input=False,
        custom_process_next_stage_input_func=None,
        stage_connector_config=None,
        use_v2_model_runner=True,
        supports_native_mrv2_data_plane=True,
    )
    return SimpleNamespace(**{**defaults, **fields})


def _new_request(
    req_id: str, additional_information: Any = None, external_req_id: str | None = None
) -> OmniNewRequestData:
    return OmniNewRequestData(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=[],
        sampling_params=SamplingParams(stop_token_ids=[_CODEC_EOS_TOKEN_ID]),
        pooling_params=None,
        block_ids=([],),
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=[1, 2, 3],
        external_req_id=external_req_id,
        additional_information=additional_information,
    )


def _step(num_tokens: int = 0, **fields: Any) -> OmniSchedulerOutput:
    """One scheduler step; schedules no tokens unless ``num_tokens`` is set."""
    return dataclasses.replace(
        OmniSchedulerOutput.make_empty(),
        total_num_scheduled_tokens=num_tokens,
        **fields,
    )


@pytest.fixture
def data_plane(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace the data plane the adapter composes with a spec'd recorder."""
    plane = create_autospec(OmniRunnerDataPlane, instance=True, spec_set=True)
    monkeypatch.setattr(
        omni_data_plane_adapter, "OmniRunnerDataPlane", Mock(return_value=plane)
    )
    return plane


def _adapter(**config_fields: Any) -> OmniDataPlaneAdapter:
    model_config = _stage_config(**config_fields)
    return OmniDataPlaneAdapter(
        SimpleNamespace(model_config=model_config), model_config
    )


@pytest.mark.parametrize("async_chunk", [False, True], ids=["full_payload", "chunk"])
def test_begin_step_registers_requests_and_keeps_their_info(
    data_plane: Mock, async_chunk: bool
) -> None:
    adapter = _adapter(async_chunk=async_chunk)
    request = _new_request("req", {"speaker": "vivian"})
    warmup = _new_request("_warmup_0", {"speaker": "ignored"})
    receiver = OmniChunkRecvHandle(request_id="parked", external_req_id="external")
    step = _step(
        num_tokens=3,
        scheduled_new_reqs=[request, warmup],
        pending_input_registrations=[receiver],
    )

    adapter.begin_step(step)

    # Chunks reach the scheduler from the receiver thread; only full payloads
    # are collected on the model thread.
    collected = [] if async_chunk else [call.recv_full_payload_inputs(step)]
    assert data_plane.mock_calls == [
        call.register_request(request),
        call.register_receivers([receiver]),
        *collected,
    ]
    assert adapter.req_additional_info == {"req": {"speaker": "vivian"}}


def test_begin_step_keeps_info_of_a_request_scheduled_as_new_again(
    data_plane: Mock,
) -> None:
    adapter = _adapter()
    adapter.begin_step(_step(scheduled_new_reqs=[_new_request("req", {"turn": 1})]))
    held = adapter.req_additional_info["req"]

    # A preempted request comes back through scheduled_new_reqs.
    adapter.begin_step(_step(scheduled_new_reqs=[_new_request("req", {"turn": 2})]))

    assert adapter.req_additional_info["req"] is held
    assert held == {"turn": 1}


def test_begin_step_lets_a_request_go_before_its_id_registers_again(
    data_plane: Mock,
) -> None:
    adapter = _adapter()
    adapter.begin_step(_step(scheduled_new_reqs=[_new_request("req", {"turn": 1})]))
    data_plane.reset_mock()
    resubmitted = _new_request("req", {"turn": 2})
    step = _step(
        num_tokens=3,
        scheduled_new_reqs=[resubmitted],
        finished_req_ids={"req", "other"},
    )

    adapter.begin_step(step)

    # The data plane ignores a registration for an ID it still holds, so the
    # aborted request goes first, after the outputs still queued for it.
    assert data_plane.mock_calls == [
        call.drain_outputs(),
        call.abort_requests({"req"}),
        call.register_request(resubmitted),
        call.register_receivers([]),
        call.recv_full_payload_inputs(step),
        call.abort_requests({"other"}),
    ]
    assert adapter.req_additional_info == {"req": {"turn": 2}}


def test_begin_step_completes_ended_requests_and_aborts_the_rest(
    data_plane: Mock,
) -> None:
    adapter = _adapter()
    adapter.begin_step(
        _step(
            scheduled_new_reqs=[
                _new_request(req_id, {"id": req_id})
                for req_id in ("ended", "aborted", "discarded", "running")
            ]
        )
    )
    data_plane.reset_mock()

    # The scheduler lists a discarded request as terminal too; its payload
    # must not reach the next stage.
    adapter.begin_step(
        _step(
            finished_req_ids={"ended", "aborted", "discarded"},
            data_plane_terminal_req_ids={"ended", "discarded"},
            discarded_req_ids={"discarded"},
        )
    )

    data_plane.request_terminal.assert_called_once_with({"ended"})
    data_plane.abort_requests.assert_called_once_with({"aborted", "discarded"})
    assert adapter.req_additional_info == {"running": {"id": "running"}}


def test_begin_step_applies_a_step_once(data_plane: Mock) -> None:
    adapter = _adapter()
    step = _step(finished_req_ids={"req"})

    adapter.begin_step(step)
    adapter.begin_step(step)
    adapter.build_idle_output(step)

    data_plane.abort_requests.assert_called_once_with({"req"})
    data_plane.recv_full_payload_inputs.assert_called_once_with(step)


def test_publish_step_outputs_holds_requests_until_their_output_is_sent(
    data_plane: Mock,
) -> None:
    adapter = _adapter()
    adapter.begin_step(_step(scheduled_new_reqs=[_new_request("done", {"a": 1})]))
    data_plane.reset_mock()
    signals = OmniConnectorOutput(stage_recv_req_ids={"parked"})
    data_plane.get_omni_connector_output.return_value = signals
    payloads = [{"codes": {"audio": torch.ones(1, 4)}}, None]

    published = adapter.publish_step_outputs(
        ["req", "done"], [[11], [_CODEC_EOS_TOKEN_ID]], payloads, {"done"}
    )

    # The reservation keeps a request alive until its queued output is sent,
    # so the completion requested right after cannot overtake it.
    assert data_plane.mock_calls == [
        call.reserve_outputs(["req", "done"]),
        call.enqueue_outputs(
            req_ids=["req", "done"],
            inter_stage_outputs=payloads,
            sampled_token_ids=[[11], [_CODEC_EOS_TOKEN_ID]],
        ),
        call.request_terminal({"done"}),
        call.get_omni_connector_output(),
    ]
    assert published is signals
    assert adapter.req_additional_info == {}


def test_build_idle_output_attaches_connector_signals(data_plane: Mock) -> None:
    adapter = _adapter()
    receiver = OmniChunkRecvHandle(request_id="parked", external_req_id="external")
    step = _step(pending_input_registrations=[receiver])
    signalled = Mock()
    data_plane.attach_omni_connector_output.return_value = signalled

    assert adapter.build_idle_output(step) is signalled

    # A step without tokens still hands over receivers to register, and the
    # shared empty output is what the data plane attaches its signals to.
    data_plane.register_receivers.assert_called_once_with([receiver])
    (attached_to,) = data_plane.attach_omni_connector_output.call_args.args
    assert attached_to is EMPTY_MODEL_RUNNER_OUTPUT

    # With a KV transfer group TPUModelRunner returns the connector's output.
    kv_connector_output = ModelRunnerOutput(req_ids=[])
    adapter.build_idle_output(_step(), kv_connector_output)
    (attached_to,) = data_plane.attach_omni_connector_output.call_args.args
    assert attached_to is kv_connector_output
