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
"""Inter-stage data plane of a TPU Omni runner, keyed by request ID."""

from collections.abc import Iterable
from typing import Any

from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm_omni.core.sched.output import OmniSchedulerOutput
from vllm_omni.outputs import OmniConnectorOutput
from vllm_omni.worker_v2.model_states.intermediate_buffer import (
    _resolve_additional_information,
)
from vllm_omni.worker_v2.omni_data_plane import OmniRunnerDataPlane
from vllm_omni.worker_v2.warmup import is_warmup_request


class OmniDataPlaneAdapter:
    """Drives vLLM-Omni's ``OmniRunnerDataPlane`` from a TPU runner.

    vLLM-Omni's Model Runner V2 (``OmniGPUModelRunner``) owns the transport
    between pipeline stages: it registers requests, receives the payload the
    previous stage sent, publishes this stage's outputs and reports connector
    readiness back to the scheduler. The TPU runners are built on vLLM's runner
    instead, so they compose the same GPU-free data plane through this adapter
    and call it at the points where ``OmniGPUModelRunner`` calls its own.

    Everything is keyed by request ID. A row index in the TPU input batch is
    reused as soon as its request finishes, so it cannot identify a request
    across steps.

    Create one only for a stage that ``needs_omni_connector``: the data plane
    opens the stage connector and starts its transport threads on construction.
    """

    def __init__(self, vllm_config: Any, model_config: Any) -> None:
        self.data_plane = OmniRunnerDataPlane(vllm_config, model_config)
        # Decoded ``additional_information`` of every live request. vLLM's
        # runner has no slot for it; the stage hooks read it from here.
        self.req_additional_info: dict[str, dict[str, Any]] = {}
        self._async_chunk = bool(getattr(model_config, "async_chunk", False))
        self._begun_step: OmniSchedulerOutput | None = None
        self._closed = False

    def begin_step(self, scheduler_output: OmniSchedulerOutput) -> None:
        """Apply one scheduler step's request lifecycle, once per step.

        Runs on every step, in the order of
        ``OmniGPUModelRunner._prepare_native_data_plane``: a step that
        schedules no tokens can still be the only one that reports a request
        as finished or hands over a receiver to register.
        """
        if scheduler_output is self._begun_step:
            return
        self._begun_step = scheduler_output
        finished = scheduler_output.finished_req_ids
        # The scheduler lists the requests that ended on their own; every
        # other finished request was aborted, errored or ignored.
        terminal = (
            scheduler_output.data_plane_terminal_req_ids
            - scheduler_output.discarded_req_ids
        )
        # A request ID can finish and be scheduled as new again in one step.
        # The data plane keeps what it holds for an ID it is asked to register
        # again (a preempted request comes back that way), so the old request
        # has to be gone before the new one registers.
        resubmitted = finished & {
            new_req.req_id for new_req in scheduler_output.scheduled_new_reqs
        }
        if resubmitted:
            # An output of the old request that is still queued would otherwise
            # be taken for one of the new request.
            self.data_plane.drain_outputs()
            self.complete_or_abort_requests(
                resubmitted, terminal_req_ids=terminal & resubmitted
            )
        self.register_requests_and_receive_inputs(scheduler_output)
        self.complete_or_abort_requests(
            finished - resubmitted, terminal_req_ids=terminal - resubmitted
        )

    def register_requests_and_receive_inputs(
        self, scheduler_output: OmniSchedulerOutput
    ) -> None:
        """Register new requests and receivers, then receive pending inputs.

        Keeps each new request's ``additional_information``. Without
        ``async_chunk`` it also receives the full payloads that the previous
        stage sent.
        """
        for new_req in scheduler_output.scheduled_new_reqs:
            req_id = new_req.req_id
            if is_warmup_request(req_id):
                continue
            # A preempted request is scheduled as new again; like the data
            # plane, keep what is already held for it.
            if req_id not in self.req_additional_info:
                self.req_additional_info[req_id] = _resolve_additional_information(
                    getattr(new_req, "additional_information", None)
                )
            self.data_plane.register_request(new_req)
        self.data_plane.register_receivers(scheduler_output.pending_input_registrations)
        if not self._async_chunk:
            self.data_plane.recv_full_payload_inputs(scheduler_output)

    def complete_or_abort_requests(
        self,
        finished_req_ids: Iterable[str],
        *,
        terminal_req_ids: Iterable[str] = (),
    ) -> None:
        """Complete or abort finished requests and drop what is held for them.

        ``terminal_req_ids`` are the requests that ended on their own: the
        data plane sends what it accumulated for them to the next stage, after
        the outputs already published for them. Every other ID in
        ``finished_req_ids`` is aborted, which discards its pending payload.
        Both are no-ops for a request the data plane already let go.
        """
        terminal = set(terminal_req_ids)
        finished = set(finished_req_ids)
        aborted = finished - terminal
        if terminal:
            self.data_plane.request_terminal(terminal)
        if aborted:
            self.data_plane.abort_requests(aborted)
        for req_id in finished | terminal:
            self.req_additional_info.pop(req_id, None)

    def pop_received_payload(self, req_id: str) -> Any:
        """Hand over the payload the previous stage sent for ``req_id``.

        Returns None when nothing new arrived since the last call.
        """
        return self.data_plane.pop_local_stage_payload(req_id)

    def publish_step_outputs(
        self,
        req_ids: list[str],
        sampled_token_ids: list[list[int]] | None,
        multimodal_outputs: list[dict[str, Any] | None] | None,
        finished_req_ids: Iterable[str] | None = None,
    ) -> OmniConnectorOutput:
        """Publish one model step's outputs for the next stage.

        ``sampled_token_ids`` and ``multimodal_outputs`` hold one entry per
        request, in the order of ``req_ids``; the token IDs must already be
        host lists. The data plane sends from its own thread. Without
        ``async_chunk`` it accumulates the per-step payloads and sends them
        once, when the request completes.

        ``finished_req_ids`` completes requests the caller knows have ended.
        ``begin_step`` already does that from the scheduler output, and only
        it can tell an aborted request from one that ended on its own, so a
        runner whose steps go through ``begin_step`` need not pass any.

        Returns the connector signals to attach to the step's runner output as
        ``omni_connector_output``.
        """
        self.data_plane.reserve_outputs(req_ids)
        self.data_plane.enqueue_outputs(
            req_ids=req_ids,
            inter_stage_outputs=multimodal_outputs,
            sampled_token_ids=sampled_token_ids,
        )
        finished = set(finished_req_ids or ())
        if finished:
            self.complete_or_abort_requests(finished, terminal_req_ids=finished)
        return self.data_plane.get_omni_connector_output()

    def build_idle_output(
        self,
        scheduler_output: OmniSchedulerOutput,
        base_output: ModelRunnerOutput | None = None,
    ) -> ModelRunnerOutput:
        """Return the runner output for a step that scheduled no tokens.

        Such a step runs no model, but its output still has a job: the
        scheduler learns that the previous stage's payload arrived only from
        the connector signals on a runner output. A request that waits for
        that payload gets no tokens until the scheduler sees the signal, so
        the bare ``EMPTY_MODEL_RUNNER_OUTPUT`` would leave it parked for good.

        ``base_output`` is what the runner would have returned (the empty
        output by default). It comes back unchanged when the connector has
        nothing to report, and as a copy carrying ``omni_connector_output``
        otherwise.
        """
        self.begin_step(scheduler_output)
        if base_output is None:
            base_output = EMPTY_MODEL_RUNNER_OUTPUT
        return self.data_plane.attach_omni_connector_output(base_output)

    def release_shm_resources(self, request_ids: list[str]) -> int:
        """Unlink shared-memory segments no stage consumed; return the count."""
        return self.data_plane.release_shm_resources(request_ids)

    def shutdown(self) -> None:
        """Drain pending outputs and close the connector and its threads."""
        if self._closed:
            return
        self._closed = True
        self._begun_step = None
        self.req_additional_info.clear()
        self.data_plane.close()
