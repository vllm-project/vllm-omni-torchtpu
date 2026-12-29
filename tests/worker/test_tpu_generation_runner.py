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
"""CPU contracts for the TPU generation worker and Code2Wav execution."""

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec, patch

import pytest
import torch
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm_omni.core.sched.output import OmniNewRequestData
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav import (
    Qwen3TTSCode2Wav,
)
from vllm_omni.outputs import OmniConnectorOutput, OmniModelRunnerOutput
from vllm_omni.worker.omni_connector_validation import validate_worker_omni_connector
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

from tests.worker.test_tpu_ar_worker import (
    _fake_runner_init,
    _make_omni_vllm_config,
)
from vllm_omni_torchtpu.platform import OmniTpuPlatform
from vllm_omni_torchtpu.worker.omni_data_plane_adapter import OmniDataPlaneAdapter
from vllm_omni_torchtpu.worker.tpu_generation_model_runner import (
    TPUGenerationModelRunner,
)
from vllm_omni_torchtpu.worker.tpu_generation_worker import TPUGenerationWorker
from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner


def _step(**prompts: list[int]) -> SchedulerOutput:
    step = SchedulerOutput.make_empty()
    for req_id, ids in prompts.items():
        step.scheduled_new_reqs.append(
            OmniNewRequestData(
                req_id=req_id,
                prompt_token_ids=ids,
                prefill_token_ids=ids,
                mm_features=[],
                sampling_params=None,
                pooling_params=None,
                block_ids=(),
                num_computed_tokens=0,
                lora_request=None,
            )
        )
        step.num_scheduled_tokens[req_id] = len(ids)
        step.total_num_scheduled_tokens += len(ids)
    return step


@pytest.fixture
def runner():
    r = TPUGenerationModelRunner.__new__(TPUGenerationModelRunner)
    cfg = _make_omni_vllm_config()
    r.device = torch.device("cpu")
    r.vllm_config = cfg
    r.model_config = cfg.model_config
    r.stage_id = 1
    r.model_stage = "code2wav"
    r.speculative_config = None
    r.enforce_eager = True
    r.data_plane_adapter = None
    r._generation_step = None
    r.model = Mock(spec=Qwen3TTSCode2Wav)
    return r


def test_generation_worker_wiring():
    path = OmniTpuPlatform.get_omni_generation_worker_cls()
    assert resolve_obj_by_qualname(path) is TPUGenerationWorker
    assert TPUGenerationWorker.model_runner_cls is TPUGenerationModelRunner
    validate_worker_omni_connector(TPUGenerationWorker, required=True)


@pytest.mark.parametrize(
    ("config_kwargs", "match"),
    [
        ({"async_chunk": True}, "async_chunk"),
        ({"speculative_config": SimpleNamespace()}, "speculative"),
        ({"async_scheduling": True}, "async_scheduling"),
        ({"parallel_kwargs": {"tensor_parallel_size": 2}}, "tensor_parallel_size"),
        ({"parallel_kwargs": {"pipeline_parallel_size": 2}}, "pipeline_parallel_size"),
        ({"parallel_kwargs": {"data_parallel_size": 2}}, "data_parallel_size"),
        (
            {"parallel_kwargs": {"prefill_context_parallel_size": 2}},
            "prefill_context_parallel_size",
        ),
        (
            {
                "parallel_kwargs": {
                    "tensor_parallel_size": 2,
                    "decode_context_parallel_size": 2,
                }
            },
            "decode_context_parallel_size",
        ),
        (
            {
                "max_num_seqs": 2,
                "max_model_len": 2048,
                "max_num_batched_tokens": 2048,
            },
            "max_num_seqs=2.*max_model_len=2048.*max_num_batched_tokens=2048",
        ),
        (
            {
                "max_num_seqs": 1,
                "max_model_len": 1024,
                "max_num_batched_tokens": 2048,
                "max_num_scheduled_tokens": 512,
            },
            "max_num_seqs=1.*max_model_len=1024.*max_num_scheduled_tokens=512",
        ),
    ],
)
def test_init_rejects_unsupported_config(
    monkeypatch: pytest.MonkeyPatch, config_kwargs: dict, match: str
):
    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_runner_init)
    with pytest.raises(NotImplementedError, match=match):
        TPUGenerationModelRunner(
            _make_omni_vllm_config(**config_kwargs), torch.device("cpu")
        )


def test_init_logs_once_when_enforce_eager_is_false(monkeypatch: pytest.MonkeyPatch):
    def _init_non_eager(self, vc, device, **kwargs):
        _fake_runner_init(self, vc, device, **kwargs)
        self.enforce_eager = False

    monkeypatch.setattr(TPUModelRunner, "__init__", _init_non_eager)
    with patch(
        "vllm_omni_torchtpu.worker.tpu_generation_model_runner.logger.info_once",
        create=True,
    ) as info_once:
        TPUGenerationModelRunner(_make_omni_vllm_config(), torch.device("cpu"))
    info_once.assert_called_once()
    msg = info_once.call_args.args[0] % info_once.call_args.args[1:]
    assert "enforce_eager=False" in msg


def test_load_model_accepts_code2wav(runner):
    runner.get_model = lambda: Qwen3TTSCode2Wav.__new__(Qwen3TTSCode2Wav)
    with patch.object(OmniTPUModelRunner, "load_model") as load:
        runner.load_model()
    load.assert_called_once_with()


def test_load_model_rejects_non_code2wav(runner):
    runner.get_model = lambda: object()
    with (
        patch.object(OmniTPUModelRunner, "load_model"),
        pytest.raises(
            NotImplementedError,
            match="only Qwen3TTSCode2Wav.*not supported on TPU yet",
        ),
    ):
        runner.load_model()


@pytest.mark.parametrize(
    ("kv_groups", "kernel_block_sizes", "should_call_parent"),
    [
        ([], [], False),
        ([Mock()], [16], True),
    ],
    ids=["empty_kv_groups", "nonempty_kv_groups"],
)
def test_may_reinitialize_input_batch(
    runner, kv_groups, kernel_block_sizes, should_call_parent
):
    kv_config = KVCacheConfig(
        num_blocks=len(kv_groups),
        kv_cache_tensors=[],
        kv_cache_groups=kv_groups,
    )
    with patch.object(OmniTPUModelRunner, "may_reinitialize_input_batch") as parent:
        runner.may_reinitialize_input_batch(
            kv_config, kernel_block_sizes=kernel_block_sizes
        )
    if should_call_parent:
        parent.assert_called_once_with(kv_config, kernel_block_sizes)
    else:
        parent.assert_not_called()


def test_single_request_is_not_bucket_padded_or_sampled(runner):
    ids = list(range(48))
    audio = torch.arange(5, dtype=torch.float32)
    runner.model.return_value = OmniOutput(
        text_hidden_states=None,
        multimodal_outputs={"model_outputs": [audio], "sr": [24000]},
    )
    step = _step(a=ids)
    step.finished_req_ids = {"old"}
    assert runner.execute_model(step) is None
    runner.model.on_requests_finished.assert_called_once_with({"old"})
    inputs = runner.model.call_args.kwargs
    assert inputs["input_ids"].tolist() == ids
    assert inputs["seq_token_counts"] == [48]
    assert inputs["request_ids"] == ["a"]
    with pytest.raises(RuntimeError, match="sample_tokens"):
        runner.execute_model(step)

    output = runner.sample_tokens()
    assert output.req_ids == ["a"]
    assert output.sampled_token_ids == [[]]
    assert output.sampled_token_ids_materialized
    assert output.pooler_output is None
    torch.testing.assert_close(output.multimodal_outputs[0]["model_outputs"], audio)
    assert output.multimodal_outputs[0]["sr"].item() == 24000
    assert runner.sample_tokens() is None


def test_full_payload_merge_precedence_and_publish(runner):
    step = _step(a=[0, 0])
    step.scheduled_new_reqs[0].additional_information = {
        "meta": {"from_info": 1, "shared": "info"}
    }
    step.scheduled_new_reqs[0].model_intermediate_buffer = {
        "meta": {"from_inline": 2, "shared": "inline"},
        "codes": {"audio": torch.tensor([1])},
    }
    adapter = runner.data_plane_adapter = create_autospec(
        OmniDataPlaneAdapter, instance=True
    )
    codes = torch.tensor([8, 9])
    adapter.pop_received_payload.return_value = {
        "codes": {"audio": codes},
        "meta": {"from_recv": 3, "shared": "recv"},
    }
    signals = OmniConnectorOutput(stage_recv_req_ids={"next"})
    adapter.publish_step_outputs.return_value = signals
    wave = torch.ones(2)
    runner.model.return_value = OmniOutput(
        text_hidden_states=None,
        multimodal_outputs={"model_outputs": [wave], "sr": [24000]},
    )

    assert runner.execute_model(step) is None
    adapter.begin_step.assert_called_once_with(step)
    buf = runner.model.call_args.kwargs["model_intermediate_buffer"][0]
    assert runner.model.call_args.kwargs["runtime_additional_information"] == [buf]
    assert buf["codes"]["audio"] is codes
    assert buf["meta"] == {
        "from_info": 1,
        "from_inline": 2,
        "from_recv": 3,
        "shared": "recv",
    }
    output = runner.sample_tokens()
    torch.testing.assert_close(output.multimodal_outputs[0]["model_outputs"], wave)
    assert output.omni_connector_output is signals
    adapter.publish_step_outputs.assert_called_once_with(
        req_ids=["a"],
        sampled_token_ids=[[]],
        multimodal_outputs=output.multimodal_outputs,
    )


@pytest.mark.parametrize(
    "payload", [None, {"codes": {}}, {"codes": {"audio": torch.empty(0)}}]
)
def test_required_payload_cannot_fall_back_to_prompt_zeros(runner, payload):
    runner.model_config = _make_omni_vllm_config(
        requires_full_payload_input=True
    ).model_config
    runner.data_plane_adapter = create_autospec(OmniDataPlaneAdapter, instance=True)
    runner.data_plane_adapter.pop_received_payload.return_value = payload
    with pytest.raises(ValueError, match="codes.audio"):
        runner.execute_model(_step(a=[0] * 16))
    runner.model.assert_not_called()


def test_audio_codes_in_serialized_additional_information_accepted(runner):
    runner.model_config = _make_omni_vllm_config(
        requires_full_payload_input=True
    ).model_config
    step = _step(a=[])
    step.num_scheduled_tokens["a"] = step.total_num_scheduled_tokens = 1
    step.scheduled_new_reqs[
        0
    ].additional_information = serialize_additional_information(
        {"codes": {"audio": torch.tensor([4, 5])}}
    )
    runner.model.return_value = OmniOutput(
        text_hidden_states=None, multimodal_outputs={}
    )
    runner.execute_model(step)
    assert runner.model.call_args.kwargs["input_ids"].tolist() == [0]
    codes = runner.model.call_args.kwargs["model_intermediate_buffer"][0]["codes"][
        "audio"
    ]
    torch.testing.assert_close(codes, torch.tensor([4, 5]))


@pytest.mark.parametrize("inline", [True, False])
def test_empty_prompt_uses_one_scheduled_slot_with_audio_codes(runner, inline):
    runner.model_config = _make_omni_vllm_config(
        requires_full_payload_input=True
    ).model_config
    step = _step(a=[])
    step.num_scheduled_tokens["a"] = step.total_num_scheduled_tokens = 1
    payload = {"codes": {"audio": list(range(16))}}
    adapter = runner.data_plane_adapter = create_autospec(
        OmniDataPlaneAdapter, instance=True
    )
    if inline:
        step.scheduled_new_reqs[0].model_intermediate_buffer = payload
    adapter.pop_received_payload.return_value = None if inline else payload
    runner.model.return_value = OmniOutput(
        text_hidden_states=None, multimodal_outputs={}
    )
    runner.execute_model(step)
    inputs = runner.model.call_args.kwargs
    assert inputs["input_ids"].tolist() == [0]
    assert inputs["seq_token_counts"] == [1]
    assert inputs["model_intermediate_buffer"] == [payload]
    assert step.scheduled_new_reqs[0].prompt_token_ids == []


def test_empty_prompt_without_audio_codes_rejected(runner):
    step = _step(a=[])
    step.num_scheduled_tokens["a"] = step.total_num_scheduled_tokens = 1
    with pytest.raises(ValueError, match="complete prompt"):
        runner.execute_model(step)
    runner.model.assert_not_called()


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        ("non_new_request", "OmniNewRequestData"),
        ("partial_prompt", "complete prompt"),
    ],
)
def test_invalid_request_rejected(runner, kind, match):
    if kind == "non_new_request":
        step = _step()
        step.num_scheduled_tokens = {"missing": 2}
        step.total_num_scheduled_tokens = 2
    else:
        step = _step(a=[1, 2, 3])
        step.num_scheduled_tokens["a"] = step.total_num_scheduled_tokens = 2
    with pytest.raises(ValueError, match=match):
        runner.execute_model(step)
    runner.model.assert_not_called()


def test_idle_step_without_adapter_does_not_run_forward(runner):
    output = runner.execute_model(_step())
    assert output.req_ids == []
    assert output.sampled_token_ids == []
    assert output.sampled_token_ids_materialized
    runner.model.assert_not_called()
    assert runner.sample_tokens() is None


def test_idle_step_cleans_up_and_reports_connector_readiness(runner):
    step = _step()
    step.finished_req_ids = {"aborted"}
    adapter = runner.data_plane_adapter = create_autospec(
        OmniDataPlaneAdapter, instance=True
    )
    signals = OmniConnectorOutput(stage_recv_req_ids={"ready"})
    adapter.build_idle_output.return_value = OmniModelRunnerOutput(
        req_ids=[], omni_connector_output=signals
    )
    output = runner.execute_model(step)
    runner.model.on_requests_finished.assert_called_once_with({"aborted"})
    runner.model.assert_not_called()
    adapter.build_idle_output.assert_called_once_with(step)
    assert output.omni_connector_output is signals


def test_eager_startup_skips_lm_profile_and_bucket_capture(runner):
    runner.profile_run(256)
    runner.capture_model()
    runner.model.assert_not_called()
    runner.model.capture_auxiliary_graphs.assert_called_once_with()
