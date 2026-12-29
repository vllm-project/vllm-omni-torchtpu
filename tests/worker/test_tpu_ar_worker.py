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
"""Unit tests for src/vllm_omni_torchtpu/worker/base.py and tpu_ar_worker.py."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config import ParallelConfig
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm_omni.config import OmniModelConfig
from vllm_omni.worker.mixins import OmniWorkerMixin
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.worker.tpu_worker import TPUWorker

from vllm_omni_torchtpu.platform import OmniTpuPlatform
from vllm_omni_torchtpu.worker.base import OmniTPUWorkerBase
from vllm_omni_torchtpu.worker.tpu_ar_model_runner import TPUARModelRunner
from vllm_omni_torchtpu.worker.tpu_ar_worker import TPUARWorker
from vllm_omni_torchtpu.worker.tpu_generation_model_runner import (
    TPUGenerationModelRunner,
)
from vllm_omni_torchtpu.worker.tpu_generation_worker import TPUGenerationWorker


def test_tpu_ar_worker_wiring():
    assert resolve_obj_by_qualname(OmniTpuPlatform.get_omni_ar_worker_cls()) is (
        TPUARWorker
    )
    assert TPUARWorker.__bases__ == (OmniWorkerMixin, OmniTPUWorkerBase)
    assert issubclass(OmniTPUWorkerBase, TPUWorker)
    assert TPUARWorker.model_runner_cls is TPUARModelRunner


@pytest.mark.parametrize(
    "worker_cls",
    [OmniTPUWorkerBase, TPUARWorker, TPUGenerationWorker],
    ids=["base", "ar_worker", "generation_worker"],
)
@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("handle_sleep_task", ({"task_id": 1, "level": 1},)),
        ("handle_wake_task", ({"task_id": 2},)),
        ("encoder_loaded", ()),
    ],
)
def test_worker_base_refuses_unimplemented_orchestrator_hooks(worker_cls, method, args):
    """Refuse unimplemented hooks; replace with functional tests once implemented."""
    worker = worker_cls.__new__(worker_cls)
    with pytest.raises(NotImplementedError, match="TPU"):
        getattr(worker, method)(*args)


@pytest.mark.parametrize(
    ("rank", "model", "expected"),
    [
        (1, None, None),
        (0, SimpleNamespace(), None),
        (0, SimpleNamespace(get_stage_post_warmup_memory_stats=lambda: None), None),
        (
            0,
            SimpleNamespace(
                get_stage_post_warmup_memory_stats=lambda: SimpleNamespace(
                    allocated_bytes=1234, reserved_bytes=5678
                )
            ),
            {"allocated_bytes": 1234, "reserved_bytes": 5678},
        ),
    ],
    ids=["non_rank_zero", "no_model_hook", "hook_returns_none", "hook_returns_stats"],
)
def test_get_stage_post_warmup_memory_stats(rank, model, expected):
    worker = TPUARWorker.__new__(TPUARWorker)
    worker.rank = rank
    if model is not None:
        worker.model_runner = SimpleNamespace(get_model=lambda: model)
    assert worker.get_stage_post_warmup_memory_stats() == expected


def _fake_worker_base_init(
    self,
    vllm_config,
    local_rank,
    rank,
    distributed_init_method,
    is_driver_worker=False,
):
    self.vllm_config = vllm_config
    self.model_config = vllm_config.model_config
    self.cache_config = vllm_config.cache_config
    self.parallel_config = vllm_config.parallel_config
    self.compilation_config = vllm_config.compilation_config
    self.local_rank = local_rank
    self.rank = rank
    self.distributed_init_method = distributed_init_method
    self.is_driver_worker = is_driver_worker


def _fake_runner_init(self, vllm_config, device, **kwargs):
    self.vllm_config = vllm_config
    self.model_config = vllm_config.model_config
    self.speculative_config = vllm_config.speculative_config
    self.enforce_eager = True
    self.device = device


def _make_omni_vllm_config(
    *,
    model_stage: str = "code2wav",
    stage_id: int = 1,
    async_chunk: bool = False,
    requires_full_payload_input: bool = False,
    max_model_len: int = 1024,
    max_num_seqs: int = 1,
    max_num_batched_tokens: int = 1024,
    max_num_scheduled_tokens: int | None = None,
    async_scheduling: bool = False,
    speculative_config=None,
    parallel_kwargs: dict[str, int] | None = None,
) -> SimpleNamespace:
    model_config = OmniModelConfig.__new__(OmniModelConfig)
    for name, value in {
        "dtype": torch.bfloat16,
        "model_stage": model_stage,
        "stage_id": stage_id,
        "async_chunk": async_chunk,
        "max_model_len": max_model_len,
        "requires_full_payload_input": requires_full_payload_input,
        "custom_process_next_stage_input_func": None,
        "stage_connector_config": None,
    }.items():
        object.__setattr__(model_config, name, value)

    return SimpleNamespace(
        model_config=model_config,
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=ParallelConfig(**(parallel_kwargs or {})),
        scheduler_config=SimpleNamespace(
            async_scheduling=async_scheduling,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_scheduled_tokens=max_num_scheduled_tokens,
        ),
        compilation_config=SimpleNamespace(compile_ranges_endpoints=[]),
        profiler_config=SimpleNamespace(torch_profiler_dir=None),
        speculative_config=speculative_config,
        additional_config={},
    )


@pytest.mark.parametrize(
    ("worker_cls", "runner_cls", "model_stage", "stage_id"),
    [
        (TPUARWorker, TPUARModelRunner, "thinker", 0),
        (TPUGenerationWorker, TPUGenerationModelRunner, "code2wav", 1),
    ],
    ids=["ar_worker", "generation_worker"],
)
def test_omni_worker_init_device_builds_model_runner(
    monkeypatch: pytest.MonkeyPatch,
    worker_cls: type[OmniTPUWorkerBase],
    runner_cls: type,
    model_stage: str,
    stage_id: int,
) -> None:
    vllm_config = _make_omni_vllm_config(model_stage=model_stage, stage_id=stage_id)

    monkeypatch.setattr("vllm_torchtpu.patch_registry.apply", lambda *_, **__: None)
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.WorkerBase.__init__",
        _fake_worker_base_init,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.init_distributed_environment",
        lambda **_: None,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.ensure_model_parallel_initialized",
        lambda **_: None,
    )
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.worker.tpu_worker.vllm_utils.report_usage_stats",
        lambda *_: None,
    )
    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_runner_init)

    worker = worker_cls(
        vllm_config=vllm_config,
        local_rank=0,
        rank=0,
        distributed_init_method="tcp://127.0.0.1:29500",
        is_driver_worker=True,
    )
    worker.devices = [torch.device("cpu")]
    with patch.dict(os.environ):
        worker.init_device()

    assert isinstance(worker.model_runner, runner_cls)
    assert (worker.model_runner.model_stage, worker.model_runner.stage_id) == (
        model_stage,
        stage_id,
    )
