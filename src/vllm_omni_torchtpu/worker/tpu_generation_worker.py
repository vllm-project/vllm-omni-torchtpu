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
"""TPU worker for non-autoregressive generation vLLM-Omni stages."""

from vllm_omni.worker.mixins import OmniWorkerMixin

from vllm_omni_torchtpu.worker.base import OmniTPUWorkerBase
from vllm_omni_torchtpu.worker.tpu_generation_model_runner import (
    TPUGenerationModelRunner,
)


class TPUGenerationWorker(OmniWorkerMixin, OmniTPUWorkerBase):
    """TPU worker for ``LLM_GENERATION`` stages (e.g. Code2Wav).

    Counterpart of ``GPUGenerationWorker`` in
    ``vllm_omni/worker/gpu_generation_worker.py``. Selected by
    ``OmniTpuPlatform.get_omni_generation_worker_cls``. Inherits TPU device
    initialization and lifecycle from ``OmniTPUWorkerBase`` and swaps in
    ``TPUGenerationModelRunner``, which skips KV-cache allocation, profiling,
    and token sampling.
    """

    model_runner_cls = TPUGenerationModelRunner
