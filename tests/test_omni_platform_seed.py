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
"""CPU tests: vLLM-Omni AR stage requests may carry a sampling seed.

GLM-Image's deploy config sets ``seed: 42`` in the AR stage's default sampling
params, so the Omni TPU platform must accept RANDOM_SEED requests that the LLM
TPU platform rejects.
"""

import pytest
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams, SamplingType
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

from vllm_omni_torchtpu import register_omni_tpu_platform
from vllm_omni_torchtpu.patches import (
    _VALIDATE_REQUEST_PATCHED,
    _patch_tpu_platform_validate_request,
    apply_omni_tpu_patches,
)
from vllm_omni_torchtpu.platform import _ORIG_TPU_VALIDATE_REQUEST, OmniTpuPlatform


@pytest.fixture(autouse=True)
def _restore_tpu_validate_request(monkeypatch):
    """Start and finish each test with the unpatched LLM TpuPlatform hook."""
    monkeypatch.setattr(
        TpuPlatform, "validate_request", classmethod(_ORIG_TPU_VALIDATE_REQUEST)
    )
    apply_omni_tpu_patches.cache_clear()


def test_seeded_sampling_is_random_seed_type():
    params = SamplingParams(temperature=0.9, top_p=0.75, seed=42)
    assert params.sampling_type == SamplingType.RANDOM_SEED


def test_llm_platform_still_rejects_seeded_requests():
    seeded = SamplingParams(temperature=0.9, seed=42)
    assert not getattr(
        TpuPlatform.validate_request.__func__, _VALIDATE_REQUEST_PATCHED, False
    )
    with pytest.raises(ValueError, match="per-request seed"):
        TpuPlatform.validate_request(None, seeded)
    with pytest.raises(ValueError, match="per-request seed"):
        current_platform.validate_request(None, seeded)


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(temperature=0.9, top_p=0.75, top_k=16512, seed=42),
        SamplingParams(temperature=0.9),
        SamplingParams(temperature=0.0, seed=42),
    ],
)
def test_omni_platform_accepts_seeded_random_and_greedy(params):
    OmniTpuPlatform.validate_request(None, params)


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(temperature=0.9, top_p=0.75, top_k=16512, seed=42),
        SamplingParams(temperature=0.9),
        SamplingParams(temperature=0.0, seed=42),
    ],
)
def test_omni_active_patches_current_platform_validate_request(params):
    # InputProcessor.process_inputs in MainProcess calls
    # vllm.platforms.current_platform.validate_request, where current_platform
    # is a TpuPlatform instance. Activating OmniTpuPlatform patches
    # TpuPlatform.validate_request so RANDOM_SEED is accepted there.
    OmniTpuPlatform()
    assert getattr(
        TpuPlatform.validate_request.__func__, _VALIDATE_REQUEST_PATCHED, False
    )
    TpuPlatform.validate_request(None, params)
    current_platform.validate_request(None, params)


def test_register_omni_tpu_platform_activates_seed_validation_only_on_tpu(monkeypatch):
    seeded = SamplingParams(temperature=0.9, seed=42)

    monkeypatch.setattr("vllm_omni_torchtpu.get_num_chips", lambda: 0)
    assert register_omni_tpu_platform() is None
    with pytest.raises(ValueError, match="per-request seed"):
        current_platform.validate_request(None, seeded)

    monkeypatch.setattr("vllm_omni_torchtpu.get_num_chips", lambda: 4)
    assert register_omni_tpu_platform() == "vllm_omni_torchtpu.platform.OmniTpuPlatform"
    patched_fn = TpuPlatform.validate_request.__func__
    assert getattr(patched_fn, _VALIDATE_REQUEST_PATCHED, False)
    current_platform.validate_request(None, seeded)

    # Idempotent on repeated calls.
    _patch_tpu_platform_validate_request()
    assert TpuPlatform.validate_request.__func__ is patched_fn
