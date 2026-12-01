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
"""CPU tests: multi-stage chip pinning maps stage devices to v7x chips.

A v7-4 host has 4 chips (TPU_VISIBLE_CHIPS 0-3) but 8 PJRT devices, because
v7x exposes 2 TensorCores per chip. Stage ``devices`` must be chip IDs.
"""

import os
from unittest import mock

import pytest

from vllm_omni_torchtpu.platform import OmniTpuPlatform

V7X_4_CHIPS = 4


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("TPU_", "TORCH_TPU_", "DEBUG_TPU_"))
        and k
        not in (
            "ALLOW_MULTIPLE_LIBTPU_LOAD",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "RANK",
            "WORLD_SIZE",
        )
    }
    monkeypatch.setattr(os, "environ", env)
    monkeypatch.setattr(OmniTpuPlatform, "_saved_spawn_env", None)
    return env


@pytest.fixture
def v7x_4_host():
    with mock.patch(
        "vllm_torchtpu.tpu_info.get_num_chips", return_value=V7X_4_CHIPS
    ) as num_chips:
        yield num_chips


def test_glm_image_stages_pin_disjoint_v7x_chips(v7x_4_host):
    # glm_image.yaml: AR stage 0 on devices "0", diffusion stage 1 on "1".
    seen = []
    for devices in ("0", "1"):
        OmniTpuPlatform.set_device_control_env_var(devices)
        seen.append(
            (
                os.environ["TPU_VISIBLE_CHIPS"],
                os.environ["TPU_VISIBLE_DEVICES"],
                os.environ["TPU_RUNTIME_METRICS_PORTS"],
                os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"],
            )
        )
        OmniTpuPlatform.unset_device_control_env_var()
        assert "TPU_VISIBLE_CHIPS" not in os.environ
        assert "TPU_VISIBLE_DEVICES" not in os.environ
    assert seen == [("0", "0", "8431", "1"), ("1", "1", "8432", "1")]


@pytest.mark.parametrize("devices", ["4", "7", "3,4", "4,5,6,7"])
def test_v7x_rejects_pjrt_device_ordinals(v7x_4_host, devices):
    with pytest.raises(ValueError, match="physical TPU chips"):
        OmniTpuPlatform.set_device_control_env_var(devices)
    assert OmniTpuPlatform._saved_spawn_env is None
    assert "TPU_VISIBLE_CHIPS" not in os.environ


@pytest.mark.parametrize(
    ("devices", "offset", "ports"),
    [("0,1,2,3", "0", "8431,8432,8433,8434"), ("2,3", "2", "8433,8434")],
)
def test_v7x_multi_chip_stage_within_host(v7x_4_host, devices, offset, ports):
    with mock.patch.object(OmniTpuPlatform, "_prepare_singlehost_tpu_env") as prep:
        OmniTpuPlatform.set_device_control_env_var(devices)
    prep.assert_called_once_with(len(devices.split(",")))
    assert os.environ["TPU_VISIBLE_CHIPS"] == devices
    assert "TPU_VISIBLE_DEVICES" not in os.environ
    assert os.environ["DEBUG_TPU_LOCAL_RANK_OFFSET"] == offset
    assert os.environ["TPU_RUNTIME_METRICS_PORTS"] == ports
    OmniTpuPlatform.unset_device_control_env_var()
    assert "DEBUG_TPU_LOCAL_RANK_OFFSET" not in os.environ


def test_host_without_chips_skips_range_check():
    with mock.patch("vllm_torchtpu.tpu_info.get_num_chips", return_value=0):
        OmniTpuPlatform.set_device_control_env_var("5")
    assert os.environ["TPU_VISIBLE_CHIPS"] == "5"
    OmniTpuPlatform.unset_device_control_env_var()
