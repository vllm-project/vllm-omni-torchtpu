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
"""CPU unit tests for the TPU torch.group_norm contiguity patch."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni_torchtpu.patches import (
    _GROUP_NORM_CONTIGUOUS_PATCHED,
    _patch_group_norm_contiguous,
)


class _FakeTpuTensor:
    """Minimal stand-in exposing the device/contiguity contract on CPU."""

    def __init__(self, *, contiguous: bool, device_type: str = "tpu") -> None:
        self.device = SimpleNamespace(type=device_type)
        self._contiguous = contiguous
        self.contiguous_calls = 0

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self) -> "_FakeTpuTensor":
        self.contiguous_calls += 1
        return _FakeTpuTensor(contiguous=True, device_type=self.device.type)


def test_patch_group_norm_contiguous_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_gn = torch.group_norm
    monkeypatch.setattr(torch, "group_norm", orig_gn)

    _patch_group_norm_contiguous()
    first_wrapped = torch.group_norm
    assert getattr(first_wrapped, _GROUP_NORM_CONTIGUOUS_PATCHED, False) is True

    _patch_group_norm_contiguous()
    assert torch.group_norm is first_wrapped


@pytest.mark.parametrize(
    ("device_type", "contiguous", "expect_materialize"),
    [
        ("tpu", False, True),
        ("tpu", True, False),
        ("cpu", False, False),
        ("cpu", True, False),
    ],
)
def test_group_norm_materializes_only_non_contiguous_tpu_tensors(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
    contiguous: bool,
    expect_materialize: bool,
) -> None:
    recorded: dict[str, object] = {}

    def fake_group_norm(
        input_tensor,
        num_groups,
        weight=None,
        bias=None,
        eps=1e-5,
        cudnn_enabled=True,
    ):
        recorded["input"] = input_tensor
        recorded["args"] = (num_groups, weight, bias, eps, cudnn_enabled)
        return "sentinel"

    monkeypatch.setattr(torch, "group_norm", fake_group_norm)
    _patch_group_norm_contiguous()

    fake_input = _FakeTpuTensor(contiguous=contiguous, device_type=device_type)
    weight = torch.ones(8)
    bias = torch.zeros(8)
    out = torch.group_norm(fake_input, 4, weight, bias, 1e-6, False)

    assert out == "sentinel"
    assert recorded["args"] == (4, weight, bias, 1e-6, False)
    if expect_materialize:
        assert fake_input.contiguous_calls == 1
        assert recorded["input"] is not fake_input
        assert recorded["input"].is_contiguous() is True
    else:
        assert fake_input.contiguous_calls == 0
        assert recorded["input"] is fake_input


@pytest.mark.parametrize("affine", [True, False])
def test_group_norm_cpu_channels_last_numeric_parity(
    monkeypatch: pytest.MonkeyPatch,
    affine: bool,
) -> None:
    torch.manual_seed(0)
    # SDXL Transformer2DModel produces channels-last strided (B, C, H, W) views.
    x = torch.randn(2, 4, 4, 8).permute(0, 3, 1, 2)
    assert not x.is_contiguous()

    weight = torch.randn(8) if affine else None
    bias = torch.randn(8) if affine else None

    orig_gn = torch.group_norm
    expected = orig_gn(x, 4, weight, bias, 1e-5, True)

    monkeypatch.setattr(torch, "group_norm", orig_gn)
    _patch_group_norm_contiguous()

    actual = torch.group_norm(x, 4, weight, bias, 1e-5, True)
    torch.testing.assert_close(actual, expected)
