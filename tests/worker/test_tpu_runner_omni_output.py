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
"""CPU tests: the TPU runner unwraps vLLM-Omni AR stage OmniOutput.

GLM-Image's GlmImageForConditionalGeneration.forward returns a 4-field
OmniOutput NamedTuple; the runner must sample and synchronize its text hidden
states and keep the full output for the stage's consumers.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.sequence import IntermediateTensors

from vllm_omni_torchtpu.worker.omni_output import (
    is_omni_output,
    omni_output_tensors,
    split_omni_output,
)

output_templates = pytest.importorskip(
    "vllm_omni.model_executor.models.output_templates"
)
OmniOutput = output_templates.OmniOutput


def test_plain_outputs_pass_through():
    hidden = torch.zeros(4, 8)
    out, omni = split_omni_output(hidden)
    assert out is hidden and omni is None
    pair = (hidden, [hidden])
    out, omni = split_omni_output(pair)
    assert out is pair and omni is None
    assert not is_omni_output(pair)


def test_omni_output_unwraps_text_hidden_states():
    hidden = torch.randn(4, 8)
    latent = torch.randn(4, 8)
    next_ids = torch.tensor([1, 2, 3, 4])
    omni = OmniOutput(
        text_hidden_states=hidden,
        multimodal_outputs={"latent": latent, "ids": {"prior_image": [next_ids]}},
        next_token_id=next_ids,
    )
    assert is_omni_output(omni)
    out, kept = split_omni_output(omni)
    assert out is hidden
    assert kept is omni
    tensors = omni_output_tensors(kept)
    # Each tensor once, hidden states included, in field order.
    assert [id(t) for t in tensors] == [id(hidden), id(latent), id(next_ids)]


def test_omni_output_tensors_filters_by_device_type():
    hidden = torch.randn(2, 3)
    omni = OmniOutput(text_hidden_states=hidden, multimodal_outputs={"x": hidden})
    cpu_tensors = omni_output_tensors(omni, device_type="cpu")
    assert len(cpu_tensors) == 1 and cpu_tensors[0] is hidden
    assert omni_output_tensors(omni, device_type="tpu") == []
    assert omni_output_tensors(None) == []


def test_omni_output_intermediate_tensors_for_non_last_stage():
    inter = IntermediateTensors({"hidden_states": torch.zeros(2, 4)})
    omni = OmniOutput(text_hidden_states=None, intermediate_tensors=inter)
    out, kept = split_omni_output(omni)
    assert out is inter and kept is omni
    assert len(omni_output_tensors(kept)) == 1


def test_omni_output_without_tensor_raises():
    with pytest.raises(TypeError, match="text_hidden_states must be a torch.Tensor"):
        split_omni_output(OmniOutput(text_hidden_states=None))


def test_forward_model_unwraps_omni_output():
    from vllm_omni_torchtpu.worker.tpu_ar_model_runner import TPUARModelRunner

    hidden = torch.randn(4, 8)
    omni = OmniOutput(text_hidden_states=hidden, multimodal_outputs={"latent": hidden})
    runner = SimpleNamespace(model=lambda **kwargs: omni)
    out, aux = TPUARModelRunner.forward_model(
        runner, input_ids=torch.zeros(4, dtype=torch.int32), positions=None
    )
    assert out is hidden
    assert aux is None
    assert runner._last_omni_output is omni

    # Plain tensor models keep their behaviour and clear the stale output.
    runner.model = lambda **kwargs: hidden
    out, aux = TPUARModelRunner.forward_model(
        runner, input_ids=torch.zeros(4, dtype=torch.int32), positions=None
    )
    assert out is hidden and aux is None
    assert runner._last_omni_output is None


def test_dummy_run_synchronizes_extra_omni_output_tensors(monkeypatch):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    from vllm_omni_torchtpu.worker import tpu_model_runner
    from vllm_omni_torchtpu.worker.tpu_ar_model_runner import TPUARModelRunner

    primary = torch.randn(2, 4)
    extra = torch.randn(2, 4)
    synced: list[list[torch.Tensor]] = []
    monkeypatch.setattr(
        tpu_model_runner,
        "synchronize_tensors",
        lambda tensors: synced.append(list(tensors)),
    )

    def _fake_init(self, vllm_config, device, *args, **kwargs):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.speculative_config = vllm_config.speculative_config
        self.device = device

    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_init)

    omni_box = [
        OmniOutput(
            text_hidden_states=primary,
            multimodal_outputs={"extra": extra, "dup": primary},
        )
    ]

    def _fake_dummy_run(self, *args, **kwargs):
        self._last_omni_output = omni_box[0]
        return 12.5

    monkeypatch.setattr(TPUModelRunner, "_dummy_run", _fake_dummy_run)

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(), speculative_config=None
    )
    runner = TPUARModelRunner(vllm_config, torch.device("cpu"))

    assert runner._dummy_run(4, 1, 1) == 12.5
    assert len(synced) == 1 and synced[0] == [extra]
    assert runner._last_omni_output is None

    # dp_lockstep and through_handoff skip extra sync.
    synced.clear()
    assert runner._dummy_run(4, 1, 1, True, True) == 12.5
    assert runner._dummy_run(4, 1, 1, through_handoff=True) == 12.5
    assert synced == []

    # No extra device tensors -> no extra synchronize_tensors call.
    omni_box[0] = OmniOutput(text_hidden_states=primary)
    assert runner._dummy_run(4, 1, 1) == 12.5
    assert synced == []
