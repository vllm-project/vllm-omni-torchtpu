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
"""Focused unit tests for Cosmos3 AVAE CPU-staged initialization patch."""

import torch

from vllm_omni_torchtpu.patches import _patch_cosmos3_avae_cpu_init


def test_cosmos3_avae_cpu_staged_init(monkeypatch):
    from vllm_omni.diffusion.models.cosmos3.audio_tokenizer import avae

    recorded = {}

    def fake_init(self, *args, device="cuda", **kwargs):
        recorded["init_device_arg"] = str(device)
        recorded["default_tensor_device"] = str(torch.empty(1).device)
        self.dtype = torch.bfloat16
        self.device = device
        self.modules = lambda: []

    def fake_to(self, device=None, dtype=None):
        recorded["moved_to"] = (str(device), dtype)
        return self

    monkeypatch.setattr(avae.Cosmos3AVAEAudioTokenizer, "__init__", fake_init)
    monkeypatch.setattr(avae.Cosmos3AVAEAudioTokenizer, "to", fake_to, raising=False)
    _patch_cosmos3_avae_cpu_init()

    obj = avae.Cosmos3AVAEAudioTokenizer.__new__(avae.Cosmos3AVAEAudioTokenizer)
    avae.Cosmos3AVAEAudioTokenizer.__init__(obj, "dummy", device="tpu:0")
    assert recorded["init_device_arg"] == "cpu"
    assert recorded["default_tensor_device"] == "cpu"
    assert recorded["moved_to"] == ("tpu:0", torch.bfloat16)
