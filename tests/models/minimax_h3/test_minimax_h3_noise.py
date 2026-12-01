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
"""CPU tests for the MiniMax-H3 initial-noise override."""

from __future__ import annotations

import types

import pytest
import torch

from vllm_omni_torchtpu import minimax_h3


def _fake_pipeline_module() -> types.ModuleType:
    module = types.ModuleType("fake_pipeline_minimax_h3")

    class MiniMaxH3Pipeline:
        def _initial_noise(self, *, seed, latent_t, latent_h, latent_w, audio_t):
            video = torch.full(
                (latent_t * (latent_h // 2) * (latent_w // 2), 96), float(seed)
            )
            audio = torch.full((audio_t * 2, 32), float(seed))
            return video, audio

    module.MiniMaxH3Pipeline = MiniMaxH3Pipeline
    return module


def test_initial_noise_override_off_without_env(monkeypatch) -> None:
    monkeypatch.delenv(minimax_h3.INITIAL_NOISE_ENV, raising=False)
    module = _fake_pipeline_module()
    assert not minimax_h3.patch_initial_noise_override(module)


def test_initial_noise_override_serves_file(monkeypatch, tmp_path) -> None:
    geometry = {"latent_t": 2, "latent_h": 4, "latent_w": 6, "audio_t": 3}
    video = torch.randn(2 * 2 * 3, 96)
    audio = torch.randn(6, 32)
    path = tmp_path / "noise.pt"
    torch.save({"video_rows": video, "audio_rows": audio}, path)
    monkeypatch.setenv(minimax_h3.INITIAL_NOISE_ENV, str(path))
    module = _fake_pipeline_module()
    assert minimax_h3.patch_initial_noise_override(module)
    assert not minimax_h3.patch_initial_noise_override(module)

    pipe = module.MiniMaxH3Pipeline()
    got_video, got_audio = pipe._initial_noise(seed=7, **geometry)
    assert torch.equal(got_video, video) and torch.equal(got_audio, audio)
    # Callers may update the rows in place; the next request still gets the file.
    got_video.zero_()
    again, _ = pipe._initial_noise(seed=7, **geometry)
    assert torch.equal(again, video)
    with pytest.raises(ValueError, match="this request needs"):
        pipe._initial_noise(seed=7, **{**geometry, "latent_t": 7})
