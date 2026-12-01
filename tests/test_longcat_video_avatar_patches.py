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
"""Unit tests for LongCat-Video-Avatar TPU runtime patches."""

import sys

import numpy as np
import pytest
import torch

from vllm_omni_torchtpu.patches import (
    _install_passthrough_audio_separator,
    _patch_longcat_video_avatar_tpu,
)


def test_longcat_avatar_audio_fallbacks_are_opt_in(tmp_path, monkeypatch):
    from vllm_omni.diffusion.models.longcat_video import (
        pipeline_longcat_video_avatar as avatar_pipe,
    )

    monkeypatch.delitem(sys.modules, "audio_separator", raising=False)
    monkeypatch.delitem(sys.modules, "audio_separator.separator", raising=False)

    _patch_longcat_video_avatar_tpu()
    # Global registration must NOT inject fake audio_separator into sys.modules
    assert "audio_separator" not in sys.modules

    dummy_self = avatar_pipe.LongCatVideoAvatarPipeline.__new__(
        avatar_pipe.LongCatVideoAvatarPipeline
    )
    tone = np.full((1600,), 0.05, dtype=np.float32)

    # Without opt-in allow_passthrough_audio, missing pyloudnorm raises ImportError
    dummy_self._tpu_allow_passthrough_audio = False
    with pytest.raises(ImportError):
        dummy_self._loudness_norm(tone, sr=16000, lufs=-23.0)

    # With opt-in allow_passthrough_audio=True, fallbacks are active
    dummy_self._tpu_allow_passthrough_audio = True
    normed = dummy_self._loudness_norm(tone, sr=16000, lufs=-23.0)
    assert normed.shape == tone.shape
    assert np.isfinite(normed).all()
    assert not np.allclose(normed, tone)

    _install_passthrough_audio_separator()
    from audio_separator.separator import Separator

    src_wav = tmp_path / "in.wav"
    src_wav.write_bytes(b"RIFF0000WAVE")
    sep = Separator(output_dir=tmp_path / "out")
    sep.load_model("dummy.onnx")
    outs = sep.separate(str(src_wav))
    assert len(outs) == 1
    assert (tmp_path / "out" / outs[0]).read_bytes() == b"RIFF0000WAVE"


def test_longcat_avatar_dit_zero_pad_skips_masked_select(monkeypatch):
    from vllm_omni.diffusion.models.longcat_video import (
        longcat_video_avatar_transformer as avatar_dit,
    )

    recorded = {}

    def fake_forward(
        self,
        hidden_states,
        timestep,
        encoder_hidden_states,
        encoder_attention_mask=None,
        *args,
        **kwargs,
    ):
        recorded["ehs"] = encoder_hidden_states
        recorded["mask"] = encoder_attention_mask
        return hidden_states

    monkeypatch.setattr(
        avatar_dit.LongCatVideoAvatarTransformer3DModel, "forward", fake_forward
    )
    _patch_longcat_video_avatar_tpu()

    dit = avatar_dit.LongCatVideoAvatarTransformer3DModel.__new__(
        avatar_dit.LongCatVideoAvatarTransformer3DModel
    )
    dit.text_tokens_zero_pad = True
    hs = torch.ones((2, 16, 2, 4, 4))
    ts = torch.ones((2,))
    ehs = torch.ones((2, 1, 4, 8))
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
    dit.forward(hs, ts, ehs, mask)
    assert recorded["mask"] is None
    assert float(recorded["ehs"][0, 0, 2].abs().sum()) == 0.0
    assert float(recorded["ehs"][0, 0, 1].abs().sum()) == 8.0
    assert float(recorded["ehs"][1, 0, 3].abs().sum()) == 0.0
