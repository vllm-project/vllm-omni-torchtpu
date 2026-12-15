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
"""Unit tests for src/vllm_omni_torchtpu/patches/qwen2_5_omni.py."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as hf_mod
from vllm_omni.model_executor.models.common import alias_free_activation
from vllm_omni.model_executor.models.qwen2_5_omni import (
    qwen2_5_omni_thinker as thinker_mod,
)

from vllm_omni_torchtpu.patches import qwen2_5_omni as patch_mod


def test_maybe_patch_qwen2_5_omni_ignores_unrelated_arch() -> None:
    assert patch_mod.maybe_patch_qwen2_5_omni(None) is False
    assert patch_mod.maybe_patch_qwen2_5_omni(["LlamaForCausalLM"]) is False


def test_kaiser_sinc_filter1d_cpu_passthrough_and_tpu_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig = alias_free_activation.kaiser_sinc_filter1d
    expected = orig(0.25, 0.3, 12)
    seen_devices: list[str] = []

    def _recording_orig(cutoff: float, half_width: float, kernel_size: int):
        seen_devices.append(torch.get_default_device().type)
        return orig(cutoff, half_width, kernel_size)

    monkeypatch.setattr(alias_free_activation, "kaiser_sinc_filter1d", _recording_orig)
    patch_mod.patch_kaiser_sinc_filter1d_cpu()
    # Idempotent
    wrapped = alias_free_activation.kaiser_sinc_filter1d
    patch_mod.patch_kaiser_sinc_filter1d_cpu()
    assert alias_free_activation.kaiser_sinc_filter1d is wrapped

    got_cpu = alias_free_activation.kaiser_sinc_filter1d(0.25, 0.3, 12)
    assert torch.equal(got_cpu, expected)
    assert seen_devices == ["cpu"]

    # Simulate a TPU default-device context without requiring TPU hardware.
    fake_tpu = SimpleNamespace(type="tpu")
    monkeypatch.setattr(torch, "get_default_device", lambda: fake_tpu)
    moved_to: list[object] = []
    orig_to = torch.Tensor.to

    def _fake_to(self: torch.Tensor, *args, **kwargs):
        if args and args[0] is fake_tpu:
            moved_to.append(args[0])
            return self
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _fake_to)
    got_tpu = alias_free_activation.kaiser_sinc_filter1d(0.25, 0.3, 12)
    assert torch.equal(got_tpu, expected)
    assert moved_to == [fake_tpu]


@pytest.mark.parametrize(
    "lens",
    [
        [200],
        [400, 800],
        [150, 200, 350],
        [1],
        [600, 1000, 1200],
    ],
)
def test_audio_chunk_and_pad_matches_exact_cpu_reference(
    monkeypatch: pytest.MonkeyPatch, lens: list[int]
) -> None:
    orig = hf_mod.chunk_and_pad_features
    total = sum(lens)
    feats = torch.arange(16 * total, dtype=torch.float32).reshape(16, total)
    feature_lens = torch.tensor(lens, dtype=torch.long)
    ref_padded, ref_lens = orig(feats, feature_lens, n_window=100)

    monkeypatch.setattr(hf_mod, "chunk_and_pad_features", orig)
    patch_mod._patch_audio_chunk_and_pad()
    got_padded, got_lens = hf_mod.chunk_and_pad_features(
        feats, feature_lens, n_window=100
    )
    assert torch.equal(got_lens, ref_lens)
    assert torch.equal(got_padded, ref_padded)


def test_thinker_embed_input_ids_patch_is_idempotent_and_preserves_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cls = thinker_mod.Qwen2_5OmniThinkerForConditionalGeneration
    calls: list[tuple] = []

    def _fake_orig(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        calls.append((input_ids, multimodal_embeddings, is_multimodal))
        return torch.zeros((input_ids.shape[0], 4))

    monkeypatch.setattr(cls, "embed_input_ids", _fake_orig)
    patch_mod._patch_thinker_embed_input_ids()
    wrapped = cls.embed_input_ids
    patch_mod._patch_thinker_embed_input_ids()
    assert cls.embed_input_ids is wrapped

    ids = torch.tensor([1, 2, 3])
    mask = torch.tensor([False, True, False])
    dummy = SimpleNamespace()
    out = cls.embed_input_ids(
        dummy, ids, multimodal_embeddings=[torch.ones(1, 4)], is_multimodal=mask
    )
    assert out.shape == (3, 4)
    assert len(calls) == 1


def test_patch_qwen2_5_omni_thinker_only_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
    from vllm_omni.engine.arg_utils import OmniEngineArgs

    orig = OMNI_PIPELINES["qwen2_5_omni_thinker_only"]
    monkeypatch.setitem(OMNI_PIPELINES, "qwen2_5_omni_thinker_only", orig)
    monkeypatch.setattr(
        OmniEngineArgs,
        "create_model_config",
        lambda self: (
            self.engine_output_type,
            self.custom_process_next_stage_input_func,
        ),
    )
    patch_mod.patch_qwen2_5_omni_thinker_only_pipeline()
    patched = OMNI_PIPELINES["qwen2_5_omni_thinker_only"]
    assert len(patched.stages) == 1
    assert patched.stages[0].engine_output_type == "text"
    assert patched.stages[0].custom_process_next_stage_input_func is None
    # Idempotent
    wrapped_create = OmniEngineArgs.create_model_config
    patch_mod.patch_qwen2_5_omni_thinker_only_pipeline()
    assert OMNI_PIPELINES["qwen2_5_omni_thinker_only"] is patched
    assert OmniEngineArgs.create_model_config is wrapped_create

    # Offline Omni(...) path: clears single-stage thinker-only, leaves 3-stage intact.
    single = SimpleNamespace(
        custom_process_next_stage_input_func=patch_mod._QWEN2_5_THINKER2TALKER,
        engine_output_type="latent",
        supports_native_mrv2_data_plane=False,
        stage_connector_spec={},
    )
    assert OmniEngineArgs.create_model_config(single) == ("text", None)
    multi = SimpleNamespace(
        custom_process_next_stage_input_func=patch_mod._QWEN2_5_THINKER2TALKER,
        engine_output_type="latent",
        supports_native_mrv2_data_plane=True,
        stage_connector_spec={"name": "SharedMemoryConnector"},
    )
    assert OmniEngineArgs.create_model_config(multi) == (
        "latent",
        patch_mod._QWEN2_5_THINKER2TALKER,
    )


def test_patch_token2wav_block_sparse_attention_idempotent_and_cpu_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.model_executor.models.qwen2_5_omni import (
        qwen2_5_omni_token2wav as t2w_mod,
    )

    orig = t2w_mod.block_sparse_attention
    monkeypatch.setattr(t2w_mod, "block_sparse_attention", orig)
    patch_mod._patch_token2wav_block_sparse_attention()
    wrapped = t2w_mod.block_sparse_attention
    patch_mod._patch_token2wav_block_sparse_attention()
    assert t2w_mod.block_sparse_attention is wrapped

    q = torch.randn(1, 2, 30, 8)
    k = torch.randn(1, 2, 30, 8)
    v = torch.randn(1, 2, 30, 8)
    ref = orig(q, k, v, block_size=12, look_backward_block=1, look_ahead_block=0)
    got = wrapped(q, k, v, block_size=12, look_backward_block=1, look_ahead_block=0)
    assert torch.equal(got, ref)


@pytest.mark.parametrize(
    ("seq_len", "lb", "la"),
    [(24, 0, 0), (30, 0, 0), (30, 1, 0), (50, 1, 1), (60, 2, 1)],
)
def test_block_sparse_attention_math_matches_upstream(
    seq_len: int, lb: int, la: int
) -> None:
    from vllm_omni.model_executor.models.qwen2_5_omni import (
        qwen2_5_omni_token2wav as t2w_mod,
    )

    torch.manual_seed(0)
    q = torch.randn(2, 4, seq_len, 16)
    k = torch.randn(2, 4, seq_len, 16)
    v = torch.randn(2, 4, seq_len, 16)
    ref = t2w_mod.block_sparse_attention(
        q, k, v, block_size=12, look_backward_block=lb, look_ahead_block=la
    )
    got = patch_mod._block_sparse_attention_math(
        q, k, v, block_size=12, look_backward_block=lb, look_ahead_block=la
    )
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)
