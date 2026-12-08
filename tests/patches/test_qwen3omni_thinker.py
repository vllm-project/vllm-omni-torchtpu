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
"""Unit tests for src/vllm_omni_torchtpu/patches/qwen3omni_thinker.py."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import Qwen3OmniMoeAudioEncoderConfig
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.attention import mm_encoder_attention
from vllm.v1.attention.ops.vit_attn_wrappers import torch_sdpa_wrapper
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeConditionalGenerationMixin,
    _get_feat_extract_output_lengths,
)

from tests.omni_test_utils import restore_class_attrs
from vllm_omni_torchtpu.patches import qwen3omni_thinker
from vllm_omni_torchtpu.patches.qwen3omni_thinker import (
    _AUDIO_CHUNK_BUCKETS,
    _CU_SEQLENS_BLOCK_SIZE,
    _chunks_per_attn_window,
    _extract_clip_layouts,
    _get_compiled_bucket_fn,
    _padded_audio_forward_with_encoder_metadata,
    _reachable_audio_buckets,
    maybe_patch_qwen3_omni_thinker,
    maybe_precompile_qwen3_omni_audio_encoder,
)

TINY_AUDIO_CONFIG = Qwen3OmniMoeAudioEncoderConfig(
    num_mel_bins=16,
    d_model=32,
    encoder_layers=2,
    encoder_attention_heads=4,
    encoder_ffn_dim=64,
    downsample_hidden_size=16,
    output_dim=32,
    n_window=50,
    n_window_infer=400,
)

_PATCHED_ATTRS = ("forward_with_encoder_metadata", "_tpu_enforce_eager")


@pytest.fixture
def patched_audio_encoder() -> Iterator[None]:
    """Patch Qwen3OmniMoeAudioEncoder for one test and restore its attributes."""
    with restore_class_attrs(Qwen3OmniMoeAudioEncoder, _PATCHED_ATTRS):
        maybe_patch_qwen3_omni_thinker(["Qwen3OmniMoeForConditionalGeneration"])
        yield


@pytest.fixture(scope="module")
def tiny_audio_encoder(omni_ctx: None) -> Iterator[Qwen3OmniMoeAudioEncoder]:
    """Build a tiny real Qwen3OmniMoeAudioEncoder running native ops on CPU."""
    torch.manual_seed(0)
    enc = Qwen3OmniMoeAudioEncoder(TINY_AUDIO_CONFIG).eval()
    for module in enc.modules():
        if isinstance(module, CustomOp):
            module._forward_method = module.forward_native
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mm_encoder_attention, "vit_torch_sdpa_wrapper", torch_sdpa_wrapper)
        yield enc


@pytest.mark.parametrize(
    ("architectures", "expected"),
    [
        (["Qwen3OmniMoeForConditionalGeneration"], True),
        (["Qwen3OmniMoeThinkerForConditionalGeneration"], True),
        (["Qwen2_5OmniForConditionalGeneration"], False),
        (["LlamaForCausalLM"], False),
        ([], False),
        (None, False),
    ],
)
def test_maybe_patch_qwen3_omni_thinker_scoping(
    architectures: list[str] | None,
    expected: bool,
) -> None:
    with restore_class_attrs(Qwen3OmniMoeAudioEncoder, _PATCHED_ATTRS):
        orig = Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
        assert maybe_patch_qwen3_omni_thinker(architectures) is expected
        if expected:
            assert (
                Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
                is _padded_audio_forward_with_encoder_metadata
            )
            assert Qwen3OmniMoeAudioEncoder._tpu_enforce_eager is False
            # Second call is idempotent and updates enforce_eager.
            assert (
                maybe_patch_qwen3_omni_thinker(architectures, enforce_eager=True)
                is False
            )
            assert Qwen3OmniMoeAudioEncoder._tpu_enforce_eager is True
        else:
            assert Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata is orig


@pytest.mark.parametrize(
    ("clip_lengths", "expected_buckets", "expected_cu_seqlens"),
    [
        # Sub-1s single clip -> bucket 8, single attention segment [0, 7]
        ([50], [8], [[0, 7]]),
        # Exact window multiple (8 full chunks = 104 tokens) -> bucket 8
        ([800], [8], [[0, 52, 104]]),
        # Just over 8 chunks (9 chunks = 105 tokens) -> bucket 16
        ([801], [16], [[0, 52, 104, 105]]),
        # Two clips packed together (8 + 9 = 17 chunks -> bucket 32); clip 1 fills
        # its last chunk so no dead-token fence is needed between clips.
        ([800, 801], [32], [[0, 52, 104, 156, 208, 209]]),
        # Reversed order (9 + 8 = 17 chunks -> bucket 32): clip 1 ends at token
        # 105 inside chunk 9 (ending at 117), so dead tail [105, 117) is fenced
        # off before clip 2 starts at 117.
        ([801, 800], [32], [[0, 52, 104, 105, 117, 169, 221]]),
        # 20 + 20 = 40 chunks -> bucket 64
        ([2000, 2000], [64], [[0, 52, 104, 156, 208, 260, 312, 364, 416, 468, 520]]),
        # Exact max bucket (128 chunks) -> single pass bucket 128
        ([12800], [128], [list(range(0, 1665, 52))]),
        # > max bucket (129 chunks + 2 chunks): split 128 + (1 + 2 = 3 -> bucket 8)
        (
            [12801, 200],
            [128, 8],
            [list(range(0, 1665, 52)), [0, 1, 13, 39]],
        ),
        # Multi-pass split (257 chunks + 2 chunks): 128 + 128 + bucket 8
        (
            [25601, 200],
            [128, 128, 8],
            [list(range(0, 1665, 52)), list(range(0, 1665, 52)), [0, 1, 13, 39]],
        ),
    ],
    ids=[
        "50",
        "800",
        "801",
        "800_801",
        "801_800",
        "2000_2000",
        "12800",
        "12801_200",
        "25601_200",
    ],
)
@torch.no_grad()
def test_audio_encoder_static_bucketing_and_packing(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    clip_lengths: list[int],
    expected_buckets: list[int],
    expected_cu_seqlens: list[list[int]],
) -> None:
    seen_buckets: list[int] = []
    seen_cu_prefixes: list[list[int]] = []

    def _record_cu_prefix(_m: Any, inp: tuple[Any, ...]) -> None:
        vals = inp[1].tolist()
        seen_cu_prefixes.append(
            [int(v) for i, v in enumerate(vals) if i == 0 or v != vals[i - 1]]
        )

    conv_handle = tiny_audio_encoder.conv2d1.register_forward_pre_hook(
        lambda _m, inp: seen_buckets.append(int(inp[0].shape[0]))
    )
    layer_handle = tiny_audio_encoder.layers[0].register_forward_pre_hook(
        _record_cu_prefix
    )
    try:
        feats = torch.randn(TINY_AUDIO_CONFIG.num_mel_bins, sum(clip_lengths))
        metadata = tiny_audio_encoder.prepare_encoder_metadata(clip_lengths)
        out = tiny_audio_encoder.forward_with_encoder_metadata(feats, metadata)
    finally:
        conv_handle.remove()
        layer_handle.remove()

    expected_tokens = sum(
        int(_get_feat_extract_output_lengths(n)) for n in clip_lengths
    )
    assert out.shape == (expected_tokens, TINY_AUDIO_CONFIG.output_dim)
    assert seen_buckets == expected_buckets
    for got_cu, exp_cu, b in zip(
        seen_cu_prefixes, expected_cu_seqlens, expected_buckets, strict=True
    ):
        padded_total = b * 13
        expected_unique = (
            exp_cu if exp_cu[-1] == padded_total else [*exp_cu, padded_total]
        )
        assert got_cu == expected_unique


@torch.no_grad()
def test_process_audio_input_uses_static_bucketing(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
) -> None:
    """Verify upstream _process_audio_input routes through static audio bucketing."""
    seen_buckets: list[int] = []
    handle = tiny_audio_encoder.conv2d1.register_forward_pre_hook(
        lambda _m, inp: seen_buckets.append(int(inp[0].shape[0]))
    )
    try:
        fake_thinker = SimpleNamespace(audio_tower=tiny_audio_encoder)
        audio_input = {
            "input_features": torch.randn(TINY_AUDIO_CONFIG.num_mel_bins, 800 + 801),
            "audio_feature_lengths": torch.tensor([800, 801], dtype=torch.long),
        }
        outputs = Qwen3OmniMoeConditionalGenerationMixin._process_audio_input(
            fake_thinker, audio_input
        )
    finally:
        handle.remove()

    assert seen_buckets == [32]
    assert [tuple(t.shape) for t in outputs] == [
        (104, TINY_AUDIO_CONFIG.output_dim),
        (105, TINY_AUDIO_CONFIG.output_dim),
    ]


@pytest.mark.parametrize(
    ("chunk_lengths", "aftercnn_lens"),
    [([], []), ([], [0]), ([], [0, 0])],
    ids=["empty", "single_zero", "two_zeros"],
)
@torch.no_grad()
def test_empty_audio_metadata_returns_empty_tensor(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    chunk_lengths: list[int],
    aftercnn_lens: list[int],
) -> None:
    feats = torch.zeros(TINY_AUDIO_CONFIG.num_mel_bins, 0)
    out = tiny_audio_encoder.forward_with_encoder_metadata(
        feats,
        {"chunk_lengths": chunk_lengths, "aftercnn_lens": aftercnn_lens},
    )
    assert out.shape == (0, TINY_AUDIO_CONFIG.output_dim)


@pytest.mark.parametrize(
    ("chunk_lengths", "aftercnn_lens", "match"),
    [
        ([0], [1], "chunk_lengths entries must be in"),
        ([101], [13], "chunk_lengths entries must be in"),
        ([50], [-1], "aftercnn_lens entries must be non-negative"),
        ([100], [26], "requires at least 2 chunks"),
        ([100, 50], [13], "accounted for 1 chunks"),
    ],
)
def test_extract_clip_layouts_rejects_invalid_metadata(
    chunk_lengths: list[int],
    aftercnn_lens: list[int],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _extract_clip_layouts(chunk_lengths, aftercnn_lens, 100, 13)


@pytest.mark.parametrize(
    ("n_window_infer", "window_size", "max_bucket", "match"),
    [
        (0, 100, 128, "positive multiple"),
        (150, 100, 128, "positive multiple"),
        (300, 100, 128, "must be divisible"),
    ],
)
def test_chunks_per_attn_window_rejects_invalid_geometry(
    n_window_infer: int,
    window_size: int,
    max_bucket: int,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _chunks_per_attn_window(n_window_infer, window_size, max_bucket)


@torch.no_grad()
def test_truncated_input_features_raises(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
) -> None:
    feats = torch.zeros(TINY_AUDIO_CONFIG.num_mel_bins, 50)
    metadata = tiny_audio_encoder.prepare_encoder_metadata([100])
    with pytest.raises(ValueError, match="Expected 2D input_features with >= 100"):
        tiny_audio_encoder.forward_with_encoder_metadata(feats, metadata)


def test_compiled_bucket_fn_caches_per_encoder_and_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiled_calls: list[tuple[str, dict[str, Any]]] = []

    def _fake_compile(fn: Any, **kwargs: Any) -> Any:
        compiled_calls.append((fn.__code__.co_name, kwargs))
        return fn

    monkeypatch.setattr(torch, "compile", _fake_compile)
    enc_a, enc_b = SimpleNamespace(), SimpleNamespace()

    fn_a8 = _get_compiled_bucket_fn(enc_a, 8)
    assert _get_compiled_bucket_fn(enc_a, 8) is fn_a8
    fn_a16 = _get_compiled_bucket_fn(enc_a, 16)
    fn_b8 = _get_compiled_bucket_fn(enc_b, 8)

    assert len({fn_a8, fn_a16, fn_b8}) == 3
    assert [name for name, _ in compiled_calls] == [
        f"_audio_bucket_8_{id(enc_a)}",
        f"_audio_bucket_16_{id(enc_a)}",
        f"_audio_bucket_8_{id(enc_b)}",
    ]
    for _, kwargs in compiled_calls:
        assert kwargs == {"backend": "tpu", "fullgraph": True, "dynamic": False}


def test_cu_seqlens_grouping_respects_block_size() -> None:
    # 70 tiny 1-chunk clips each take 2 cu_seqlens entries (1 + 1 dead fence)
    # -> exceeds _CU_SEQLENS_BLOCK_SIZE (128), so they split into 2 groups.
    slices = [qwen3omni_thinker._AudioSlice(i * 50, 50, 1, 7) for i in range(70)]
    groups = qwen3omni_thinker._group_audio_slices(slices, _AUDIO_CHUNK_BUCKETS[-1], 52)
    assert len(groups) == 2
    for group in groups:
        # Each item takes 2 entries + 2 reserved <= _CU_SEQLENS_BLOCK_SIZE.
        assert len(group) * 2 + 2 <= _CU_SEQLENS_BLOCK_SIZE


@pytest.mark.parametrize(
    ("max_audio_tokens", "expected"),
    [
        (0, ()),
        (104, (8,)),
        (105, (8, 16)),
        (416, (8, 16, 32)),
        (512, (8, 16, 32, 64)),
        (832, (8, 16, 32, 64)),
        (833, (8, 16, 32, 64, 128)),
        (8192, (8, 16, 32, 64, 128)),
    ],
)
def test_reachable_audio_buckets_respects_token_budget(
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    max_audio_tokens: int,
    expected: tuple[int, ...],
) -> None:
    assert _reachable_audio_buckets(tiny_audio_encoder, max_audio_tokens) == expected


@pytest.mark.parametrize("wrapped", [False, True], ids=["standalone", "wrapped_stage0"])
@pytest.mark.parametrize(
    ("max_audio_tokens", "expected_buckets"),
    [
        (416, [8, 16, 32]),
        (512, [8, 16, 32, 64]),
        (8192, [8, 16, 32, 64, 128]),
    ],
    ids=["budget_416", "budget_512", "all_5_buckets"],
)
@torch.no_grad()
def test_maybe_precompile_audio_encoder_warms_reachable_buckets(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    wrapped: bool,
    max_audio_tokens: int,
    expected_buckets: list[int],
) -> None:
    labels: list[str] = []
    seen_buckets: list[int] = []

    def _timed(label: str) -> Any:
        labels.append(label)
        return nullcontext()

    thinker = SimpleNamespace(audio_tower=tiny_audio_encoder)
    model = SimpleNamespace(thinker=thinker) if wrapped else thinker
    handle = tiny_audio_encoder.conv2d1.register_forward_pre_hook(
        lambda _m, inp: seen_buckets.append(int(inp[0].shape[0]))
    )
    try:
        warmed = maybe_precompile_qwen3_omni_audio_encoder(
            model, max_audio_tokens, timed=_timed
        )
    finally:
        handle.remove()

    assert labels == ["multimodal audio encoder"]
    assert list(warmed) == expected_buckets
    assert seen_buckets == expected_buckets


@pytest.mark.parametrize(
    "skip_reason",
    [
        "no_audio_encoder",
        "talker_thinker_none",
        "unpatched_audio_encoder",
        "enforce_eager",
        "zero_budget",
    ],
)
@torch.no_grad()
def test_maybe_precompile_audio_encoder_skips_when_not_applicable(
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    skip_reason: str,
) -> None:
    labels: list[str] = []
    seen_buckets: list[int] = []

    def _timed(label: str) -> Any:
        labels.append(label)
        return nullcontext()

    with restore_class_attrs(Qwen3OmniMoeAudioEncoder, _PATCHED_ATTRS):
        if skip_reason != "unpatched_audio_encoder":
            maybe_patch_qwen3_omni_thinker(
                ["Qwen3OmniMoeForConditionalGeneration"],
                enforce_eager=(skip_reason == "enforce_eager"),
            )
        if skip_reason == "no_audio_encoder":
            model: Any = SimpleNamespace()
        elif skip_reason == "talker_thinker_none":
            model = SimpleNamespace(thinker=None)
        else:
            model = SimpleNamespace(
                thinker=SimpleNamespace(audio_tower=tiny_audio_encoder)
            )
        handle = tiny_audio_encoder.conv2d1.register_forward_pre_hook(
            lambda _m, inp: seen_buckets.append(int(inp[0].shape[0]))
        )
        try:
            warmed = maybe_precompile_qwen3_omni_audio_encoder(
                model,
                0 if skip_reason == "zero_budget" else 2048,
                timed=_timed,
            )
        finally:
            handle.remove()

    assert warmed == ()
    assert labels == []
    assert seen_buckets == []
