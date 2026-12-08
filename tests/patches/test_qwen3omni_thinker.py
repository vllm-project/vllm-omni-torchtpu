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
"""CPU unit tests for Qwen3-Omni Thinker audio and vision encoder patches."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from types import MethodType, SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import Qwen3OmniMoeAudioEncoderConfig
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeVisionEncoderConfig,
)
from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni_moe_thinker
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3Omni_VisionTransformer,
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeConditionalGenerationMixin,
    _get_feat_extract_output_lengths,
)
from vllm_omni.model_executor.models.registry import _OMNI_MODELS

from tests.omni_test_utils import (
    init_test_weights,
    isolate_thinker_patch_targets,
    native_ops_on_cpu,
)
from vllm_omni_torchtpu.patches import (
    apply_omni_ar_model_patches,
    precompile_omni_ar_encoders,
    qwen3omni_thinker,
)
from vllm_omni_torchtpu.patches.qwen3omni_thinker import (
    _AUDIO_CHUNK_BUCKETS,
    _CU_SEQLENS_BLOCK_SIZE,
    _QWEN3_OMNI_ARCHS,
    _VISION_PATCH_BUCKETS,
    _chunks_per_attn_window,
    _extract_audio_slices,
    _get_compiled_bucket_fn,
    _padded_audio_forward_with_encoder_metadata,
    _padded_vit_forward,
    _prepare_audio_encoder_metadata,
    _reachable_audio_buckets,
    _reachable_vision_buckets,
    _select_bucket,
    _vision_dummy_grid_hw,
    maybe_patch_qwen3_omni_thinker,
    maybe_precompile_qwen3_omni_audio_encoder,
    maybe_precompile_qwen3_omni_vision_encoder,
)

THINKER_ARCHS = ["Qwen3OmniMoeForConditionalGeneration"]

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
_PATCHED_ATTRS = (
    "forward_with_encoder_metadata",
    "prepare_encoder_metadata",
    "_tpu_enforce_eager",
)

TINY_VISION_CONFIG = Qwen3OmniMoeVisionEncoderConfig(
    depth=2,
    hidden_size=64,
    intermediate_size=128,
    num_heads=4,
    in_channels=3,
    image_size=256,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
    out_hidden_size=64,
    num_position_embeddings=256,
    apply_vit_abs_pos_embed=True,
    deepstack_visual_indexes=[0, 1],
)


def _forbid_module_cpu(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("Unexpected Module.cpu() host mutation")


@pytest.fixture(autouse=True)
def _isolate_thinker_patch_targets() -> Iterator[None]:
    """Snapshot and restore Thinker patch targets across each test."""
    with isolate_thinker_patch_targets():
        yield


def _make_timed_recorder(
    labels: list[str],
) -> Callable[[str], AbstractContextManager[None]]:
    def _timed(label: str) -> AbstractContextManager[None]:
        labels.append(label)
        return nullcontext()

    return _timed


@contextmanager
def _record_conv_buckets(encoder: Qwen3OmniMoeAudioEncoder) -> Iterator[list[int]]:
    seen: list[int] = []

    def _record_bucket(_module: Any, inputs: tuple[Any, ...]) -> None:
        seen.append(int(inputs[0].shape[0]))

    handle = encoder.conv2d1.register_forward_pre_hook(_record_bucket)
    try:
        yield seen
    finally:
        handle.remove()


@pytest.fixture
def patched_audio_encoder() -> Iterator[None]:
    with isolate_thinker_patch_targets():
        maybe_patch_qwen3_omni_thinker(THINKER_ARCHS)
        yield


@pytest.fixture(scope="module")
def tiny_audio_encoder(omni_ctx: None) -> Iterator[Qwen3OmniMoeAudioEncoder]:
    torch.manual_seed(0)
    enc = Qwen3OmniMoeAudioEncoder(TINY_AUDIO_CONFIG).eval()
    init_test_weights(enc)
    with native_ops_on_cpu(enc):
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
    monkeypatch: pytest.MonkeyPatch,
    architectures: list[str] | None,
    expected: bool,
) -> None:
    monkeypatch.setattr(
        "vllm_omni_torchtpu.patches.qwen3omni_talker.maybe_patch_qwen3_omni_talker",
        lambda *_: False,
    )
    with isolate_thinker_patch_targets():
        orig_audio = Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
        orig_prepare = Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata
        orig_vit = Qwen3Omni_VisionTransformer.forward
        assert maybe_patch_qwen3_omni_thinker(architectures) is expected
        if expected:
            assert (
                Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
                is _padded_audio_forward_with_encoder_metadata
            )
            assert (
                Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata
                is _prepare_audio_encoder_metadata
            )
            assert Qwen3Omni_VisionTransformer.forward is _padded_vit_forward
            assert Qwen3OmniMoeAudioEncoder._tpu_enforce_eager is False
            assert (
                apply_omni_ar_model_patches(architectures, enforce_eager=True) is False
            )
            assert Qwen3OmniMoeAudioEncoder._tpu_enforce_eager is True
        else:
            assert Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata is orig_audio
            assert Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata is orig_prepare
            assert Qwen3Omni_VisionTransformer.forward is orig_vit


def test_qwen3_omni_archs_pinned_to_omni_registry() -> None:
    assert _QWEN3_OMNI_ARCHS.issubset(_OMNI_MODELS)
    qwen3_omni_registered = {
        arch for arch, (pkg, _, _) in _OMNI_MODELS.items() if pkg == "qwen3_omni"
    }
    non_thinker_archs = {
        "Qwen3OmniMoeTalkerForConditionalGeneration",
        "Qwen3OmniMoeCode2Wav",
    }
    assert qwen3_omni_registered == _QWEN3_OMNI_ARCHS | non_thinker_archs


def test_prepare_encoder_metadata_patch_skips_device_uploads(
    patched_audio_encoder: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_h2d(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("async_tensor_h2d must not be called")

    monkeypatch.setattr(qwen3_omni_moe_thinker, "async_tensor_h2d", _fail_h2d)
    fake_encoder = SimpleNamespace(n_window=50)
    meta = Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata(
        fake_encoder, [50, 200, 0, 801]
    )
    assert meta == {
        "chunk_lengths": [50, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 1],
        "aftercnn_lens": [7, 26, 0, 105],
    }
    assert (
        Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata(
            fake_encoder, torch.tensor([50, 200, 0, 801])
        )
        == meta
    )
    assert Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata(fake_encoder, []) == {
        "chunk_lengths": [],
        "aftercnn_lens": [],
    }
    with pytest.raises(ValueError, match="non-negative"):
        Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata(fake_encoder, [-1])


@pytest.mark.parametrize(
    "clip_lengths",
    [[800, 801], [12801, 200]],
    ids=["800_801", "12801_200"],
)
@torch.no_grad()
def test_audio_encoder_matches_upstream_cpu(
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    clip_lengths: list[int],
) -> None:
    """Float32 CPU parity vs. upstream forward_with_encoder_metadata (no TPU)."""
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(
        TINY_AUDIO_CONFIG.num_mel_bins, sum(clip_lengths), generator=generator
    )
    upstream_prepare = Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata
    upstream_forward = Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
    assert upstream_forward is not _padded_audio_forward_with_encoder_metadata

    upstream_meta = upstream_prepare(tiny_audio_encoder, clip_lengths)
    expected = upstream_forward(tiny_audio_encoder, features, upstream_meta)

    with isolate_thinker_patch_targets():
        maybe_patch_qwen3_omni_thinker(["Qwen3OmniMoeForConditionalGeneration"])
        patched_meta = tiny_audio_encoder.prepare_encoder_metadata(clip_lengths)
        actual = tiny_audio_encoder.forward_with_encoder_metadata(
            features, patched_meta
        )

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


_FULL_WIN_CU = list(range(0, 1665, 52))


@pytest.mark.parametrize(
    ("clip_lengths", "expected_buckets", "expected_cu_seqlens"),
    [
        pytest.param([50], [8], [[0, 7]], id="50"),
        pytest.param([800], [8], [[0, 52, 104]], id="800"),
        pytest.param([801], [16], [[0, 52, 104, 105]], id="801"),
        pytest.param([800, 801], [32], [[0, 52, 104, 156, 208, 209]], id="800_801"),
        pytest.param(
            [801, 800], [32], [[0, 52, 104, 105, 117, 169, 221]], id="801_800"
        ),
        pytest.param([2000, 2000], [64], [list(range(0, 521, 52))], id="2000_2000"),
        pytest.param([12800], [128], [_FULL_WIN_CU], id="12800"),
        pytest.param([12801, 200], [128, 8], [_FULL_WIN_CU, [0, 1, 13, 39]], id="mp2"),
        pytest.param(
            [25601, 200],
            [128, 128, 8],
            [_FULL_WIN_CU, _FULL_WIN_CU, [0, 1, 13, 39]],
            id="mp3",
        ),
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
    seen_cu: list[list[int]] = []

    def _record_cu_prefix(_module: Any, inputs: tuple[Any, ...]) -> None:
        assert inputs[1].dtype == torch.int32
        values = inputs[1].tolist()
        assert len(values) == _CU_SEQLENS_BLOCK_SIZE
        seen_cu.append(
            [
                int(val)
                for idx, val in enumerate(values)
                if idx == 0 or val != values[idx - 1]
            ]
        )

    layer_handle = tiny_audio_encoder.layers[0].register_forward_pre_hook(
        _record_cu_prefix
    )
    try:
        with _record_conv_buckets(tiny_audio_encoder) as seen_buckets:
            feats = torch.randn(TINY_AUDIO_CONFIG.num_mel_bins, sum(clip_lengths))
            meta = tiny_audio_encoder.prepare_encoder_metadata(clip_lengths)
            out = tiny_audio_encoder.forward_with_encoder_metadata(feats, meta)
    finally:
        layer_handle.remove()

    expected_tok = sum(int(_get_feat_extract_output_lengths(n)) for n in clip_lengths)
    assert out.shape == (expected_tok, TINY_AUDIO_CONFIG.output_dim)
    assert seen_buckets == expected_buckets
    for got, expected, bucket in zip(
        seen_cu, expected_cu_seqlens, expected_buckets, strict=True
    ):
        padded = bucket * 13
        assert got == (expected if expected[-1] == padded else [*expected, padded])


@torch.no_grad()
def test_process_audio_input_uses_static_bucketing(
    patched_audio_encoder: None, tiny_audio_encoder: Qwen3OmniMoeAudioEncoder
) -> None:
    with _record_conv_buckets(tiny_audio_encoder) as seen_buckets:
        outputs = Qwen3OmniMoeConditionalGenerationMixin._process_audio_input(
            SimpleNamespace(audio_tower=tiny_audio_encoder),
            {
                "input_features": torch.randn(TINY_AUDIO_CONFIG.num_mel_bins, 1601),
                "audio_feature_lengths": torch.tensor([800, 801], dtype=torch.long),
            },
        )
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
    out = tiny_audio_encoder.forward_with_encoder_metadata(
        torch.zeros(TINY_AUDIO_CONFIG.num_mel_bins, 0),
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
        ([50, 100], [20], "Non-final chunks in clip"),
        ([100, 50], [13], "accounted for 1 chunks"),
    ],
)
def test_extract_audio_slices_rejects_invalid_metadata(
    chunk_lengths: list[int], aftercnn_lens: list[int], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _extract_audio_slices(chunk_lengths, aftercnn_lens, 100, 13, 128)


@pytest.mark.parametrize(
    ("n_window_infer", "window_size", "max_bucket", "match"),
    [
        (0, 100, 128, "positive multiple"),
        (150, 100, 128, "positive multiple"),
        (300, 100, 128, "must be divisible"),
        (100, 100, 128, "exceeding _CU_SEQLENS_BLOCK_SIZE"),
    ],
)
def test_chunks_per_attn_window_rejects_invalid_geometry(
    n_window_infer: int, window_size: int, max_bucket: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _chunks_per_attn_window(n_window_infer, window_size, max_bucket)


@torch.no_grad()
def test_truncated_input_features_raises(
    patched_audio_encoder: None, tiny_audio_encoder: Qwen3OmniMoeAudioEncoder
) -> None:
    meta = tiny_audio_encoder.prepare_encoder_metadata([100])
    with pytest.raises(ValueError, match="Expected 2D input_features with >= 100"):
        tiny_audio_encoder.forward_with_encoder_metadata(
            torch.zeros(TINY_AUDIO_CONFIG.num_mel_bins, 50), meta
        )


@torch.no_grad()
def test_small_conv_chunksize_raises(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tiny_audio_encoder, "conv_chunksize", 64)
    meta = tiny_audio_encoder.prepare_encoder_metadata([100])
    with pytest.raises(ValueError, match="exceeds conv_chunksize"):
        tiny_audio_encoder.forward_with_encoder_metadata(
            torch.zeros(TINY_AUDIO_CONFIG.num_mel_bins, 100), meta
        )


def test_compiled_bucket_fn_caches_per_encoder_and_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compiled: list[tuple[str, dict[str, Any]]] = []

    def _fake_compile(fn: Any, **kwargs: Any) -> Any:
        compiled.append((fn.__code__.co_name, kwargs))
        return fn

    monkeypatch.setattr(torch, "compile", _fake_compile)
    encoder_a = SimpleNamespace(dtype=torch.bfloat16)
    encoder_b = SimpleNamespace(dtype=torch.bfloat16)
    fn_a8 = _get_compiled_bucket_fn(encoder_a, 8)
    assert _get_compiled_bucket_fn(encoder_a, 8) is fn_a8
    fn_a16 = _get_compiled_bucket_fn(encoder_a, 16)
    fn_b8 = _get_compiled_bucket_fn(encoder_b, 8)
    encoder_a.dtype = torch.float32
    fn_a8_fp32 = _get_compiled_bucket_fn(encoder_a, 8)
    assert len({fn_a8, fn_a16, fn_b8, fn_a8_fp32}) == 4
    names = [name for name, _ in compiled]
    assert len(set(names)) == 4
    assert [name.rsplit("_", 1)[0] for name in names] == [
        "_audio_bucket_8",
        "_audio_bucket_16",
        "_audio_bucket_8",
        "_audio_bucket_8",
    ]
    assert all(
        kwargs == {"backend": "tpu", "fullgraph": True, "dynamic": False}
        for _, kwargs in compiled
    )


def test_cu_seqlens_grouping_respects_block_size() -> None:
    slices = [
        qwen3omni_thinker._AudioSlice(
            frame_start=idx * 50, frame_len=50, num_chunks=1, valid_tokens=7
        )
        for idx in range(70)
    ]
    groups = qwen3omni_thinker._group_slices(
        slices, [(s.num_chunks, 2) for s in slices], _AUDIO_CHUNK_BUCKETS[-1]
    )
    assert len(groups) == 2
    assert all(len(group) * 2 + 2 <= _CU_SEQLENS_BLOCK_SIZE for group in groups)


@pytest.mark.parametrize(
    ("max_audio_tokens", "expected"),
    [
        (0, ()),
        (8, (8,)),
        (9, (8, 16)),
        (32, (8, 16, 32)),
        (64, (8, 16, 32, 64)),
        (76, (8, 16, 32, 64)),
        (89, (8, 16, 32, 64, 128)),
        (8192, (8, 16, 32, 64, 128)),
    ],
)
def test_reachable_audio_buckets_respects_token_budget(
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    max_audio_tokens: int,
    expected: tuple[int, ...],
) -> None:
    assert _reachable_audio_buckets(tiny_audio_encoder, max_audio_tokens) == expected


@pytest.mark.parametrize(
    ("wrapped", "max_audio_tokens", "expected_buckets"),
    [
        pytest.param(False, 32, [8, 16, 32], id="standalone_32"),
        pytest.param(True, 64, [8, 16, 32, 64], id="wrapped_64"),
        pytest.param(False, 8192, [8, 16, 32, 64, 128], id="standalone_all"),
    ],
)
@torch.no_grad()
def test_maybe_precompile_audio_encoder_warms_reachable_buckets(
    patched_audio_encoder: None,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    monkeypatch: pytest.MonkeyPatch,
    wrapped: bool,
    max_audio_tokens: int,
    expected_buckets: list[int],
) -> None:
    def _fail_prepare(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("warmup must build host metadata directly")

    monkeypatch.setattr(tiny_audio_encoder, "prepare_encoder_metadata", _fail_prepare)
    labels: list[str] = []
    thinker = SimpleNamespace(audio_tower=tiny_audio_encoder)
    model = SimpleNamespace(thinker=thinker) if wrapped else thinker
    with _record_conv_buckets(tiny_audio_encoder) as seen:
        warmed = maybe_precompile_qwen3_omni_audio_encoder(
            model, max_audio_tokens, timed=_make_timed_recorder(labels)
        )
    assert labels == ["multimodal audio encoder"]
    assert list(warmed) == expected_buckets
    assert seen == expected_buckets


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
    monkeypatch: pytest.MonkeyPatch,
    skip_reason: str,
) -> None:
    labels: list[str] = []
    warnings: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        qwen3omni_thinker.logger,
        "warning_once",
        lambda *args: warnings.append(args),
    )
    with isolate_thinker_patch_targets():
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
        with _record_conv_buckets(tiny_audio_encoder) as seen:
            warmed = maybe_precompile_qwen3_omni_audio_encoder(
                model,
                0 if skip_reason == "zero_budget" else 2048,
                timed=_make_timed_recorder(labels),
            )
    assert warmed == ()
    assert labels == []
    assert seen == []
    assert len(warnings) == (1 if skip_reason == "unpatched_audio_encoder" else 0)


@pytest.mark.parametrize(
    ("audio_limit", "expect_called"),
    [(None, True), (1, True), (0, False)],
    ids=["no_mm_config", "audio_enabled", "audio_disabled"],
)
def test_precompile_omni_ar_encoders_respects_audio_limit(
    monkeypatch: pytest.MonkeyPatch, audio_limit: int | None, expect_called: bool
) -> None:
    calls: list[tuple[Any, int, Any]] = []

    def _record_precompile(
        model: Any, budget: int, *, timed: Any = None
    ) -> tuple[int, ...]:
        calls.append((model, budget, timed))
        return ()

    monkeypatch.setattr(
        qwen3omni_thinker,
        "maybe_precompile_qwen3_omni_audio_encoder",
        _record_precompile,
    )
    mm_config = (
        SimpleNamespace(
            get_limit_per_prompt=lambda m: audio_limit if m == "audio" else 0
        )
        if audio_limit is not None
        else None
    )
    sentinel = SimpleNamespace()
    timed = _make_timed_recorder([])
    precompile_omni_ar_encoders(sentinel, 512, multimodal_config=mm_config, timed=timed)
    assert calls == ([(sentinel, 512, timed)] if expect_called else [])


@pytest.mark.parametrize(
    ("val", "expected"),
    [
        (2048, 2048),
        (2049, 4096),
        (16384, 16384),
        (16385, 16896),
    ],
)
def test_select_bucket_falls_back_to_aligned_size(val: int, expected: int) -> None:
    assert _select_bucket(val, _VISION_PATCH_BUCKETS, align=512) == expected


@pytest.mark.parametrize(
    ("grid", "expected_chunks"),
    [
        pytest.param([[1, 20, 30]], [2048], id="small_image_600"),
        pytest.param([[1, 50, 60]], [4096], id="medium_image_3000"),
        pytest.param([[8, 20, 30]], [8192], id="video_4800"),
        pytest.param([[5, 64, 64]], [16384, 4096], id="video_split_4_plus_1"),
        pytest.param([[1, 20, 30]] * 30, [16384, 2048], id="pack_30_images"),
        pytest.param(
            [[5, 64, 64], [1, 20, 30]],
            [16384, 8192],
            id="split_video_tail_packed_with_image",
        ),
        pytest.param([[130, 8, 8]], [8192, 2048], id="cu_seqlens_126_frame_split"),
    ],
)
@torch.no_grad()
def test_qwen3_omni_vit_frame_chunking_and_parity(
    omni_ctx: None,
    monkeypatch: pytest.MonkeyPatch,
    grid: list[list[int]],
    expected_chunks: list[int],
) -> None:
    """Verify ViT bucketing, greedy item packing, frame chunking, and parity."""
    orig_vit_forward = Qwen3Omni_VisionTransformer.forward
    assert maybe_patch_qwen3_omni_thinker(THINKER_ARCHS) is True

    torch.manual_seed(0)
    cfg = TINY_VISION_CONFIG
    vit_patched = Qwen3Omni_VisionTransformer(cfg, norm_eps=1e-6).eval()
    init_test_weights(vit_patched, seed=0)
    vit_ref = Qwen3Omni_VisionTransformer(cfg, norm_eps=1e-6).eval()
    vit_ref.load_state_dict(vit_patched.state_dict())
    vit_ref.forward = MethodType(orig_vit_forward, vit_ref)

    seen_shapes: list[int] = []
    seen_meta: list[tuple[tuple[int, ...], Any]] = []
    orig_fwd_meta = vit_patched.forward_with_encoder_metadata

    def _spy_fwd_meta(x_in: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
        seen_meta.append((tuple(meta["cu_seqlens"].shape), meta["max_seqlen"]))
        return orig_fwd_meta(x_in, meta)

    monkeypatch.setattr(vit_patched, "forward_with_encoder_metadata", _spy_fwd_meta)
    handle = vit_patched.blocks[0].register_forward_hook(
        lambda _mod, args, _out: seen_shapes.append(int(args[0].shape[0]))
    )
    total_patches = sum(t * h * w for t, h, w in grid)
    patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size**2
    generator = torch.Generator().manual_seed(total_patches)
    x = torch.randn(total_patches, patch_dim, generator=generator)
    grid_tensor = torch.tensor(grid, dtype=torch.int32)

    monkeypatch.setattr(nn.Module, "cpu", _forbid_module_cpu)
    try:
        with native_ops_on_cpu(vit_patched, vit_ref):
            out_patched = vit_patched(x, grid_tensor)
            out_ref = vit_ref(x, grid_tensor)
    finally:
        handle.remove()

    assert seen_shapes == expected_chunks
    assert seen_meta == [((_CU_SEQLENS_BLOCK_SIZE,), None)] * len(expected_chunks)
    assert out_patched.shape == out_ref.shape
    assert torch.allclose(out_patched, out_ref, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_qwen3_omni_vit_edge_cases(
    omni_ctx: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify encoder_metadata passthrough, list grid, empty grid, and validation."""
    assert maybe_patch_qwen3_omni_thinker(THINKER_ARCHS) is True
    cfg = TINY_VISION_CONFIG
    vit = Qwen3Omni_VisionTransformer(cfg, norm_eps=1e-6).eval()
    init_test_weights(vit, seed=0)
    patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size**2

    # 1. Explicit encoder_metadata bypasses bucketing directly.
    sentinel_meta = {"cu_seqlens": torch.tensor([0, 4], dtype=torch.int32)}
    sentinel_out = torch.ones(1, cfg.out_hidden_size * 3)
    seen_passthrough: list[dict[str, Any]] = []
    orig_fwd_meta = vit.forward_with_encoder_metadata

    def _record_passthrough(_x_in: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
        seen_passthrough.append(meta)
        return sentinel_out

    monkeypatch.setattr(vit, "forward_with_encoder_metadata", _record_passthrough)
    assert vit(torch.zeros(4, patch_dim), None, encoder_metadata=sentinel_meta) is (
        sentinel_out
    )
    assert seen_passthrough == [sentinel_meta]

    # 2. Oversized single frame (> 16384) falls back to 512-aligned bucket.
    oversized_shapes: list[int] = []
    monkeypatch.setattr(vit, "prepare_encoder_metadata", lambda _grid: {})

    def _record_oversized(x_in: torch.Tensor, _meta: dict[str, Any]) -> torch.Tensor:
        oversized_shapes.append(x_in.shape[0])
        return torch.zeros(x_in.shape[0] // 4, cfg.out_hidden_size * 3)

    monkeypatch.setattr(vit, "forward_with_encoder_metadata", _record_oversized)
    out_over = vit(torch.zeros(16900, patch_dim), [[1, 130, 130]])
    assert oversized_shapes == [17408]
    assert out_over.shape == (16900 // 4, cfg.out_hidden_size * 3)

    # Restore real forward_with_encoder_metadata for remaining checks.
    monkeypatch.setattr(vit, "forward_with_encoder_metadata", orig_fwd_meta)

    # 3. Missing grid_thw without encoder_metadata raises ValueError.
    with pytest.raises(ValueError, match="grid_thw is required"):
        vit(torch.zeros(4, patch_dim), None)

    # 4. Mismatched grid coverage raises RuntimeError matching upstream.
    with pytest.raises(
        RuntimeError, match="vision grid covers 16 patches, input has 8"
    ):
        vit(torch.zeros(8, patch_dim), [[1, 4, 4]])

    # 5. Empty grid returns empty tensor with DeepStack output width.
    empty_out = vit(torch.empty(0, patch_dim), torch.empty((0, 3), dtype=torch.int32))
    assert empty_out.shape == (0, cfg.out_hidden_size * 3)

    # 6. Thinker mixin _process_image_input / _process_video_input reach patched ViT.
    holder = SimpleNamespace(visual=vit)
    with native_ops_on_cpu(vit):
        img_out = Qwen3OmniMoeConditionalGenerationMixin._process_image_input(
            holder,
            {
                "type": "pixel_values",
                "pixel_values": torch.randn(16, patch_dim),
                "image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.int32),
            },
        )
        vid_out = Qwen3OmniMoeConditionalGenerationMixin._process_video_input(
            holder,
            {
                "type": "pixel_values_videos",
                "pixel_values_videos": torch.randn(32, patch_dim),
                "video_grid_thw": torch.tensor([[2, 4, 4]], dtype=torch.int32),
            },
        )
    assert len(img_out) == 1
    assert img_out[0].shape == (4, cfg.out_hidden_size * 3)
    assert len(vid_out) == 1
    assert vid_out[0].shape == (8, cfg.out_hidden_size * 3)


@pytest.mark.parametrize(
    ("max_vision_tokens", "expected"),
    [
        (0, ()),
        (512, (2048,)),
        (513, (2048, 4096)),
        (2048, (2048, 4096, 8192)),
        (8192, (2048, 4096, 8192, 16384)),
    ],
)
def test_reachable_vision_buckets(
    max_vision_tokens: int, expected: tuple[int, ...]
) -> None:
    visual = SimpleNamespace(spatial_merge_size=2)
    assert _reachable_vision_buckets(visual, max_vision_tokens) == expected


@pytest.mark.parametrize(
    ("bucket_patches", "merge_size", "expected"),
    [
        (2048, 2, (32, 64)),
        (4096, 2, (64, 64)),
        (8192, 2, (64, 128)),
        (16384, 2, (128, 128)),
    ],
)
def test_vision_dummy_grid_hw(
    bucket_patches: int, merge_size: int, expected: tuple[int, int]
) -> None:
    height, width = _vision_dummy_grid_hw(bucket_patches, merge_size)
    assert (height, width) == expected
    assert height * width == bucket_patches
    assert height % merge_size == 0
    assert width % merge_size == 0


def test_vision_dummy_grid_hw_rejects_unfactorable_bucket() -> None:
    with pytest.raises(ValueError, match="Cannot factor"):
        _vision_dummy_grid_hw(2048, 3)


@pytest.mark.parametrize("wrapped", [False, True], ids=["standalone", "wrapped_stage0"])
@torch.no_grad()
def test_maybe_precompile_vision_encoder_warms_reachable_buckets(
    omni_ctx: None,
    wrapped: bool,
) -> None:
    assert maybe_patch_qwen3_omni_thinker(THINKER_ARCHS) is True
    vit = Qwen3Omni_VisionTransformer(TINY_VISION_CONFIG, norm_eps=1e-6).eval()
    init_test_weights(vit, seed=0)
    labels: list[str] = []
    seen_buckets: list[int] = []
    thinker = SimpleNamespace(visual=vit)
    model = SimpleNamespace(thinker=thinker) if wrapped else thinker

    handle = vit.blocks[0].register_forward_pre_hook(
        lambda _m, args: seen_buckets.append(int(args[0].shape[0]))
    )
    try:
        with native_ops_on_cpu(vit):
            warmed = maybe_precompile_qwen3_omni_vision_encoder(
                model,
                1024,
                timed=_make_timed_recorder(labels),
            )
    finally:
        handle.remove()

    assert labels == ["multimodal vision encoder"]
    assert warmed == (2048, 4096)
    assert seen_buckets == [2048, 4096]


@pytest.mark.parametrize(
    "skip_reason",
    [
        "no_vision_encoder",
        "talker_thinker_none",
        "unpatched_vision_encoder",
        "zero_budget",
    ],
)
@torch.no_grad()
def test_maybe_precompile_vision_encoder_skips_when_not_applicable(
    omni_ctx: None,
    skip_reason: str,
) -> None:
    vit = Qwen3Omni_VisionTransformer(TINY_VISION_CONFIG, norm_eps=1e-6).eval()
    if skip_reason != "unpatched_vision_encoder":
        maybe_patch_qwen3_omni_thinker(THINKER_ARCHS)
    if skip_reason == "no_vision_encoder":
        model: Any = SimpleNamespace()
    elif skip_reason == "talker_thinker_none":
        model = SimpleNamespace(thinker=None)
    else:
        model = SimpleNamespace(thinker=SimpleNamespace(visual=vit))
    labels: list[str] = []
    seen_buckets: list[int] = []
    handle = vit.blocks[0].register_forward_pre_hook(
        lambda _m, args: seen_buckets.append(int(args[0].shape[0]))
    )
    try:
        warmed = maybe_precompile_qwen3_omni_vision_encoder(
            model,
            0 if skip_reason == "zero_budget" else 2048,
            timed=_make_timed_recorder(labels),
        )
    finally:
        handle.remove()

    assert warmed == ()
    assert labels == []
    assert seen_buckets == []
