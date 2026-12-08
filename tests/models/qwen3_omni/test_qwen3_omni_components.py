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
"""TPU vs. float32 CPU parity and recompile tests for Qwen3-Omni components."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import MethodType, SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import Qwen3OmniMoeAudioEncoderConfig
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeVisionEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder as HfQwen3OmniMoeAudioEncoder,
)
from vllm.multimodal.utils import set_mm_embedding_modality
from vllm_omni.model_executor.models.common.qwen3_code_predictor import (
    CodePredictorWrapper,
    CodePredictorWrapperConfig,
)
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3Omni_VisionTransformer,
    Qwen3OmniMoeAudioEncoder,
    _get_feat_extract_output_lengths,
)

from tests.models.qwen3_omni.utils import (
    TINY_CP_CONFIG,
    init_linear_weights,
    isolate_talker_patch_targets,
)
from tests.omni_test_utils import (
    assert_all_loaded,
    assert_parity,
    build_qwen3_omni_thinker_stub,
    init_test_weights,
    isolate_thinker_patch_targets,
    native_ops_on_cpu,
)
from vllm_omni_torchtpu.patches.qwen3omni_talker import (
    maybe_patch_qwen3_omni_talker,
)
from vllm_omni_torchtpu.patches.qwen3omni_thinker import (
    _padded_audio_forward_with_encoder_metadata,
    _padded_vit_forward,
    maybe_patch_qwen3_omni_thinker,
    maybe_precompile_qwen3_omni_audio_encoder,
    maybe_precompile_qwen3_omni_vision_encoder,
)
from vllm_omni_torchtpu.worker.tpu_ar_model_runner import TPUARModelRunner

AUDIO_CONFIG = Qwen3OmniMoeAudioEncoderConfig(
    num_mel_bins=128,
    d_model=128,
    encoder_layers=2,
    encoder_attention_heads=4,
    encoder_ffn_dim=256,
    downsample_hidden_size=64,
    output_dim=128,
    n_window=50,
    n_window_infer=400,
)

VISION_CONFIG = Qwen3OmniMoeVisionEncoderConfig(
    depth=2,
    hidden_size=128,
    intermediate_size=256,
    num_heads=4,
    in_channels=3,
    image_size=256,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
    out_hidden_size=128,
    num_position_embeddings=256,
    apply_vit_abs_pos_embed=True,
    deepstack_visual_indexes=[0, 1],
)

# Exercises all 5 buckets (8, 16, 32, 64, 128), sub-second odd/even CNN widths
# ([50], [79]), multi-clip packing ([800, 801], [801, 800], [2000, 2000]), and
# >128 multi-pass splits with dead-segment isolation ([12801, 200], [25601, 200]).
PARITY_CASES = [
    pytest.param([50], [8], id="50"),
    pytest.param([79], [8], id="79"),
    pytest.param([800], [8], id="800"),
    pytest.param([801], [16], id="801"),
    pytest.param([800, 801], [32], id="800_801"),
    pytest.param([801, 800], [32], id="801_800"),
    pytest.param([2000, 2000], [64], id="2000_2000"),
    pytest.param([12800], [128], id="12800"),
    pytest.param([12801, 200], [128, 8], id="12801_200"),
    pytest.param([25601, 200], [128, 128, 8], id="25601_200"),
]

# Small/medium images, multi-item packing, medium video, >16384 multi-chunk
# video, and >126-frame cu_seqlens budget split.
VISION_PARITY_CASES = [
    pytest.param([[1, 20, 30]], [2048], id="small_image_600"),
    pytest.param([[1, 20, 30], [1, 20, 30]], [2048], id="packed_two_images"),
    pytest.param([[1, 50, 60]], [4096], id="medium_image_3000"),
    pytest.param([[8, 20, 30]], [8192], id="video_4800"),
    pytest.param([[5, 64, 64]], [16384, 4096], id="video_split_4_plus_1"),
    pytest.param([[130, 8, 8]], [8192, 2048], id="cu_seqlens_126_frame_split"),
]

# (max relative L2, max abs) vs float32 HF CPU reference on TPU v6e and v7x.
ATTN_LIMITS = (1.0e-2, 3.0e-3)
LAYER_LIMITS = (8.0e-3, 5.5e-2)
END_TO_END_LIMITS = (1.5e-2, 3.5e-3)

# (max relative L2, max abs) vs float32 CPU reference (~2.5x measured on TPU
# v6e across single-image, short-video, and multi-chunk video grids:
# measured rel_l2<=8e-3, max_abs<=6e-3).
VISION_LIMITS = (2.0e-2, 1.5e-2)


class _TrackingBuckets(
    dict[tuple[int, torch.dtype], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]
):
    """Dict subclass recording each compiled bucket key used during a forward call."""

    def __init__(self) -> None:
        super().__init__()
        self.used: list[int] = []

    def get(self, key: tuple[int, torch.dtype], default: Any = None) -> Any:
        val = super().get(key, default)
        if val is not None:
            self.used.append(key[0])
        return val

    def __setitem__(
        self,
        key: tuple[int, torch.dtype],
        value: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        self.used.append(key[0])
        super().__setitem__(key, value)


def _make_mel_features(n_frames: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(AUDIO_CONFIG.num_mel_bins, n_frames, generator=generator)


def _run_tpu_audio_with_metadata(
    encoder: Qwen3OmniMoeAudioEncoder,
    clip_lengths: list[int],
    *,
    features: torch.Tensor | None = None,
) -> torch.Tensor:
    if features is None:
        features = torch.cat(
            [_make_mel_features(n, seed=idx) for idx, n in enumerate(clip_lengths)],
            dim=1,
        )
    metadata = encoder.prepare_encoder_metadata(clip_lengths)
    out = encoder.forward_with_encoder_metadata(
        features.to(device="tpu", dtype=torch.bfloat16), metadata
    )
    torch.accelerator.synchronize()
    return out


def _assert_audio_parity(
    tpu: Qwen3OmniMoeAudioEncoder,
    ref: HfQwen3OmniMoeAudioEncoder,
    clip_lengths: list[int],
    *,
    label: str,
    features: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> None:
    if features is None:
        features = torch.cat(
            [_make_mel_features(n, seed=idx) for idx, n in enumerate(clip_lengths)],
            dim=1,
        )
    ref_lens = torch.tensor(clip_lengths, dtype=torch.long)
    reference = ref(features, ref_lens).last_hidden_state
    if out is None:
        out = _run_tpu_audio_with_metadata(tpu, clip_lengths, features=features)
    expected_tokens = int(_get_feat_extract_output_lengths(ref_lens).sum())
    assert out.device.type == "tpu"
    assert out.shape == (expected_tokens, AUDIO_CONFIG.output_dim)
    assert_parity(
        out,
        reference,
        name=label,
        max_rel_l2=END_TO_END_LIMITS[0],
        max_abs=END_TO_END_LIMITS[1],
    )


@pytest.fixture(scope="module")
def patched_thinker(
    omni_ctx: None,
) -> Iterator[
    tuple[
        Callable[..., torch.Tensor],
        Callable[..., Any],
        Callable[..., torch.Tensor],
    ]
]:
    if not torch.accelerator.is_available():
        pytest.fail("Needs a TPU.")
    upstream_audio = Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
    upstream_prepare = Qwen3OmniMoeAudioEncoder.prepare_encoder_metadata
    upstream_vit = Qwen3Omni_VisionTransformer.forward
    assert upstream_audio is not _padded_audio_forward_with_encoder_metadata
    assert upstream_vit is not _padded_vit_forward
    with isolate_thinker_patch_targets():
        maybe_patch_qwen3_omni_thinker(["Qwen3OmniMoeForConditionalGeneration"])
        assert (
            Qwen3OmniMoeAudioEncoder.forward_with_encoder_metadata
            is _padded_audio_forward_with_encoder_metadata
        )
        assert Qwen3Omni_VisionTransformer.forward is _padded_vit_forward
        yield upstream_audio, upstream_prepare, upstream_vit


@pytest.fixture(scope="module")
def encoders(
    patched_thinker: tuple[
        Callable[..., torch.Tensor],
        Callable[..., Any],
        Callable[..., torch.Tensor],
    ],
) -> Iterator[
    tuple[
        Qwen3OmniMoeAudioEncoder,
        HfQwen3OmniMoeAudioEncoder,
        Callable[..., torch.Tensor],
        Callable[..., Any],
    ]
]:
    upstream_forward_with_metadata, upstream_prepare_metadata, _ = patched_thinker
    torch.manual_seed(0)
    ref = HfQwen3OmniMoeAudioEncoder(AUDIO_CONFIG).eval()

    tpu = Qwen3OmniMoeAudioEncoder(AUDIO_CONFIG).eval()
    loaded = tpu.load_weights(ref.named_parameters())
    assert_all_loaded(loaded, tpu)
    tpu = tpu.to(device="tpu", dtype=torch.bfloat16)
    tpu._tpu_compiled_buckets = _TrackingBuckets()
    yield tpu, ref, upstream_forward_with_metadata, upstream_prepare_metadata


@contextmanager
def _assert_no_tpu_compiles(context: str) -> Iterator[None]:
    torch.accelerator.synchronize()
    xla_before = len(torch.tpu._get_cache_stats().per_entry_stats)
    dynamo_before = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    yield
    torch.accelerator.synchronize()
    xla_after = len(torch.tpu._get_cache_stats().per_entry_stats)
    dynamo_after = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    assert xla_after == xla_before, f"{context}: XLA {xla_before} -> {xla_after}"
    assert dynamo_after == dynamo_before, (
        f"{context}: Dynamo {dynamo_before} -> {dynamo_after}"
    )


@torch.no_grad()
def test_audio_encoder_layer_matches_cpu_reference(encoders) -> None:
    tpu, ref, _, _ = encoders
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(105, AUDIO_CONFIG.d_model, generator=generator)
    cu_seqlens_cpu = torch.tensor([0, 104, 105], dtype=torch.int32)
    cu_seqlens_tpu = cu_seqlens_cpu.to("tpu")
    max_seqlen = 104

    ref_attn = ref.layers[0].self_attn(hidden, cu_seqlens_cpu, max_seqlen=max_seqlen)
    tpu_attn = tpu.layers[0].self_attn(
        hidden.to(device="tpu", dtype=torch.bfloat16),
        cu_seqlens_tpu,
        max_seqlen=max_seqlen,
    )
    assert_parity(
        tpu_attn,
        ref_attn,
        name="layers.0.self_attn",
        max_rel_l2=ATTN_LIMITS[0],
        max_abs=ATTN_LIMITS[1],
    )

    ref_layer = ref.layers[0](hidden, cu_seqlens_cpu, max_seqlen=max_seqlen)[0]
    tpu_layer = tpu.layers[0](
        hidden.to(device="tpu", dtype=torch.bfloat16),
        cu_seqlens_tpu,
        max_seqlen=max_seqlen,
    )
    assert_parity(
        tpu_layer,
        ref_layer,
        name="layers.0",
        max_rel_l2=LAYER_LIMITS[0],
        max_abs=LAYER_LIMITS[1],
    )


@pytest.mark.parametrize(
    ("max_audio_tokens", "expected_buckets", "probe_frames", "probe_bucket"),
    [(64, [8, 16, 32, 64], 250, 8), (8192, [8, 16, 32, 64, 128], 9500, 128)],
    ids=["budget_64", "budget_8192"],
)
@torch.no_grad()
def test_audio_encoder_precompile_warms_reachable_buckets_on_tpu(
    encoders,
    monkeypatch: pytest.MonkeyPatch,
    max_audio_tokens: int,
    expected_buckets: list[int],
    probe_frames: int,
    probe_bucket: int,
) -> None:
    """Verify runner audio precompile warms cold TPU buckets before unseen lengths."""
    tpu, ref, _, _ = encoders
    tracking = _TrackingBuckets()
    monkeypatch.setattr(tpu, "_tpu_compiled_buckets", tracking)

    warmed = maybe_precompile_qwen3_omni_audio_encoder(
        SimpleNamespace(audio_tower=tpu), max_audio_tokens
    )
    assert list(warmed) == expected_buckets
    assert tracking.used == expected_buckets
    assert sorted(bucket for bucket, _ in tracking) == expected_buckets

    features = _make_mel_features(probe_frames, seed=0)
    probe_key = (probe_bucket, tpu.dtype)
    compiled_fn_before = tracking[probe_key]
    tracking.used.clear()
    with _assert_no_tpu_compiles(f"precompiled bucket {probe_bucket}"):
        out = _run_tpu_audio_with_metadata(tpu, [probe_frames], features=features)
    assert tracking.used == [probe_bucket]
    assert tracking[probe_key] is compiled_fn_before
    _assert_audio_parity(
        tpu,
        ref,
        [probe_frames],
        label=f"precompiled audio encoder ({probe_frames} frames)",
        features=features,
        out=out,
    )


@pytest.mark.parametrize(("clip_lengths", "expected_buckets"), PARITY_CASES)
@torch.no_grad()
def test_audio_encoder_matches_cpu_reference(
    encoders, clip_lengths: list[int], expected_buckets: list[int]
) -> None:
    tpu, ref, _, _ = encoders
    tracking = tpu._tpu_compiled_buckets
    tracking.used.clear()
    _assert_audio_parity(
        tpu, ref, clip_lengths, label=f"audio encoder ({clip_lengths} frames)"
    )
    assert tracking.used == expected_buckets


@torch.no_grad()
def test_audio_encoder_forward_entrypoint_matches_cpu_reference(encoders) -> None:
    """Verify forward() with TPU feature_lens routes through static bucketing."""
    tpu, ref, _, _ = encoders
    clip_lengths = [800, 801]
    features = torch.cat(
        [_make_mel_features(n, seed=idx) for idx, n in enumerate(clip_lengths)],
        dim=1,
    )
    feature_lens = torch.tensor(clip_lengths, dtype=torch.long, device="tpu")
    aftercnn_lens = _get_feat_extract_output_lengths(
        torch.tensor(clip_lengths, dtype=torch.long)
    ).to("tpu")
    tracking = tpu._tpu_compiled_buckets
    tracking.used.clear()
    out = tpu(
        features.to(device="tpu", dtype=torch.bfloat16), feature_lens, aftercnn_lens
    )
    torch.accelerator.synchronize()
    assert tracking.used == [32]
    _assert_audio_parity(
        tpu,
        ref,
        clip_lengths,
        label="audio encoder forward() ([800, 801] frames)",
        features=features,
        out=out,
    )


@torch.no_grad()
def test_audio_encoder_empty_inputs_on_tpu(encoders) -> None:
    tpu, _, _, _ = encoders
    out = tpu.forward_with_encoder_metadata(
        torch.zeros((AUDIO_CONFIG.num_mel_bins, 0), device="tpu", dtype=torch.bfloat16),
        {"chunk_lengths": [], "aftercnn_lens": []},
    )
    assert out.device.type == "tpu"
    assert out.dtype == torch.bfloat16
    assert out.shape == (0, AUDIO_CONFIG.output_dim)


@torch.no_grad()
def test_audio_encoder_enforce_eager_on_tpu(
    encoders, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify enforce_eager=True skips bucket compilation while preserving parity."""
    tpu, ref, _, _ = encoders
    monkeypatch.setattr(Qwen3OmniMoeAudioEncoder, "_tpu_enforce_eager", True)
    monkeypatch.setattr(tpu, "_tpu_compiled_buckets", {})
    _assert_audio_parity(tpu, ref, [250], label="audio encoder eager (250 frames)")
    assert tpu._tpu_compiled_buckets == {}


@torch.no_grad()
def test_audio_encoder_static_bucketing_avoids_tpu_recompiles(
    encoders, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Varied clip lengths within a warmed bucket trigger 0 TPU recompiles."""
    tpu, _, upstream_forward_with_metadata, upstream_prepare_metadata = encoders
    _run_tpu_audio_with_metadata(tpu, [420])
    _run_tpu_audio_with_metadata(tpu, [920])

    with _assert_no_tpu_compiles("varied clip lengths within warmed buckets"):
        for clip_lengths in ([520], [620], [720], [1120], [1320], [1520]):
            _run_tpu_audio_with_metadata(tpu, clip_lengths)

    # Confirm unpatched upstream recompiles on a distinct length (non-vacuous).
    monkeypatch.setattr(
        Qwen3OmniMoeAudioEncoder,
        "forward_with_encoder_metadata",
        upstream_forward_with_metadata,
    )
    monkeypatch.setattr(
        Qwen3OmniMoeAudioEncoder,
        "prepare_encoder_metadata",
        upstream_prepare_metadata,
    )
    _run_tpu_audio_with_metadata(tpu, [420])
    before = len(torch.tpu._get_cache_stats().per_entry_stats)
    _run_tpu_audio_with_metadata(tpu, [620])
    assert len(torch.tpu._get_cache_stats().per_entry_stats) > before


@pytest.mark.parametrize(
    ("use_parallel_embedding", "use_projection", "talker_hidden_size", "return_proj"),
    [
        (True, False, TINY_CP_CONFIG.hidden_size, True),
        (False, True, 48, False),
    ],
    ids=["qwen3_omni_default", "projected_codes_only"],
)
def test_code_predictor_wrapper_on_tpu_matches_cpu_reference(
    omni_ctx: None,
    use_parallel_embedding: bool,
    use_projection: bool,
    talker_hidden_size: int,
    return_proj: bool,
) -> None:
    """Patched CodePredictorWrapper matches unpatched CPU reference on TPU inputs."""
    if not torch.accelerator.is_available():
        pytest.fail("Needs a TPU to verify CodePredictorWrapper TPU offload.")

    with isolate_talker_patch_targets():
        torch.manual_seed(0)
        wrapper_cfg = CodePredictorWrapperConfig(
            use_parallel_embedding=use_parallel_embedding,
            use_projection=use_projection,
            use_cuda_graphs=False,
            return_proj_buf=return_proj,
        )
        # Run reference BEFORE installing the TPU patch to avoid self-comparison.
        ref_wrapper = CodePredictorWrapper(
            vllm_config=SimpleNamespace(model_config=SimpleNamespace()),
            cp_config=TINY_CP_CONFIG,
            wrapper_config=wrapper_cfg,
            talker_hidden_size=talker_hidden_size,
        ).eval()
        init_linear_weights(ref_wrapper, seed=0)
        ref_wrapper.set_sampling_params(do_sample=False)

        layer0_code = torch.tensor([[3], [5]], dtype=torch.long)
        layer0_embed = torch.randn(2, 1, talker_hidden_size)
        last_talker_hidden = torch.randn(2, 1, talker_hidden_size)
        sample_uniforms = torch.rand(
            2, TINY_CP_CONFIG.num_code_groups - 1, TINY_CP_CONFIG.vocab_size
        )

        with torch.no_grad():
            ref_out = ref_wrapper(
                layer0_code=layer0_code,
                layer0_embed=layer0_embed,
                last_talker_hidden=last_talker_hidden,
                do_sample=True,
                sample_uniforms=sample_uniforms,
            )

        assert (
            maybe_patch_qwen3_omni_talker(["Qwen3OmniMoeForConditionalGeneration"])
            is True
        )

        tpu_dev = torch.device("tpu")
        tpu_wrapper = CodePredictorWrapper(
            vllm_config=SimpleNamespace(model_config=SimpleNamespace()),
            cp_config=TINY_CP_CONFIG,
            wrapper_config=wrapper_cfg,
            talker_hidden_size=talker_hidden_size,
        ).eval()
        tpu_wrapper.load_state_dict(ref_wrapper.state_dict())
        tpu_wrapper.set_sampling_params(do_sample=False)
        tpu_wrapper = tpu_wrapper.to(tpu_dev)

        with torch.no_grad():
            tpu_out = tpu_wrapper(
                layer0_code=layer0_code.to(tpu_dev),
                layer0_embed=layer0_embed.to(tpu_dev),
                last_talker_hidden=last_talker_hidden.to(tpu_dev),
                do_sample=True,
                sample_uniforms=sample_uniforms.to(tpu_dev),
            )

        assert next(tpu_wrapper.parameters()).device.type == "cpu"
        if return_proj:
            ref_codes, ref_proj = ref_out
            tpu_codes, tpu_proj = tpu_out
            assert tpu_codes.device.type == "tpu"
            assert tpu_proj.device.type == "tpu"
            assert torch.equal(tpu_codes.cpu(), ref_codes)
            assert_parity(
                tpu_proj,
                ref_proj,
                name="CodePredictorWrapper proj_buf",
                max_rel_l2=1e-4,
                max_abs=1e-4,
            )
        else:
            assert isinstance(tpu_out, torch.Tensor)
            assert tpu_out.device.type == "tpu"
            assert torch.equal(tpu_out.cpu(), ref_out)


def test_patched_talker_preprocess_moves_tpu_codes_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patched talker_preprocess offloads a real TPU codes tensor to CPU."""
    if not torch.accelerator.is_available():
        pytest.fail("Needs a TPU to verify talker_preprocess CPU offload.")

    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import (
        Qwen3OmniMoeForConditionalGeneration,
    )

    tpu_dev = torch.device("tpu")
    expected = torch.randint(0, 64, (3, 16), dtype=torch.long)

    def _fake_orig(self, input_ids, input_embeds, *args, **kwargs):
        return input_ids, input_embeds, {"codes": {"audio": expected.to(tpu_dev)}}

    with isolate_talker_patch_targets():
        monkeypatch.setattr(
            Qwen3OmniMoeForConditionalGeneration, "talker_preprocess", _fake_orig
        )
        assert (
            maybe_patch_qwen3_omni_talker(["Qwen3OmniMoeForConditionalGeneration"])
            is True
        )
        in_ids = torch.tensor([1, 2, 3], dtype=torch.long, device=tpu_dev)
        in_embeds = torch.randn(3, 8, device=tpu_dev)
        _, _, update_dict = Qwen3OmniMoeForConditionalGeneration.talker_preprocess(
            SimpleNamespace(), in_ids, in_embeds
        )
        got = update_dict["codes"]["audio"]
        assert got.device.type == "cpu"
        assert torch.equal(got, expected)


@pytest.fixture(scope="module")
def vision_encoders(
    patched_thinker: tuple[
        Callable[..., torch.Tensor],
        Callable[..., Any],
        Callable[..., torch.Tensor],
    ],
) -> Iterator[tuple[Qwen3Omni_VisionTransformer, Qwen3Omni_VisionTransformer]]:
    _, _, orig_vit_forward = patched_thinker
    torch.manual_seed(0)
    vit_cpu = Qwen3Omni_VisionTransformer(VISION_CONFIG, norm_eps=1e-6).eval()
    init_test_weights(vit_cpu, seed=0)
    vit_cpu.forward = MethodType(orig_vit_forward, vit_cpu)

    vit_tpu = Qwen3Omni_VisionTransformer(VISION_CONFIG, norm_eps=1e-6).eval()
    vit_tpu.load_state_dict(vit_cpu.state_dict())
    vit_tpu = vit_tpu.to(device="tpu", dtype=torch.bfloat16)
    yield vit_tpu, vit_cpu


@pytest.mark.parametrize(("grid", "expected_buckets"), VISION_PARITY_CASES)
@torch.no_grad()
def test_vision_encoder_matches_cpu_reference(
    vision_encoders: tuple[Qwen3Omni_VisionTransformer, Qwen3Omni_VisionTransformer],
    grid: list[list[int]],
    expected_buckets: list[int],
) -> None:
    """Verify Qwen3Omni_VisionTransformer TPU bucketing and chunking vs CPU."""
    vit_tpu, vit_cpu = vision_encoders
    total_patches = sum(t * h * w for t, h, w in grid)
    patch_dim = (
        VISION_CONFIG.in_channels
        * VISION_CONFIG.temporal_patch_size
        * VISION_CONFIG.patch_size**2
    )
    generator = torch.Generator().manual_seed(total_patches)
    pixels = (
        torch.randn(total_patches, patch_dim, generator=generator)
        .to(torch.bfloat16)
        .float()
    )
    grid_tensor = torch.tensor(grid, dtype=torch.int32)

    seen_buckets: list[int] = []
    handle = vit_tpu.blocks[0].register_forward_pre_hook(
        lambda _mod, args: seen_buckets.append(int(args[0].shape[0]))
    )
    try:
        with native_ops_on_cpu(vit_cpu):
            ref_out = vit_cpu(pixels, grid_tensor)
        tpu_out = vit_tpu(pixels.to(device="tpu", dtype=torch.bfloat16), grid_tensor)
        torch.accelerator.synchronize()
    finally:
        handle.remove()

    assert seen_buckets == expected_buckets
    assert tpu_out.device.type == "tpu"
    assert_parity(
        tpu_out,
        ref_out,
        name=f"vision encoder grid={grid}",
        max_rel_l2=VISION_LIMITS[0],
        max_abs=VISION_LIMITS[1],
    )


@torch.no_grad()
def test_vision_encoder_reuses_compiled_graph_within_bucket(
    vision_encoders: tuple[Qwen3Omni_VisionTransformer, Qwen3Omni_VisionTransformer],
) -> None:
    """Two distinct image resolutions in the same 2048 bucket reuse the TPU graph."""
    vit_tpu, _ = vision_encoders
    patch_dim = (
        VISION_CONFIG.in_channels
        * VISION_CONFIG.temporal_patch_size
        * VISION_CONFIG.patch_size**2
    )

    def _run(h: int, w: int) -> None:
        pixels = torch.randn(h * w, patch_dim, device="tpu", dtype=torch.bfloat16)
        out = vit_tpu(pixels, torch.tensor([[1, h, w]], dtype=torch.int32))
        assert out.shape[0] == (h * w) // (VISION_CONFIG.spatial_merge_size**2)
        torch.accelerator.synchronize()

    # Warm up bucket 2048 (600 patches) before measuring XLA cache growth.
    _run(20, 30)
    xla_before = len(torch.tpu._get_cache_stats().per_entry_stats)
    _run(24, 32)  # 768 patches -> same 2048 bucket
    xla_after = len(torch.tpu._get_cache_stats().per_entry_stats)
    assert xla_after == xla_before, (
        f"Unexpected XLA cache growth within 2048 vision bucket: "
        f"{xla_before} -> {xla_after}"
    )


@torch.no_grad()
def test_vision_precompile_warms_reachable_buckets_on_tpu(
    vision_encoders: tuple[Qwen3Omni_VisionTransformer, Qwen3Omni_VisionTransformer],
) -> None:
    """Precompiling reachable vision buckets avoids recompiles on a real TPU probe."""
    vit_tpu, _ = vision_encoders
    warmed = maybe_precompile_qwen3_omni_vision_encoder(
        SimpleNamespace(thinker=SimpleNamespace(visual=vit_tpu)), 512
    )
    assert warmed == (2048,)
    torch.accelerator.synchronize()
    xla_before = len(torch.tpu._get_cache_stats().per_entry_stats)
    patch_dim = (
        VISION_CONFIG.in_channels
        * VISION_CONFIG.temporal_patch_size
        * VISION_CONFIG.patch_size**2
    )
    pixels = torch.randn(16 * 24, patch_dim, device="tpu", dtype=torch.bfloat16)
    out = vit_tpu(pixels, torch.tensor([[1, 16, 24]], dtype=torch.int32))
    assert out.shape[0] == (16 * 24) // (VISION_CONFIG.spatial_merge_size**2)
    torch.accelerator.synchronize()
    xla_after = len(torch.tpu._get_cache_stats().per_entry_stats)
    assert xla_after == xla_before


@pytest.mark.parametrize(
    (
        "input_ids_list",
        "vis_positions",
        "aud_positions",
        "vis_modality",
        "wrap_thinker",
    ),
    [
        pytest.param(
            [1, 10, 10, 11, 10, 11, 2, 3],
            [1, 2, 4],
            [3, 5],
            "video",
            False,
            id="interleaved_video_audio",
        ),
        pytest.param(
            [1, 12, 12, 2, 11, 11, 3, 4],
            [1, 2],
            [4, 5],
            "image",
            False,
            id="non_interleaved_image_audio",
        ),
        pytest.param(
            [1, 12, 12, 2, 11, 11, 3, 4],
            [1, 2],
            [4, 5],
            "image",
            True,
            id="wrapped_non_interleaved_image_audio",
        ),
    ],
)
@torch.no_grad()
def test_multimodal_merge_and_embed_input_ids_on_tpu(
    encoders,
    input_ids_list: list[int],
    vis_positions: list[int],
    aud_positions: list[int],
    vis_modality: str,
    wrap_thinker: bool,
) -> None:
    """Verify runner mixed-dim slicing, embed_input_ids, and DeepStack clear on TPU."""
    del encoders
    tpu_dev = torch.device("tpu")
    hidden_size = 16
    deepstack_layers = 2
    num_tokens = len(input_ids_list)
    vis_width = hidden_size * (1 + deepstack_layers)

    input_ids_cpu = torch.tensor(input_ids_list, dtype=torch.long)
    is_mm_cpu = torch.zeros(num_tokens, dtype=torch.bool)
    is_mm_cpu[vis_positions + aud_positions] = True
    vis_cpu = torch.arange(len(vis_positions) * vis_width, dtype=torch.float32).reshape(
        len(vis_positions), vis_width
    )
    aud_cpu = torch.arange(
        100, 100 + len(aud_positions) * hidden_size, dtype=torch.float32
    ).reshape(len(aud_positions), hidden_size)

    thinker = build_qwen3_omni_thinker_stub(
        hidden_size=hidden_size,
        deepstack_layers=deepstack_layers,
        max_tokens=num_tokens,
        device=tpu_dev,
    )
    for buf in thinker.deepstack_input_embeds:
        buf.fill_(99.0)
    thinker.deepstack_input_embeds_num_tokens = num_tokens

    runner = TPUARModelRunner.__new__(TPUARModelRunner)
    runner.supports_mm_inputs = True
    runner.model = (
        SimpleNamespace(thinker=thinker, embed_input_ids=thinker.embed_input_ids)
        if wrap_thinker
        else thinker
    )
    runner._omni_mm_embeds_list = [
        set_mm_embedding_modality(vis_cpu.to(tpu_dev), vis_modality),
        set_mm_embedding_modality(aud_cpu.to(tpu_dev), "audio"),
    ]
    row_indices = torch.arange(len(vis_positions) + len(aud_positions))
    out_ids, merged_tpu = runner._get_model_inputs(
        input_ids_cpu.to(tpu_dev), ([row_indices], is_mm_cpu[:-2])
    )

    expected_main = input_ids_cpu.float().unsqueeze(-1).expand(-1, hidden_size) * 0.1
    expected_main = expected_main.clone()
    expected_main[vis_positions] = vis_cpu[:, :hidden_size]
    expected_main[aud_positions] = aud_cpu
    assert (
        out_ids is None and merged_tpu is not None and merged_tpu.device.type == "tpu"
    )
    assert torch.allclose(merged_tpu.cpu(), expected_main)
    assert thinker.deepstack_input_embeds_num_tokens == num_tokens
    for layer_idx in range(deepstack_layers):
        expected_ds = torch.zeros((num_tokens, hidden_size))
        c = (layer_idx + 1) * hidden_size
        expected_ds[vis_positions] = vis_cpu[:, c : c + hidden_size]
        assert torch.allclose(
            thinker.deepstack_input_embeds[layer_idx][:num_tokens].cpu(), expected_ds
        )

    # Follow-up text-only step clears stale DeepStack buffers.
    runner._omni_mm_embeds_list = None
    text_ids = torch.arange(1, num_tokens + 1, dtype=torch.long)
    _, text_out = runner._get_model_inputs(
        text_ids.to(tpu_dev), ([], torch.zeros(num_tokens, dtype=torch.bool))
    )
    assert text_out is not None
    assert torch.allclose(
        text_out.cpu(), text_ids.float().unsqueeze(-1).expand(-1, hidden_size) * 0.1
    )
    assert thinker.deepstack_input_embeds_num_tokens == 0
    for buf in thinker.deepstack_input_embeds:
        assert torch.equal(
            buf[:num_tokens].cpu(), torch.zeros((num_tokens, hidden_size))
        )


@pytest.mark.parametrize(
    ("step_kind", "stale_tokens", "expect_ds_sync"),
    [
        pytest.param("vision", 0, True, id="vision_clean_updates_and_syncs"),
        pytest.param("vision", 4, True, id="vision_stale_clears_and_syncs"),
        pytest.param("text_only", 4, True, id="text_clears_stale_and_syncs"),
        pytest.param("text_only", 0, False, id="text_clean_no_sync"),
    ],
)
@torch.no_grad()
def test_deepstack_async_sync_gating_on_tpu(
    monkeypatch: pytest.MonkeyPatch,
    encoders,
    step_kind: str,
    stale_tokens: int,
    expect_ds_sync: bool,
) -> None:
    """Verify async synchronize_tensors gating on real TPU DeepStack buffers."""
    del encoders
    tpu_dev = torch.device("tpu")
    hidden_size = 8
    thinker = build_qwen3_omni_thinker_stub(
        hidden_size=hidden_size, max_tokens=8, device=tpu_dev
    )
    if stale_tokens:
        for buf in thinker.deepstack_input_embeds:
            buf[:stale_tokens].fill_(7.0)
    thinker.deepstack_input_embeds_num_tokens = stale_tokens
    runner = TPUARModelRunner.__new__(TPUARModelRunner)
    runner.supports_mm_inputs = True
    runner.model = SimpleNamespace(
        thinker=thinker, embed_input_ids=thinker.embed_input_ids
    )

    from vllm_torchtpu.utils import synchronize_tensors as real_sync

    sync_calls: list[bool] = []

    def _spy_sync(tensors: Any, wait: bool = True) -> None:
        sync_calls.append(wait)
        real_sync(tensors, wait=wait)

    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.synchronize_tensors", _spy_sync
    )
    gen = torch.Generator().manual_seed(23)
    vis_cpu = torch.randn(2, hidden_size * 3, generator=gen)
    if step_kind == "vision":
        ids = torch.tensor([1, 12, 12, 2], dtype=torch.long, device=tpu_dev)
        mm_in: Any = (
            [set_mm_embedding_modality(vis_cpu.to(tpu_dev), "image")],
            torch.tensor([False, True, True, False]),
        )
    else:
        ids = torch.tensor([1, 2, 3, 4], dtype=torch.long, device=tpu_dev)
        mm_in = ([], torch.zeros(4, dtype=torch.bool))

    runner._get_model_inputs(ids, mm_in)
    torch.accelerator.synchronize()
    assert sync_calls == ([False] if expect_ds_sync else [])
    if step_kind == "vision":
        for layer_idx, buf in enumerate(thinker.deepstack_input_embeds):
            col = (layer_idx + 1) * hidden_size
            assert torch.allclose(buf[[0, 3]].cpu(), torch.zeros(2, hidden_size))
            assert torch.allclose(
                buf[[1, 2]].cpu(), vis_cpu[:, col : col + hidden_size]
            )
