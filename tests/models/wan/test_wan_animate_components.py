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
"""Component tests for the Wan2.2-Animate port, against diffusers on CPU.

1. Registration and request preprocessing.
2. Conditioning: segments, letterboxing, condition latents and masks, schedule.
3. Face adapter: full sequence and sequence-parallel shards that cut frames.
4. Tiny random-weight transformer on TPU, fp32 and bf16, loaded from the
   diffusers state dict, including the motion and face encoders.
"""

from types import SimpleNamespace

import numpy as np
import PIL.Image
import pytest
import torch

pytest.importorskip("vllm_omni", reason="vllm_omni is required for Wan tests")

from diffusers import UniPCMultistepScheduler
from diffusers.models.transformers.transformer_wan_animate import (
    WanAnimateFaceBlockCrossAttention,
)
from diffusers.models.transformers.transformer_wan_animate import (
    WanAnimateTransformer3DModel as RefWanAnimateTransformer,
)
from diffusers.pipelines.wan.image_processor import WanAnimateImageProcessor
from diffusers.pipelines.wan.pipeline_wan_animate import (
    WanAnimatePipeline as RefWanAnimatePipeline,
)
from diffusers.video_processor import VideoProcessor
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import build_wan_scheduler
from vllm_omni.diffusion.registry import (
    DiffusionModelRegistry,
    get_diffusion_post_process_func,
    get_diffusion_pre_process_func,
)
from vllm_omni.diffusion.request import (
    DUMMY_DIFFUSION_REQUEST_ID,
    OmniDiffusionRequest,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_extras.registry import should_preserve_reference_image_size

from tests.models.wan.test_wan_components import _load_omni
from tests.omni_test_utils import assert_parity
from vllm_omni_torchtpu.models import (
    WAN_ANIMATE_ARCH,
    register_omni_model_metadata,
    register_omni_models,
)
from vllm_omni_torchtpu.models.wan_animate.pipeline_wan_animate import (
    SegmentPlan,
    WanAnimatePipeline,
    get_wan_animate_pre_process_func,
    letterbox,
)
from vllm_omni_torchtpu.models.wan_animate.transformer_wan_animate import (
    WanAnimateFaceAdapter,
    WanAnimateTransformer3DModel,
    frame_alignment_bias,
)


# --------------------------------------------------------------------------- #
# 1. Registration and request preprocessing
# --------------------------------------------------------------------------- #
def test_registered_with_vllm_omni() -> None:
    register_omni_model_metadata()
    metadata = get_diffusion_model_metadata(WAN_ANIMATE_ARCH)
    assert metadata.final_output_type == "video"
    assert metadata.supports_mixed_reference_inputs
    assert should_preserve_reference_image_size(WAN_ANIMATE_ARCH, model=None)

    register_omni_models()
    register_omni_models()  # idempotent
    od_config = SimpleNamespace(
        model_class_name=WAN_ANIMATE_ARCH, diffusion_load_format="default"
    )
    model_cls = DiffusionModelRegistry._try_load_model_cls(WAN_ANIMATE_ARCH)
    assert model_cls is WanAnimatePipeline
    assert get_diffusion_pre_process_func(od_config) is not None
    assert get_diffusion_post_process_func(od_config) is not None


def test_registration_defers_to_existing_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.diffusion import model_metadata, registry
    from vllm_omni.model_extras import registry as extras_registry

    sentinel_model = ("upstream_pkg", "upstream_mod", "UpstreamWanAnimate")
    sentinel_meta = model_metadata.DiffusionModelMetadata(final_output_type="video")
    sentinel_extra = {"reference_image_size_resolver": lambda **_: False}

    monkeypatch.setitem(registry._DIFFUSION_MODELS, WAN_ANIMATE_ARCH, sentinel_model)
    monkeypatch.setitem(
        model_metadata._DIFFUSION_MODEL_METADATA, WAN_ANIMATE_ARCH, sentinel_meta
    )
    monkeypatch.setitem(extras_registry._EXTRA_SPECS, WAN_ANIMATE_ARCH, sentinel_extra)

    def _unexpected_register(*args, **kwargs):
        raise AssertionError("register_diffusion_model should not be called")

    monkeypatch.setattr(registry, "register_diffusion_model", _unexpected_register)

    register_omni_models()

    assert registry._DIFFUSION_MODELS[WAN_ANIMATE_ARCH] is sentinel_model
    assert model_metadata._DIFFUSION_MODEL_METADATA[WAN_ANIMATE_ARCH] is sentinel_meta
    assert extras_registry._EXTRA_SPECS[WAN_ANIMATE_ARCH] is sentinel_extra


def test_last_frames_cpu_broadcast(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed import parallel_state

    full = torch.arange(1 * 3 * 5 * 4 * 6, dtype=torch.bfloat16).reshape(1, 3, 5, 4, 6)
    expected = full[:, :, -2:].to(torch.float32)

    # Non-distributed VAE slices directly without calling dist.broadcast.
    local_pipe = SimpleNamespace(
        vae=SimpleNamespace(is_distributed_enabled=lambda: False),
        device=torch.device("cpu"),
    )
    local_out = WanAnimatePipeline._last_frames(local_pipe, full, 2, 4, 6)
    torch.testing.assert_close(local_out, full[:, :, -2:])

    fake_cpu_group = object()
    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(cpu_group=fake_cpu_group),
    )

    calls: list[tuple[tuple[int, ...], torch.dtype, int, object]] = []

    def _fake_broadcast(
        tensor: torch.Tensor, src: int = 0, group: object = None
    ) -> None:
        assert tensor.device.type == "cpu"
        assert tensor.is_contiguous()
        calls.append((tuple(tensor.shape), tensor.dtype, src, group))
        if not torch.equal(tensor, expected):
            tensor.copy_(expected)

    monkeypatch.setattr(torch.distributed, "broadcast", _fake_broadcast)

    dist_pipe = SimpleNamespace(
        vae=SimpleNamespace(is_distributed_enabled=lambda: True),
        device=torch.device("cpu"),
    )
    # Rank 0 (ndim == 5): broadcasts its trailing slice.
    rank0_out = WanAnimatePipeline._last_frames(dist_pipe, full, 2, 4, 6)
    torch.testing.assert_close(rank0_out, expected)

    # Non-zero rank (ndim == 1 empty tensor): receives rank 0's trailing slice.
    other_out = WanAnimatePipeline._last_frames(dist_pipe, torch.empty(0), 2, 4, 6)
    torch.testing.assert_close(other_out, expected)

    assert calls == [
        ((1, 3, 2, 4, 6), torch.float32, 0, fake_cpu_group),
        ((1, 3, 2, 4, 6), torch.float32, 0, fake_cpu_group),
    ]


def test_forward_rejects_multisegment_latent_output_before_encoding() -> None:
    def _must_not_run(*args, **kwargs):
        raise AssertionError("encoding should not run when latent output is invalid")

    pipe = SimpleNamespace(
        default_num_inference_steps=20,
        transformer=SimpleNamespace(dtype=torch.bfloat16),
        encode_prompt=_must_not_run,
    )
    req = SimpleNamespace(
        num_reqs=1,
        requests=[SimpleNamespace()],
        prompts=[{"prompt": "p", "multi_modal_data": {}}],
        sampling_params=OmniDiffusionSamplingParams(
            height=480,
            width=832,
            num_frames=20,
            output_type="latent",
            extra_args={
                "segment_frame_length": 17,
                "prev_segment_conditioning_frames": 1,
            },
        ),
    )
    with pytest.raises(OmniClientError, match="single segment"):
        WanAnimatePipeline.forward(pipe, req)


def test_fresh_timestep_patch_covers_wan_animate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches

    calls = []
    monkeypatch.setattr(
        WanAnimateTransformer3DModel,
        "forward",
        lambda self, hidden_states, timestep, *args, **kwargs: calls.append(timestep),
    )
    synced = []
    monkeypatch.setattr(
        "vllm_torchtpu.utils.synchronize_tensors",
        lambda t, wait=True: synced.append((t, wait)),
    )
    patches._patch_wan_fresh_timestep()

    view = torch.arange(6.0)[3].expand(2)
    WanAnimateTransformer3DModel.forward(
        object(), hidden_states=torch.zeros(2, 4), timestep=view
    )
    assert len(calls) == 1
    assert calls[0]._base is None
    assert synced == [(calls[0], False)]


def _frames(count: int, width: int = 64, height: int = 48) -> list[PIL.Image.Image]:
    rng = np.random.default_rng(0)
    return [
        PIL.Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
        for _ in range(count)
    ]


def _request(media: dict, request_id: str = "r0", **params) -> OmniDiffusionRequest:
    return OmniDiffusionRequest(
        prompt={"prompt": "a person", "multi_modal_data": media},
        request_id=request_id,
        sampling_params=OmniDiffusionSamplingParams(**params),
    )


def test_preprocess_resizes_like_diffusers_and_accepts_uploads() -> None:
    pose, face = _frames(7), _frames(7, 40, 40)
    pre_process = get_wan_animate_pre_process_func(SimpleNamespace())
    media = {"image": _frames(1)[0], "pose_video": pose, "face_video": face}
    request = pre_process(_request(media, width=96, height=80, num_frames=5))
    out = request.prompt["multi_modal_data"]
    assert request.sampling_params.num_frames == 5
    assert out["face_video"].shape == (5, 512, 512, 3)
    ref = VideoProcessor(vae_scale_factor=8).preprocess_video(
        pose[:5], height=80, width=96
    )
    got = torch.from_numpy(out["pose_video"]).permute(3, 0, 1, 2)[None] / 127.5 - 1
    torch.testing.assert_close(got, ref, rtol=0, atol=1e-6)

    # /v1/videos passes uploads as "video": [pose, face]; without a size and a
    # frame count the output follows the pose video.
    uploads = {"image": [media["image"]], "video": [pose, face]}
    request = pre_process(_request(uploads))
    params = request.sampling_params
    assert (params.width, params.height, params.num_frames) == (64, 48, 7)
    assert request.prompt["multi_modal_data"]["pose_video"].shape == (7, 48, 64, 3)


def test_preprocess_fills_in_startup_warmup_videos() -> None:
    pre_process = get_wan_animate_pre_process_func(SimpleNamespace())
    request = pre_process(
        _request(
            {"image": _frames(1)[0]},
            DUMMY_DIFFUSION_REQUEST_ID,
            width=512,
            height=512,
            num_frames=5,
        )
    )
    assert request.prompt["multi_modal_data"]["pose_video"].shape == (5, 512, 512, 3)
    assert request.sampling_params.extra_args["segment_frame_length"] == 5


@pytest.mark.parametrize(
    "media,params,match",
    [
        ({"image": None}, {}, "reference image"),
        ({"face_video": None}, {}, "pose video and a face video"),
        ({"face_video": _frames(3)}, {}, "same, non-zero number"),
        ({}, {"extra_args": {"mode": "replace"}}, "only 'animate'"),
        ({}, {"extra_args": {"segment_frame_length": 76}}, "4n \\+ 1"),
        ({}, {"extra_args": {"prev_segment_conditioning_frames": 2}}, "1 or 5"),
        ({}, {"width": 100, "height": 96}, "multiples of 16"),
    ],
)
def test_preprocess_rejects_bad_requests(media: dict, params: dict, match: str) -> None:
    pre_process = get_wan_animate_pre_process_func(SimpleNamespace())
    good = {
        "image": _frames(1)[0],
        "pose_video": _frames(5),
        "face_video": _frames(5),
    }
    with pytest.raises(OmniClientError, match=match):
        pre_process(_request({**good, **media}, **params))


# --------------------------------------------------------------------------- #
# 2. Conditioning
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("overlap", [1, 5])
@pytest.mark.parametrize("num_frames", [6, 17, 18, 30, 33, 49, 106])
def test_segments_match_diffusers(num_frames: int, overlap: int) -> None:
    plan = SegmentPlan(num_frames=num_frames, segment_length=17, overlap=overlap)
    # The arithmetic of diffusers' WanAnimatePipeline.__call__.
    stride = 17 - overlap
    target = num_frames + -(num_frames - overlap) % stride
    padded = RefWanAnimatePipeline.pad_video_frames(
        None, list(range(num_frames)), target
    )
    assert plan.num_segments == target // stride
    for segment in range(plan.num_segments):
        start = segment * stride
        assert plan.frame_indices(segment) == padded[start : start + 17]


@pytest.mark.parametrize("size", [(100, 40), (40, 100), (96, 80)])
def test_letterbox_matches_diffusers(size: tuple[int, int]) -> None:
    image = _frames(1, *size)[0]
    processor = WanAnimateImageProcessor(
        vae_scale_factor=8, resample="bilinear", fill_color=0
    )
    ref = processor.preprocess(image, height=80, width=96, resize_mode="fill")
    got = torch.from_numpy(np.array(letterbox(image, 96, 80))).permute(2, 0, 1)[None]
    torch.testing.assert_close(got / 127.5 - 1, ref, rtol=0, atol=1e-6)


class _FakeVae:
    """Average-pools the first channel; enough to tell the inputs apart."""

    config = SimpleNamespace(
        z_dim=16,
        latents_mean=torch.linspace(-1, 1, 16).tolist(),
        latents_std=torch.linspace(1, 3, 16).tolist(),
    )
    dtype = torch.float32

    def encode(self, video: torch.Tensor) -> SimpleNamespace:
        video = torch.cat([video[:, :1, :1].expand(-1, -1, 3, -1, -1), video[:, :1]], 2)
        return SimpleNamespace(
            latents=torch.nn.functional.avg_pool3d(video, (4, 8, 8)).expand(
                -1, 16, -1, -1, -1
            )
        )


@pytest.mark.parametrize("known", [0, 1, 5])
def test_condition_latents_match_diffusers(known: int) -> None:
    ours = SimpleNamespace(vae=_FakeVae(), device=torch.device("cpu"))
    ref = SimpleNamespace(
        vae=_FakeVae(), vae_scale_factor_temporal=4, vae_scale_factor_spatial=8
    )
    for name in ("_encode_video", "_latent_stats"):
        setattr(ours, name, getattr(WanAnimatePipeline, name).__get__(ours))
    ref.get_i2v_mask = RefWanAnimatePipeline.get_i2v_mask.__get__(ref)

    image = _frames(1, 100, 40)[0]
    reference = WanAnimatePipeline.encode_reference_image(ours, image, 80, 96)
    pixels = torch.from_numpy(np.array(letterbox(image, 96, 80))).permute(2, 0, 1)
    ref_reference = RefWanAnimatePipeline.prepare_reference_image_latents(
        ref, pixels[None] / 127.5 - 1, device="cpu"
    )
    torch.testing.assert_close(reference, ref_reference)

    prev = torch.rand(1, 3, known, 80, 96) if known else None
    segment = WanAnimatePipeline.encode_prev_segment(ours, prev, 17, 80, 96)
    ref_segment = RefWanAnimatePipeline.prepare_prev_segment_cond_latents(
        ref,
        prev,
        segment_frame_length=17,
        start_frame=16 if known else 0,
        height=80,
        width=96,
        prev_segment_cond_frames=known or 1,
        device="cpu",
    )
    torch.testing.assert_close(segment, ref_segment)


def test_encode_prev_segment_caches_zero_only() -> None:
    """First-segment all-zero VAE encode is cached; non-zero prev_frames bypass."""
    calls = 0

    class _CountingVae(_FakeVae):
        def encode(self, video: torch.Tensor) -> SimpleNamespace:
            nonlocal calls
            calls += 1
            return super().encode(video)

    ours = SimpleNamespace(vae=_CountingVae(), device=torch.device("cpu"))
    for name in ("_encode_video", "_latent_stats"):
        setattr(ours, name, getattr(WanAnimatePipeline, name).__get__(ours))

    seg0_a = WanAnimatePipeline.encode_prev_segment(ours, None, 17, 80, 96)
    seg0_b = WanAnimatePipeline.encode_prev_segment(ours, None, 17, 80, 96)
    assert calls == 1
    assert torch.equal(seg0_a, seg0_b)

    prev = torch.rand(1, 3, 1, 80, 96)
    seg1 = WanAnimatePipeline.encode_prev_segment(ours, prev, 17, 80, 96)
    assert calls == 2
    assert not torch.equal(seg0_a, seg1)

    # Cache is bounded (LRU eviction) so varied shapes cannot grow HBM unboundedly.
    from vllm_omni_torchtpu.models.wan_animate.pipeline_wan_animate import (
        _ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES,
    )

    ours._zero_prev_segment_cache.clear()
    calls = 0
    for i in range(_ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES):
        WanAnimatePipeline.encode_prev_segment(ours, None, 17, 64, 64 + 16 * i)
    assert len(ours._zero_prev_segment_cache) == _ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES
    assert calls == _ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES

    # Touch the oldest entry (i=0) so i=1 becomes least-recently-used.
    WanAnimatePipeline.encode_prev_segment(ours, None, 17, 64, 64)
    assert calls == _ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES

    # Inserting one more evicts i=1, keeping i=0 cached.
    WanAnimatePipeline.encode_prev_segment(
        ours, None, 17, 64, 64 + 16 * _ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES
    )
    assert len(ours._zero_prev_segment_cache) == _ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES
    assert calls == _ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES + 1

    WanAnimatePipeline.encode_prev_segment(ours, None, 17, 64, 64)
    assert calls == _ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES + 1  # i=0 still cached
    WanAnimatePipeline.encode_prev_segment(ours, None, 17, 64, 80)
    assert calls == _ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES + 2  # i=1 was evicted


def test_read_video_mp4_bit_identical_to_pil(tmp_path) -> None:
    """Fast PyAV ndarray decode matches PIL frame-by-frame bit-identically."""
    av = pytest.importorskip("av")
    from vllm_omni_torchtpu.models.wan_animate.pipeline_wan_animate import (
        _read_video,
        _resize_frames,
    )

    path = str(tmp_path / "tiny.mp4")
    rng = np.random.default_rng(42)
    with av.open(path, "w") as container:
        stream = container.add_stream("mpeg4", rate=16)
        stream.width, stream.height = 64, 48
        stream.pix_fmt = "yuv420p"
        for _ in range(5):
            arr = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
            for pkt in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    with av.open(path) as container:
        pil_frames = [f.to_image() for f in container.decode(video=0)][:4]
    ref_same = np.stack([np.asarray(f) for f in pil_frames])
    ref_resized = np.stack(
        [
            np.asarray(f.resize((96, 80), PIL.Image.Resampling.LANCZOS))
            for f in pil_frames
        ]
    )

    got_frames = _read_video(path, max_frames=4)
    assert np.array_equal(_resize_frames(got_frames, 64, 48), ref_same)
    assert np.array_equal(_resize_frames(got_frames, 96, 80), ref_resized)


def test_schedule_is_close_to_checkpoint_scheduler() -> None:
    """The checkpoint's scheduler is diffusers' UniPC with flow_shift 5. The port
    uses vLLM-Omni's, which follows Wan's own sigma grid: it starts at 0.999
    instead of 1 and is spaced down to 0 instead of 0.001."""
    ref = UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0
    )
    ref.set_timesteps(20)
    ours = build_wan_scheduler("unipc", 5.0)
    ours.set_timesteps(20, device="cpu", shift=5.0)
    torch.testing.assert_close(ours.sigmas, ref.sigmas, rtol=0, atol=4e-3)


# --------------------------------------------------------------------------- #
# 3. Face adapter
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "ranks,padding",
    [(1, 0), (2, 0), (8, 0), (5, 1)],
    ids=["full", "whole-frames", "cut-frames", "cut-frames-padded"],
)
@torch.no_grad()
def test_face_adapter_shards_match_diffusers(ranks: int, padding: int) -> None:
    """Shards that start and end inside a latent frame still see its face tokens."""
    frames, tokens_per_frame, faces, dim = 4, 6, 5, 64
    torch.manual_seed(0)
    kwargs = dict(dim=dim, heads=4, dim_head=16, cross_attention_dim_head=16)
    ref = WanAnimateFaceBlockCrossAttention(**kwargs)
    ours = WanAnimateFaceAdapter(**kwargs)
    ours.load_state_dict(ref.state_dict())
    hidden = torch.randn(2, frames * tokens_per_frame, dim)
    face = torch.randn(2, frames, faces, dim)
    expected = ref(hidden, face)

    padded = torch.cat([hidden, torch.zeros(2, padding, dim)], dim=1)
    assert padded.shape[1] % ranks == 0
    local_len = padded.shape[1] // ranks
    shards = [
        ours(
            shard,
            face,
            frame_alignment_bias(local_len, rank, frames, tokens_per_frame, faces),
        )
        for rank, shard in enumerate(padded.split(local_len, dim=1))
    ]
    actual = torch.cat(shards, dim=1)[:, : hidden.shape[1]]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- #
# 4. Tiny transformer on TPU
# --------------------------------------------------------------------------- #
_TINY_CONFIG = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=128,
    in_channels=36,
    latent_channels=16,
    out_channels=16,
    text_dim=64,
    freq_dim=256,
    ffn_dim=512,
    num_layers=4,
    cross_attn_norm=True,
    eps=1e-6,
    image_dim=32,
    added_kv_proj_dim=256,
    rope_max_seq_len=1024,
    motion_encoder_channel_sizes={"4": 8, "8": 8, "16": 8},
    motion_encoder_size=16,
    motion_style_dim=16,
    motion_dim=4,
    motion_encoder_dim=16,
    face_encoder_hidden_dim=32,
    face_encoder_num_heads=4,
    inject_face_latents_blocks=2,
    motion_encoder_batch_size=4,
)
MOTION_MAX_REL_L2 = 1.0e-2
TRANSFORMER_MAX_REL_L2 = {torch.float32: 1.0e-2, torch.bfloat16: 2.0e-2}


@torch.no_grad()
def test_wan_animate_tiny_transformer_parity(omni_ctx) -> None:
    torch.manual_seed(0)
    ref_model = RefWanAnimateTransformer(**_TINY_CONFIG).eval()
    torch.nn.init.normal_(ref_model.face_encoder.padding_tokens)
    captured = {}
    ref_model.face_encoder.register_forward_hook(
        lambda module, args, output: captured.update(face=output)
    )
    generator = torch.Generator().manual_seed(1)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    face_pixels = randn(1, 3, 13, 16, 16).clamp(-1, 1)  # 13 frames: 4 latent frames
    inputs = {
        "hidden_states": randn(1, 36, 5, 16, 16),
        "timestep": torch.tensor([900.0]),
        "encoder_hidden_states": randn(1, 512, 64),
        "encoder_hidden_states_image": randn(1, 257, 32),
        "pose_hidden_states": randn(1, 16, 4, 16, 16),
    }
    ref = ref_model(**inputs, face_pixel_values=face_pixels, return_dict=False)[0]
    ref_face = torch.nn.functional.pad(captured["face"], (0, 0, 0, 0, 1, 0))

    kwargs = {k: v for k, v in _TINY_CONFIG.items() if k != "qk_norm"}
    for dtype in (torch.float32, torch.bfloat16):
        with set_default_torch_dtype(dtype):
            model = WanAnimateTransformer3DModel(**kwargs)
        assert model.motion_encoder.motion_synthesis_weight.dtype == torch.float32
        _load_omni(model, ref_model.state_dict().items())
        model = model.to(device="tpu").eval()
        face = model.encode_motion(face_pixels.to("tpu"))
        assert_parity(
            face.float().cpu(),
            ref_face,
            name=f"motion and face encoder {dtype}",
            max_rel_l2=MOTION_MAX_REL_L2,
        )
        omni_inputs = {k: v.to("tpu", dtype) for k, v in inputs.items()}
        out = model(**omni_inputs, face_hidden_states=face, return_dict=False)[0]
        assert_parity(
            out.float().cpu(),
            ref,
            name=f"wan-animate {dtype}",
            max_rel_l2=TRANSFORMER_MAX_REL_L2[dtype],
        )
