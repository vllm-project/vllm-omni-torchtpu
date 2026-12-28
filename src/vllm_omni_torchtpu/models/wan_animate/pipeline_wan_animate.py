# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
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
"""Wan2.2-Animate pipeline (character animation) for vLLM-Omni on TPU.

Adapted from diffusers' WanAnimatePipeline and WanAnimateImageProcessor
(src/diffusers/pipelines/wan/pipeline_wan_animate.py and image_processor.py,
v0.42.0), on top of vLLM-Omni's Wan22I2VPipeline, which provides the component
loading, the text and CLIP encoders, the scheduler and CFG.

Only the "animate" mode is supported: a reference image moves like the person in
a preprocessed pose video and face video. The "replace" mode is rejected.
"""

import dataclasses
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import numpy as np
import PIL.Image
import torch
from diffusers.utils.torch_utils import randn_tensor
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.forward_context import (
    begin_scheduled_denoise,
    check_scheduler_sigmas,
    clear_scheduled_denoise_step_on_exit,
)
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import (
    build_wan_scheduler,
    resolve_wan_flow_shift,
    resolve_wan_guidance_scales,
    resolve_wan_sample_solver,
    retrieve_latents,
)
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v import (
    Wan22I2VPipeline,
)
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_i2v import (
    get_wan22_i2v_post_process_func as get_wan_animate_post_process_func,
)
from vllm_omni.diffusion.request import (
    DUMMY_DIFFUSION_REQUEST_ID,
    OmniDiffusionRequest,
)
from vllm_omni.diffusion.worker.request_batch import (
    DiffusionRequestBatch,
    split_diffusion_output_by_request,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.platforms import current_omni_platform
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

from vllm_omni_torchtpu.models.wan_animate.transformer_wan_animate import (
    WanAnimateTransformer3DModel,
)

__all__ = [
    "WanAnimatePipeline",
    "get_wan_animate_post_process_func",
    "get_wan_animate_pre_process_func",
]

logger = init_logger(__name__)

SEGMENT_FRAME_LENGTH = 77
PREV_SEGMENT_CONDITIONING_FRAMES = 1
FACE_SIZE = 512  # motion_encoder_size of the released checkpoint
SPATIAL_MULTIPLE = 16  # VAE stride 8 times patch size 2
WARMUP_FRAMES = 5
_ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES = 8


# --------------------------------------------------------------------------- #
# Request preprocessing (engine process)
# --------------------------------------------------------------------------- #
def _read_video(
    source: str | Sequence[PIL.Image.Image], max_frames: int | None
) -> list[PIL.Image.Image] | list[np.ndarray]:
    if not isinstance(source, str):
        return [frame.convert("RGB") for frame in source[:max_frames]]
    import av

    frames: list[np.ndarray] = []
    with av.open(source) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if max_frames is not None and len(frames) >= max_frames:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    return frames


def _frame_size(frame: PIL.Image.Image | np.ndarray) -> tuple[int, int]:
    """Return (width, height) for either a PIL image or an HWC ndarray."""
    if isinstance(frame, np.ndarray):
        return int(frame.shape[1]), int(frame.shape[0])
    return frame.width, frame.height


def _resize_frames(
    frames: Sequence[PIL.Image.Image | np.ndarray], width: int, height: int
) -> np.ndarray:
    """uint8 (frames, height, width, 3), resized like diffusers' VideoProcessor."""
    lanczos = PIL.Image.Resampling.LANCZOS
    out = np.empty((len(frames), height, width, 3), dtype=np.uint8)
    for i, f in enumerate(frames):
        if isinstance(f, np.ndarray):
            if f.shape[1] == width and f.shape[0] == height:
                out[i] = f
            else:
                out[i] = np.asarray(
                    PIL.Image.fromarray(f).resize((width, height), lanczos)
                )
        elif f.size == (width, height):
            out[i] = np.asarray(f)
        else:
            out[i] = np.asarray(f.resize((width, height), lanczos))
    return out


def letterbox(image: PIL.Image.Image, width: int, height: int) -> PIL.Image.Image:
    """Fit ``image`` into width x height, centered on black, keeping its aspect.

    Lanczos, because that is what diffusers does: WanAnimatePipeline asks for
    "bilinear", but WanAnimateImageProcessor's call to super().__init__() resets
    the setting to the VaeImageProcessor default.
    """
    if width / height < image.width / image.height:
        size = (width, image.height * width // image.width)
    else:
        size = (image.width * height // image.height, height)
    canvas = PIL.Image.new("RGB", (width, height))
    canvas.paste(
        image.resize(size, PIL.Image.Resampling.LANCZOS),
        (width // 2 - size[0] // 2, height // 2 - size[1] // 2),
    )
    return canvas


def _driving_videos(media: dict[str, Any]) -> tuple[Any, Any]:
    """Pose and face video: named offline, uploaded in that order when serving."""
    pose, face = media.get("pose_video"), media.get("face_video")
    if pose is None and face is None:
        uploads = media.get("video")
        if isinstance(uploads, (list, tuple)) and len(uploads) == 2:
            pose, face = uploads
    if pose is None or face is None:
        raise OmniClientError(
            "Wan-Animate needs a pose video and a face video: set "
            "multi_modal_data['pose_video'] and ['face_video'], or upload the "
            "image, the pose video and the face video, in this order, as "
            "input_references of /v1/videos."
        )
    return pose, face


def _check_extra_args(extra_args: dict[str, Any]) -> None:
    mode = extra_args.get("mode", "animate")
    if mode != "animate":
        raise OmniClientError(
            f"Wan-Animate mode {mode!r} is not supported on TPU; only 'animate' is."
        )
    segment = extra_args.setdefault("segment_frame_length", SEGMENT_FRAME_LENGTH)
    overlap = extra_args.setdefault(
        "prev_segment_conditioning_frames", PREV_SEGMENT_CONDITIONING_FRAMES
    )
    if overlap not in (1, 5):
        raise OmniClientError(
            f"prev_segment_conditioning_frames must be 1 or 5, got {overlap!r}."
        )
    if not isinstance(segment, int) or segment % 4 != 1 or segment <= overlap:
        raise OmniClientError(
            "segment_frame_length must be 4n + 1 and larger than "
            f"prev_segment_conditioning_frames, got {segment!r}."
        )


def get_wan_animate_pre_process_func(
    od_config: OmniDiffusionConfig,
) -> Callable[[OmniDiffusionRequest], OmniDiffusionRequest]:
    """Decode and resize the reference image, the pose video and the face video."""

    def pre_process_func(request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        prompt = request.prompt
        media = {} if isinstance(prompt, str) else prompt.get("multi_modal_data") or {}
        params = request.sampling_params
        image = media.get("image")
        if isinstance(image, list) and len(image) == 1:
            image = image[0]
        if isinstance(image, str):
            image = PIL.Image.open(image)
        if not isinstance(image, PIL.Image.Image):
            raise OmniClientError(
                "Wan-Animate needs one reference image in multi_modal_data['image']."
            )
        if request.request_id == DUMMY_DIFFUSION_REQUEST_ID:
            # vLLM-Omni's startup warmup request carries an image but no videos.
            gray = [PIL.Image.new("RGB", (64, 64), "gray")] * WARMUP_FRAMES
            media = {**media, "pose_video": gray, "face_video": gray}
            params.extra_args = {
                **(params.extra_args or {}),
                "segment_frame_length": WARMUP_FRAMES,
            }
        params.extra_args = dict(params.extra_args or {})
        _check_extra_args(params.extra_args)

        # OmniDiffusionSamplingParams.num_frames is 1 when the request leaves it
        # unset; the output is then as long as the driving video.
        max_frames = params.num_frames if (params.num_frames or 0) > 1 else None
        pose, face = (_read_video(v, max_frames) for v in _driving_videos(media))
        if not pose or len(pose) != len(face):
            raise OmniClientError(
                "The pose and face videos must have the same, non-zero number of "
                f"frames, got {len(pose)} and {len(face)}."
            )
        if len(pose) <= params.extra_args["prev_segment_conditioning_frames"]:
            raise OmniClientError(
                f"The driving video is too short: {len(pose)} frames."
            )

        pose_w, pose_h = _frame_size(pose[0])
        width = params.width or pose_w // SPATIAL_MULTIPLE * SPATIAL_MULTIPLE
        height = params.height or pose_h // SPATIAL_MULTIPLE * SPATIAL_MULTIPLE
        if width % SPATIAL_MULTIPLE or height % SPATIAL_MULTIPLE:
            raise OmniClientError(
                f"width and height must be multiples of {SPATIAL_MULTIPLE}, got "
                f"{width}x{height}."
            )
        params.width, params.height, params.num_frames = width, height, len(pose)
        request.prompt = {
            **prompt,
            "multi_modal_data": {
                "image": image.convert("RGB"),
                "pose_video": _resize_frames(pose, width, height),
                "face_video": _resize_frames(face, FACE_SIZE, FACE_SIZE),
            },
        }
        return request

    return pre_process_func


# --------------------------------------------------------------------------- #
# Segments
# --------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True)
class SegmentPlan:
    """How the output is split into segments that overlap by ``overlap`` frames."""

    num_frames: int  # requested output frames
    segment_length: int
    overlap: int

    @property
    def stride(self) -> int:
        return self.segment_length - self.overlap

    @property
    def num_segments(self) -> int:
        return max(1, -(-(self.num_frames - self.overlap) // self.stride))

    def frame_indices(self, segment: int) -> list[int]:
        """Driving-video frames of a segment. Past its end the video is played
        backwards and forwards, as diffusers' pad_video_frames() does."""
        start = segment * self.stride
        period = max(1, 2 * (self.num_frames - 1))
        positions = [i % period for i in range(start, start + self.segment_length)]
        return [min(p, period - p) if self.num_frames > 1 else 0 for p in positions]


def _to_pixels(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 (F, H, W, 3) to fp32 (1, 3, F, H, W) in [-1, 1]."""
    # Transfer uint8 (4x smaller than fp32) to device before converting/scaling.
    video = torch.tensor(frames, device=device).permute(3, 0, 1, 2).unsqueeze(0)
    return video.float() / 127.5 - 1.0


class WanAnimatePipeline(Wan22I2VPipeline):
    """Wan2.2-Animate: animate a reference image with a pose and a face video.

    Long videos are generated in segments of ``segment_frame_length`` frames. Each
    segment after the first is conditioned on the last
    ``prev_segment_conditioning_frames`` decoded frames of the previous one.
    """

    supports_cfg_batching = False
    supports_request_batch = False
    dummy_run_num_frames: ClassVar[int] = WARMUP_FRAMES
    default_num_inference_steps: ClassVar[int] = 20
    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _PROFILER_TARGETS: ClassVar[list[str]] = [
        "text_encoder.forward",
        "encode_image",
        "encode_reference_image",
        "encode_pose",
        "encode_prev_segment",
        "encode_motion",
        "diffuse",
        "vae.decode",
    ]

    def _create_transformer(
        self, config: dict[str, Any], component: str = "transformer"
    ) -> WanAnimateTransformer3DModel:
        if getattr(self.od_config, "quantization_config", None) is not None:
            raise ValueError("Wan-Animate does not support quantization on TPU.")
        ignored = {"qk_norm"}  # vLLM-Omni's Wan blocks always use RMS norm
        kwargs = {k: v for k, v in config.items() if k[0] != "_" and k not in ignored}
        kwargs["patch_size"] = tuple(kwargs["patch_size"])
        return WanAnimateTransformer3DModel(**kwargs)

    # ----------------------------------------------------------------- #
    # Conditioning
    # ----------------------------------------------------------------- #
    def _latent_stats(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        config = self.vae.config
        mean, std = (
            torch.tensor(stat).view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
            for stat in (config.latents_mean, config.latents_std)
        )
        return mean, std

    def _encode_video(self, pixels: torch.Tensor) -> torch.Tensor:
        """Normalized VAE latents (posterior mode) of a video in [-1, 1]."""
        x = pixels.to(self.vae.dtype)
        if env_bool("VLLM_OMNI_WAN_VAE_JAX_ENCODE", False)():
            from vllm_omni_torchtpu.kernels.megakernels.wan.wan_vae_encode_jax import (
                try_whole_vae_encode,
            )

            moments = try_whole_vae_encode(self.vae, x)
            if moments is not None:
                latents = moments[:, : self.vae.config.z_dim].float()
                mean, std = self._latent_stats(latents)
                return (latents - mean) / std
        encoded = self.vae.encode(x)
        latents = retrieve_latents(encoded, sample_mode="argmax").float()
        mean, std = self._latent_stats(latents)
        return (latents - mean) / std

    def encode_reference_image(
        self, image: PIL.Image.Image, height: int, width: int
    ) -> torch.Tensor:
        """Mask and latents of the reference image, (1, 4 + 16, 1, h, w)."""
        pixels = np.asarray(letterbox(image, width, height))[None]
        latents = self._encode_video(_to_pixels(pixels, self.device))
        return torch.cat([torch.ones_like(latents[:, :4]), latents], dim=1)

    def encode_pose(self, pose_frames: np.ndarray) -> torch.Tensor:
        """Latents of one segment of the pose video, (1, 16, T, h, w)."""
        if env_bool("VLLM_OMNI_WAN_VAE_JAX_ENCODE", False)():
            from vllm_omni_torchtpu.kernels.megakernels.wan.wan_vae_encode_jax import (
                try_whole_vae_encode_frames,
            )

            moments = try_whole_vae_encode_frames(self.vae, pose_frames, self.device)
            if moments is not None:
                latents = moments[:, : self.vae.config.z_dim].float()
                mean, std = self._latent_stats(latents)
                return (latents - mean) / std
        return self._encode_video(_to_pixels(pose_frames, self.device))

    def encode_prev_segment(
        self,
        prev_frames: torch.Tensor | None,
        segment_length: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Mask and latents of the known frames of a segment, (1, 4 + 16, T, h, w).

        ``prev_frames`` are the last decoded frames of the previous segment. The
        rest of the condition video is zero (gray). The first segment has no known
        frames: an all-gray video under an all-zero mask.
        """
        known = 0 if prev_frames is None else prev_frames.shape[2]
        if known == 0:
            cache: OrderedDict[tuple[Any, ...], torch.Tensor] | None = getattr(
                self, "_zero_prev_segment_cache", None
            )
            if cache is None:
                cache = OrderedDict()
            key = (segment_length, height, width, self.vae.dtype, self.device)
            cached = cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                return cached
        video = torch.zeros(
            (1, 3, segment_length - known, height, width), device=self.device
        )
        if prev_frames is not None:
            video = torch.cat([prev_frames.float(), video], dim=2)
        latents = self._encode_video(video)
        # One mask channel per pixel frame of a latent frame; the first latent
        # frame holds only pixel frame 0, repeated four times.
        frame_mask = torch.zeros(4, latents.shape[2])
        if known:
            frame_mask[:, : (known - 1) // 4 + 1] = 1
        mask = frame_mask.view(1, 4, -1, 1, 1).to(latents.device)
        result = torch.cat(
            [mask.expand(-1, -1, -1, *latents.shape[3:]), latents], dim=1
        )
        if known == 0:
            if result.device.type == "tpu":
                synchronize_tensors([result], wait=False)
            cache[key] = result
            cache.move_to_end(key)
            while len(cache) > _ZERO_PREV_SEGMENT_CACHE_MAX_ENTRIES:
                cache.popitem(last=False)
            self._zero_prev_segment_cache = cache
        return result

    def encode_motion(
        self, face_frames: np.ndarray, *, blank: bool = False
    ) -> torch.Tensor:
        """Face tokens of one segment. ``blank`` is the unconditional CFG input."""
        pixels = _to_pixels(face_frames, self.device)
        if blank:
            pixels = torch.full_like(pixels, -1.0)
        return self.transformer.encode_motion(pixels)

    # ----------------------------------------------------------------- #
    # Generation
    # ----------------------------------------------------------------- #
    def diffuse(  # type: ignore[override]
        self,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor,
        guidance_scale: float,
        positive: dict[str, Any],
        negative: dict[str, Any] | None,
    ) -> torch.Tensor:
        """Denoise one segment."""
        dtype = self.transformer.dtype
        total_steps = begin_scheduled_denoise(len(timesteps))
        with (
            self.progress_bar(total=len(timesteps)) as progress,
            clear_scheduled_denoise_step_on_exit(total_steps),
        ):
            for step, t in enumerate(timesteps):
                self._current_timestep = t
                self.record_denoise_step(step, t, total_steps=total_steps)
                shared = {
                    "hidden_states": torch.cat([latents, condition], dim=1).to(dtype),
                    "timestep": t.expand(latents.shape[0]),
                    "return_dict": False,
                }
                noise_pred = self.predict_noise_maybe_with_cfg(
                    do_true_cfg=negative is not None,
                    true_cfg_scale=guidance_scale,
                    positive_kwargs={**shared, **positive},
                    negative_kwargs=None
                    if negative is None
                    else {**shared, **negative},
                    cfg_normalize=False,
                )
                latents = self.scheduler_step_maybe_with_cfg(
                    noise_pred, t, latents, negative is not None
                )
                progress.update()
        return latents

    def _set_schedule(self, req: OmniDiffusionRequest, num_steps: int) -> torch.Tensor:
        """Timesteps for one segment, with a fresh multistep history."""
        solver = resolve_wan_sample_solver(req, default="unipc")
        shift = resolve_wan_flow_shift(req, self.od_config)
        self.scheduler = build_wan_scheduler(solver, shift)
        if solver == "unipc":
            self.scheduler.set_timesteps(num_steps, device=self.device, shift=shift)
        else:
            self.scheduler.set_timesteps(num_steps, device=self.device)
        check_scheduler_sigmas(self.scheduler.sigmas)
        self._num_timesteps = len(self.scheduler.timesteps)
        return self.scheduler.timesteps

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        latents = latents.to(self.vae.dtype)
        mean, std = self._latent_stats(latents)
        return self.vae.decode(latents * std + mean, return_dict=False)[0]

    def _last_frames(
        self, frames: torch.Tensor, count: int, height: int, width: int
    ) -> torch.Tensor:
        """Last ``count`` decoded frames, on every rank.

        A distributed VAE decode returns the video on rank 0 of its group and an
        empty tensor elsewhere, but every rank conditions the next segment on it.
        Broadcast over the host group so rank 0's decoded tensor and the other
        ranks' buffers share a single synchronous transfer without compiling a
        device broadcast.
        """
        if not self.vae.is_distributed_enabled():
            return frames[:, :, -count:]
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        if frames.ndim == 5:
            last = frames[:, :, -count:].to("cpu", torch.float32).contiguous()
        else:
            last = torch.empty((1, 3, count, height, width), dtype=torch.float32)
        torch.distributed.broadcast(last, src=0, group=get_world_group().cpu_group)
        return last.to(self.device)

    @staticmethod
    def _join_segments(segments: list[torch.Tensor], plan: SegmentPlan) -> torch.Tensor:
        """Drop the repeated frames of later segments and the padding at the end."""
        if segments[0].ndim != 5:
            return segments[0]  # a rank without decoder output
        video = [segments[0], *(s[:, :, plan.overlap :] for s in segments[1:])]
        return torch.cat(video, dim=2)[:, :, : plan.num_frames]

    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        """Generate one video. Inputs come from get_wan_animate_pre_process_func()."""
        if req.num_reqs != 1:
            raise ValueError("Wan-Animate runs one request at a time.")
        request, prompt, params = req.requests[0], req.prompts[0], req.sampling_params
        if (params.num_outputs_per_prompt or 1) != 1:
            raise OmniClientError("Wan-Animate generates one video per request.")
        if isinstance(prompt, str):
            raise ValueError("Wan-Animate needs an image, a pose and a face video.")
        media = prompt["multi_modal_data"]
        height, width = params.height, params.width
        num_steps = params.num_inference_steps or self.default_num_inference_steps
        plan = SegmentPlan(
            num_frames=params.num_frames,
            segment_length=params.extra_args["segment_frame_length"],
            overlap=params.extra_args["prev_segment_conditioning_frames"],
        )
        if params.output_type == "latent" and plan.num_segments > 1:
            raise OmniClientError(
                "output_type='latent' needs a video of a single segment."
            )
        guidance_scale, _ = resolve_wan_guidance_scales(
            params, default_guidance_scale=1.0
        )
        self._guidance_scale = guidance_scale
        use_cfg = guidance_scale > 1.0
        dtype = self.transformer.dtype

        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt=[prompt.get("prompt") or ""],
            negative_prompt=[prompt.get("negative_prompt") or ""],
            do_classifier_free_guidance=use_cfg,
            max_sequence_length=512,
            device=self.device,
            dtype=dtype,
        )
        # CLIP sees the original image, the VAE the letterboxed one.
        image_embeds = self.encode_image(media["image"], self.device).to(dtype)
        reference = self.encode_reference_image(media["image"], height, width)

        generator = req.collate_request_generators(1, None)
        latents: torch.Tensor | None = params.latents
        frames: torch.Tensor | None = None
        segments: list[torch.Tensor] = []
        for segment in range(plan.num_segments):
            indices = plan.frame_indices(segment)
            if segment > 0 or latents is None:
                shape = (
                    1,
                    16,
                    (plan.segment_length - 1) // 4 + 2,
                    *reference.shape[3:],
                )
                latents = randn_tensor(
                    shape,
                    generator=generator,
                    device=self.device,
                    dtype=torch.float32,
                )
            shared = {
                "encoder_hidden_states_image": image_embeds,
                "pose_hidden_states": self.encode_pose(media["pose_video"][indices]).to(
                    dtype
                ),
            }
            face_frames = media["face_video"][indices]
            positive = {
                **shared,
                "encoder_hidden_states": prompt_embeds,
                "face_hidden_states": self.encode_motion(face_frames),
            }
            negative = None
            if use_cfg:
                negative = {
                    **shared,
                    "encoder_hidden_states": negative_prompt_embeds,
                    "face_hidden_states": self.encode_motion(face_frames, blank=True),
                }
            prev_frames = None
            if frames is not None:
                prev_frames = self._last_frames(frames, plan.overlap, height, width)
            prev_segment = self.encode_prev_segment(
                prev_frames, plan.segment_length, height, width
            )
            latents = self.diffuse(
                latents=latents.to(self.device, torch.float32),
                timesteps=self._set_schedule(request, num_steps),
                condition=torch.cat([reference, prev_segment], dim=2),
                guidance_scale=guidance_scale,
                positive=positive,
                negative=negative,
            )
            if params.output_type == "latent":
                segments.append(latents)
                break
            if current_omni_platform.is_available():
                current_omni_platform.empty_cache()
            # Latent frame 0 is the reference image.
            frames = self._decode(latents[:, :, 1:])
            segments.append(frames)
        self._current_timestep = None

        if params.output_type == "latent":
            output = segments[0]
        else:
            output = self._join_segments(segments, plan)
        return split_diffusion_output_by_request(
            DiffusionOutput(
                output=output,
                stage_durations=getattr(self, "stage_durations", None),
            ),
            req,
            num_outputs_per_prompt=1,
        )
