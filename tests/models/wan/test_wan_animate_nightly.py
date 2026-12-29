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
"""Nightly golden validation of Wan2.2-Animate-14B on TPU v7x.

The golden is a CPU fp32 run of diffusers' WanAnimatePipeline at 480x832, 17
frames, one 17-frame segment, 2 steps, guidance 1.0 and seed 42. Its inputs are
Wan's own example (Wan-Video/Wan2.2, examples/wan_animate/animate), preprocessed
with that repository's process_pipepline.py; they are staged next to it.
"""

import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("vllm_omni", reason="vllm_omni is required for Wan tests")

from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from tests.conftest import OmniRunner
from tests.models.wan.utils import (
    GOLDEN_SEED,
    HF_ENERGY_RATIO_RANGE,
    MOTION_RATIO_RANGE,
    WanTestConfig,
    extract_wan_video,
    get_wan_golden_path,
)
from tests.omni_test_utils import compare_video_to_golden

pytestmark = [pytest.mark.nightly, pytest.mark.spawns_tpu_workers]

# Calibration (TPU v7x bf16 vs diffusers 0.42.0 CPU fp32 golden, 480x832,
# 17 frames, 2 steps, guidance 1.0, flow_shift 5.0, seed 42):
#   single: MAE 0.00285, SSIM 0.99831, mean_shift 0.00162, hf 1.016, motion 1.018
#   u8:     MAE 0.00294, SSIM 0.99818, mean_shift 0.00166, hf 1.015, motion 1.018
# Limits: >=2x observed error (MAE, 1 - SSIM), observed + 0.015 (mean_shift).
CONFIG = WanTestConfig(
    "wan2.2-animate-14b",
    "2.2-animate-14b",
    "Wan-AI/Wan2.2-Animate-14B-Diffusers",
    "animate",
    (0.010, 0.995, 0.017),
    guidance=1.0,
    flow_shift=5.0,
)
PROMPT = "视频中的人在做动作"  # the default prompt of Wan's Animate config
INPUT_FILES = {
    "image": "wan_animate_ref.png",
    "pose_video": "wan_animate_pose.mp4",
    "face_video": "wan_animate_face.mp4",
}


def _load_golden() -> np.ndarray:
    path = get_wan_golden_path(f"wan_{CONFIG.config_id}_cpu_golden.npz")
    with np.load(path) as data:
        video, meta = data["video"], json.loads(str(data["meta"]))
    expected = {
        "steps": CONFIG.steps,
        "guidance": CONFIG.guidance,
        "num_frames": CONFIG.num_frames,
        "segment_frame_length": CONFIG.num_frames,
        "height": CONFIG.height,
        "width": CONFIG.width,
    }
    assert {k: meta["config"][k] for k in expected} == expected
    assert (meta["flow_shift"], meta["seed"]) == (CONFIG.flow_shift, GOLDEN_SEED)
    assert meta["prompt"] == PROMPT
    for name, file in INPUT_FILES.items():
        key = "input_image_sha256" if name == "image" else f"{name}_sha256"
        with open(get_wan_golden_path(file), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == meta[key], name
    return video


@pytest.mark.parametrize(
    "omni_runner",
    [
        pytest.param((CONFIG.path, None, {}), id="single"),
        # 1170 tokens per rank, 0.75 latent frames: every shard cuts a frame.
        pytest.param(
            (CONFIG.path, None, {"ulysses_degree": 8}),
            id="u8",
            marks=pytest.mark.multichip,
        ),
    ],
    indirect=True,
)
def test_wan_animate_matches_cpu_golden(omni_runner: OmniRunner) -> None:
    golden = _load_golden()
    inputs = {
        "prompt": PROMPT,
        "multi_modal_data": {
            name: get_wan_golden_path(file) for name, file in INPUT_FILES.items()
        },
    }
    sampling_params = OmniDiffusionSamplingParams(
        height=CONFIG.height,
        width=CONFIG.width,
        num_frames=CONFIG.num_frames,
        fps=30.0,
        num_inference_steps=CONFIG.steps,
        guidance_scale=CONFIG.guidance,
        seed=GOLDEN_SEED,
        generator_device="cpu",
        extra_args={"segment_frame_length": CONFIG.num_frames},
    )
    outputs = list(omni_runner.generate(inputs, sampling_params))
    video = extract_wan_video(
        outputs, (CONFIG.num_frames, CONFIG.height, CONFIG.width, 3)
    )
    video_u8 = np.round(np.clip(video, 0, 1) * 255).astype(np.uint8)
    metrics = compare_video_to_golden(video_u8, golden)
    mae_max, ssim_min, shift_max = CONFIG.limits
    hf_lo, hf_hi = HF_ENERGY_RATIO_RANGE
    motion_lo, motion_hi = MOTION_RATIO_RANGE
    assert metrics["mae"] <= mae_max, metrics
    assert metrics["ssim"] >= ssim_min, metrics
    assert metrics["mean_shift"] <= shift_max, metrics
    assert hf_lo <= metrics["hf_ratio"] <= hf_hi, metrics
    assert motion_lo <= metrics["motion_ratio"] <= motion_hi, metrics
