# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

import pytest
from vllm_omni.diffusion.models.taomate_h3 import packed as tm_packed
from vllm_omni.diffusion.models.taomate_h3 import pipeline as tm_pipeline
from vllm_omni.diffusion.models.taomate_h3 import schedule as tm_schedule

from vllm_omni_torchtpu.patches import (
    _register_taomate_h3_hooks,
    _resolve_taomate_lora_path,
)


@pytest.mark.spawns_tpu_workers
def test_taomate_h3_patches_install_and_run_cpu_schedules() -> None:
    _register_taomate_h3_hooks()
    v_sig, a_sig = tm_schedule.student_sigmas()
    assert len(v_sig) == 4 and len(a_sig) == 4
    layout = tm_packed.taomate_audio_only_packed_layout(
        text_len=16, audio_t=10, latent_h=54, latent_w=30
    )
    assert layout["seq_len"] >= 36
    assert getattr(
        tm_pipeline.TaoMateH3Pipeline.__init__, "_tpu_taomate_patched", False
    )
    assert tm_pipeline.TaoMateH3Pipeline._extract_prompt("hello") == ("hello", {})
    assert tm_pipeline.phases_for_frames(33) == 1
    lora_path = _resolve_taomate_lora_path()
    assert (
        lora_path is None or lora_path.endswith("cb17c57") or "TaoMate-H3" in lora_path
    )
