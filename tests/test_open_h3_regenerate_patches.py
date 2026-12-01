# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vllm_omni_torchtpu.patches import _patch_open_h3_encoder_processing


def test_open_h3_regenerate_remaps_v2v_video_to_source_video(tmp_path: Path) -> None:
    captured = {}

    def _fake_prep(prompt, sampling, *args, **kwargs):
        captured["mm"] = prompt["multi_modal_data"]
        return "ok"

    fake_mod = SimpleNamespace(
        prepare_encoder_inputs=_fake_prep,
        MINIMAX_H3_MIN_OUTPUT_SECONDS=4.0,
        prepare_edit_video=lambda *a, **kw: {},
        load_video_frames=lambda p: None,
    )
    _patch_open_h3_encoder_processing(fake_mod)
    assert fake_mod.MINIMAX_H3_MIN_OUTPUT_SECONDS == 0.1
    sp = SimpleNamespace(extra_args={"task": "t2va", "regenerate": True})
    res = fake_mod.prepare_encoder_inputs(
        {"prompt": "test", "multi_modal_data": {"video": "/tmp/v.mp4"}}, sp
    )
    assert res == "ok"
    assert captured["mm"] == {"source_video": "/tmp/v.mp4"}
    assert sp.extra_args["aspect_ratio"] == "16:9"

    asset = Path("/mnt/workspace/omni_enablement/harness/assets/input_480p.mp4")
    if asset.is_file():
        meta = fake_mod.prepare_edit_video(
            str(asset),
            target_width=832,
            target_height=480,
            target_frame_count=39,
            workdir=str(tmp_path),
            cover=True,
        )
        frames = fake_mod.load_video_frames(meta["prepared_path"])
        assert isinstance(frames, np.ndarray)
        assert frames.shape == (39, 480, 832, 3)
        assert frames.dtype == np.uint8


def test_open_h3_regenerate_marks_lora_is_fused() -> None:
    from vllm_omni_torchtpu.minimax_h3_turbo import (
        patch_minimax_h3_turbo_lora_fusion,
    )

    class _DummyPipe:
        _fasth3 = None
        _vdn = None
        _regenerate = object()

        def load_weights(self, weights):
            return set()

    assert (
        patch_minimax_h3_turbo_lora_fusion(
            SimpleNamespace(MiniMaxH3Pipeline=_DummyPipe)
        )
        is True
    )
    pipe = _DummyPipe()
    assert pipe.lora_is_fused is True
