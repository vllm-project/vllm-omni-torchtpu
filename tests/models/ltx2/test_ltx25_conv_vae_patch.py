# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm_omni.diffusion.models.ltx2 import ltx2_components, ltx2_runtime

from vllm_omni_torchtpu.patches import (
    _patch_ltx25_default_conv_vae,
    _patch_ltx25_snapshot_profile,
    _select_ltx25_snapshot_profile,
)

pytestmark = pytest.mark.spawns_tpu_workers


def test_ltx25_defaults_to_conv_vae_on_tpu():
    _patch_ltx25_default_conv_vae()
    cfg_default = SimpleNamespace(extras={})
    assert ltx2_components._ltx2_use_diffusion_decoder(cfg_default, "2.5") is False
    assert ltx2_runtime._ltx2_use_diffusion_decoder(cfg_default, "2.5") is False

    cfg_opt_in_diff = SimpleNamespace(extras={"ltx2_use_conv_vae": False})
    assert ltx2_components._ltx2_use_diffusion_decoder(cfg_opt_in_diff, "2.5") is True


def test_ltx25_snapshot_profile_selects_transformer_when_full_absent(tmp_path: Path):
    _patch_ltx25_snapshot_profile()
    tf_dir = tmp_path / "transformer"
    tf_dir.mkdir()
    (tf_dir / "config.json").write_text('{"ff_bias": false}', encoding="utf-8")
    sched_dir = tmp_path / "scheduler"
    sched_dir.mkdir()
    (sched_dir / "scheduler_config.json").write_text(
        '{"use_dynamic_shifting": false, "shift_terminal": null}', encoding="utf-8"
    )

    profile, distilled = _select_ltx25_snapshot_profile(
        ltx2_components.LTX25_FULL_COMPONENT_PROFILE, str(tmp_path)
    )
    assert distilled is True
    assert profile.transformer_subfolder == "transformer"
    assert profile.scheduler_use_dynamic_shifting is False
    assert profile.scheduler_shift_terminal is None

    # When transformer_full exists, keep the full profile intact.
    tf_full_dir = tmp_path / "transformer_full"
    tf_full_dir.mkdir()
    (tf_full_dir / "config.json").write_text('{"ff_bias": false}', encoding="utf-8")
    profile_full, distilled_full = _select_ltx25_snapshot_profile(
        ltx2_components.LTX25_FULL_COMPONENT_PROFILE, str(tmp_path)
    )
    assert distilled_full is False
    assert profile_full.transformer_subfolder == "transformer_full"
    assert profile_full.scheduler_use_dynamic_shifting is True
