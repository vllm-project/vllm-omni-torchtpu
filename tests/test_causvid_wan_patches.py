# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch

from vllm_omni_torchtpu.patches import (
    _register_causvid_wan_hooks,
    _resolve_causvid_ckpt_path,
)


def test_causvid_wan_hooks_patch_deploy_and_pipeline() -> None:
    _register_causvid_wan_hooks()
    from vllm_omni.config import stage_config
    from vllm_omni.diffusion.models.causvid_wan import (
        pipeline_causvid_wan,
        wan_cell,
        weights,
    )

    assert getattr(stage_config.resolve_deploy_yaml, "_tpu_causvid_patched", False)
    assert getattr(
        pipeline_causvid_wan.CausVidWanPipeline._plan_for,
        "_tpu_causvid_patched",
        False,
    )
    assert getattr(wan_cell.WanCell._init_noise, "_tpu_causvid_patched", False)
    assert getattr(weights.load_causvid_generator_state, "_tpu_causvid_patched", False)


def test_self_forcing_generator_ema_and_ckpt_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _register_causvid_wan_hooks()
    from vllm_omni.diffusion.models.causvid_wan import weights

    ckpt_file = tmp_path / "self_forcing_dmd.pt"
    expected = {"model.patch_embedding.bias": torch.tensor([1.0, 2.0])}
    torch.save({"generator_ema": expected}, ckpt_file)
    loaded = weights.load_causvid_generator_state(ckpt_file)
    assert set(loaded.keys()) == {"model.patch_embedding.bias"}
    assert torch.equal(
        loaded["model.patch_embedding.bias"], expected["model.patch_embedding.bias"]
    )

    # Create synthetic HF_HOME layout for gdhe17/Self-Forcing
    snap_dir = (
        tmp_path
        / "hf_home"
        / "hub"
        / "models--gdhe17--Self-Forcing"
        / "snapshots"
        / "abc123"
        / "checkpoints"
    )
    snap_dir.mkdir(parents=True)
    sf_pt = snap_dir / "self_forcing_dmd.pt"
    sf_pt.write_bytes(b"pt")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    resolved_sf = _resolve_causvid_ckpt_path("gdhe17/Self-Forcing")
    assert resolved_sf == str(sf_pt)

    # Fail closed if student checkpoint is missing from HF_HOME
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf_home"))
    with pytest.raises(FileNotFoundError):
        _resolve_causvid_ckpt_path("gdhe17/Self-Forcing")
