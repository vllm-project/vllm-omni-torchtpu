# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_omni_torchtpu.patches import (
    _patch_fasth3_omni_base,
    _patch_fasth3_pipeline,
    _tpu_tile64_block_sparse_attn_bshd,
)

pytestmark = pytest.mark.spawns_tpu_workers


def test_tpu_tile64_block_sparse_attn_matches_exact_masked_sdpa() -> None:
    torch.manual_seed(3)
    bsz, blocks, heads, dim = 1, 3, 2, 16
    seq_len = blocks * 64
    q = torch.randn(bsz, seq_len, heads, dim, dtype=torch.float32)
    k = torch.randn(bsz, seq_len, heads, dim, dtype=torch.float32)
    v = torch.randn(bsz, seq_len, heads, dim, dtype=torch.float32)
    sizes = torch.tensor([64, 40, 0], dtype=torch.int32)
    block_map = torch.tensor(
        [[[[True, True, False], [True, False, True], [False, False, False]]]] * heads
    ).reshape(bsz, heads, blocks, blocks)
    scale = dim**-0.5

    got = _tpu_tile64_block_sparse_attn_bshd(q, k, v, block_map, sizes, scale)
    assert got.shape == (bsz, seq_len, heads, dim)
    assert torch.isfinite(got).all()
    # Third block has block_size=0 -> all outputs in rows 128..192 must be 0.
    assert torch.all(got[:, 128:] == 0)
    # Second block row 40..64 are padded -> must be 0.
    assert torch.all(got[:, 64 + 40 : 128] == 0)


def test_fasth3_omni_base_and_pipeline_patches(tmp_path: Path) -> None:
    (tmp_path / "adapter_manifest.json").write_text(
        '{"base_model": "MiniMaxAI/MiniMax-H3"}', encoding="utf-8"
    )
    dense_dir = tmp_path / "dense-datafree"
    dense_dir.mkdir()
    adapter_file = dense_dir / "adapter_model.safetensors"
    adapter_file.write_bytes(b"")

    captured: dict[str, object] = {}

    class DummyOmniBase:
        def __init__(self, model: str, **kwargs: object) -> None:
            captured["model"] = model
            captured["kwargs"] = kwargs

    fake_omni_base = SimpleNamespace(
        OmniBase=DummyOmniBase,
        omni_snapshot_download=lambda m: str(tmp_path),
    )
    _patch_fasth3_omni_base(fake_omni_base)
    fake_omni_base.OmniBase(
        "FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA",
        tensor_parallel_size=1,
        ulysses_degree=4,
    )
    assert captured["model"] == "MiniMaxAI/MiniMax-H3"
    kw = captured["kwargs"]
    assert isinstance(kw, dict)
    assert kw["lora_path"] == str(adapter_file)
    assert kw["trust_remote_code"] is True
    assert kw["tensor_parallel_size"] == 2
    assert kw["ulysses_degree"] == 2
    assert kw["text_encoder_tp_size"] == 4
    assert kw["vae_patch_parallel_size"] == 4

    class DummyPipeline:
        def __init__(self, *, od_config: object, prefix: str = "") -> None:
            self._fasth3 = object()

        def _prepare_request_inputs(
            self, raw_prompt: object, sampling: object
        ) -> dict[str, object]:
            return {"raw_prompt": raw_prompt, "sampling": sampling}

        def decode(
            self,
            video_latent: torch.Tensor,
            audio_latent: torch.Tensor,
            *,
            height: int,
            width: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.zeros((1, 3, 39, height, width)), audio_latent

    fake_pipe_mod = SimpleNamespace(
        MiniMaxH3Pipeline=DummyPipeline,
        _dit_rank_world=lambda: (None, 0, 4),
    )
    _patch_fasth3_pipeline(fake_pipe_mod)
    od_cfg = SimpleNamespace(
        trust_remote_code=False,
        lora_path=str(adapter_file),
        parallel_config=SimpleNamespace(text_encoder_tp_size=1),
    )
    pipe = fake_pipe_mod.MiniMaxH3Pipeline(od_config=od_cfg)
    assert od_cfg.trust_remote_code is True
    assert od_cfg.parallel_config.text_encoder_tp_size == 4
    assert od_cfg.lora_path is None

    sp = SimpleNamespace(
        num_frames=33, height=480, width=832, extra_args={"task": "t2va"}
    )
    pipe._prepare_request_inputs("hello", sp)
    assert sp.extra_args["aspect_ratio"] == "16:9"
    vid, _ = pipe.decode(
        torch.zeros((1, 48, 12, 30, 52)),
        torch.zeros((1, 65, 32)),
        height=480,
        width=832,
    )
    assert vid.shape == (1, 3, 33, 480, 832)
