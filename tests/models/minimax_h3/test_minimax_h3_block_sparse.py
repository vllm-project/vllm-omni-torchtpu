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
"""CPU unit tests for opt-in TPU Pallas block-sparse attention.

Verifies:
- Default (backend not selected) leaves vLLM-Omni step setters, registry,
  and ``BLOCK_SPARSE_BACKENDS`` untouched and does not import the kernel.
- ``RAINFUSION_ATTN`` routes to ``TpuBlockSparseAttentionBackend`` via both
  ``OmniTpuPlatform.get_diffusion_attn_backend_cls`` and
  ``vllm_omni.diffusion.attention.selector`` without mutating
  ``BLOCK_SPARSE_BACKENDS``.
- ``BlockSparseSpec`` knobs (``sparsity``, ``start_step``, ``end_step``,
  ``skip_layers``) are read directly with no hard-coded defaults beyond the
  spec's own defaults.
- Step-gated dispatch falls back to dense Pallas flash attention with
  mask-free ``kv_len`` for warmup/tail steps, skipped layers, and non-self
  roles, then resets after the request.
- TorchDynamo traces step-gated forwards (standalone and inside a real
  upstream ``MiniMaxH3DiTBlock``) with 0 graph breaks and 0 per-step
  recompiles across dense->sparse transitions and repeat requests.
"""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from vllm_omni_torchtpu import attention as omni_attention
from vllm_omni_torchtpu import patches
from vllm_omni_torchtpu import rope as omni_rope
from vllm_omni_torchtpu.patches.minimax_h3 import (
    compat,
    qk_rope,
)
from vllm_omni_torchtpu.patches.minimax_h3 import (
    compile as h3_compile,
)
from vllm_omni_torchtpu.platform import OmniTpuPlatform

_SPARSE_CALLS: list[tuple[Any, ...]] = []
_DENSE_CALLS: list[tuple[Any, ...]] = []
_KV_LEN_CALLS: list[list[int]] = []


def _reset_calls() -> None:
    _SPARSE_CALLS.clear()
    _DENSE_CALLS.clear()
    _KV_LEN_CALLS.clear()


@torch.library.custom_op("h3bstest::flash_attention", mutates_args=())
def _fake_flash_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    _DENSE_CALLS.append((tuple(q.shape), float(scale)))
    return q.clone()


@_fake_flash_attention.register_fake
def _(q, k, v, scale):
    return q.new_empty((*q.shape[:3], v.shape[-1]))


@torch.library.custom_op("h3bstest::flash_attention_kv_len", mutates_args=())
def _fake_flash_attention_kv_len(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_len: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    _KV_LEN_CALLS.append(kv_len.tolist())
    return q.clone()


@_fake_flash_attention_kv_len.register_fake
def _(q, k, v, kv_len, scale):
    return q.new_empty((*q.shape[:3], v.shape[-1]))


@torch.library.custom_op("h3bstest::diffusion_block_sparse_attention", mutates_args=())
def _fake_block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_len: torch.Tensor,
    scale: float,
    prefix_blocks: int,
    block: int,
    max_density: float,
    tau: float,
    sink_stride: int,
) -> torch.Tensor:
    _SPARSE_CALLS.append(
        (
            scale,
            kv_len.tolist(),
            prefix_blocks,
            block,
            max_density,
            tau,
            sink_stride,
        )
    )
    return q * 2.0


@_fake_block_sparse_attention.register_fake
def _(
    q,
    k,
    v,
    kv_len,
    scale,
    prefix_blocks,
    block,
    max_density,
    tau,
    sink_stride,
):
    return q.new_empty((*q.shape[:3], v.shape[-1]))


@torch.library.custom_op("h3bstest::minimax_h3_qk_norm_rope", mutates_args=())
def _fake_h3_qk_norm_rope(
    qkv: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    head_dim: int,
    rotary_dim: int,
    block_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = qkv.shape
    dim = width // 3
    q = qkv[:, :dim].reshape(rows, -1, head_dim)
    k = qkv[:, dim : 2 * dim].reshape(rows, -1, head_dim)
    return (
        (q * wq.to(q.dtype)).reshape(rows, dim),
        (k * wk.to(k.dtype)).reshape(rows, dim),
    )


@_fake_h3_qk_norm_rope.register_fake
def _(qkv, wq, wk, cos, sin, eps, head_dim, rotary_dim, block_rows):
    shape = (qkv.shape[0], qkv.shape[1] // 3)
    return qkv.new_empty(shape), qkv.new_empty(shape)


@pytest.fixture
def isolated_block_sparse_state(monkeypatch):
    """Snapshot and restore forward_context setters, registry override, and ops."""
    from vllm_omni.diffusion import forward_context as fc
    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.attention.backends.registry import (
        DiffusionAttentionBackendEnum,
    )
    from vllm_omni.diffusion.models.minimax_h3 import denoise_loop

    orig_fc_step = getattr(
        fc,
        "_tpu_orig_set_forward_context_denoise_step_idx",
        fc.set_forward_context_denoise_step_idx,
    )
    orig_fc_total = getattr(
        fc,
        "_tpu_orig_set_forward_context_denoise_total_steps",
        fc.set_forward_context_denoise_total_steps,
    )
    mixin_cls = fc.DenoiseProgressMixin
    orig_record = getattr(
        mixin_cls,
        "_tpu_orig_record_denoise_step",
        mixin_cls.record_denoise_step,
    )
    saved_fc_step = fc.set_forward_context_denoise_step_idx
    saved_fc_total = fc.set_forward_context_denoise_total_steps
    saved_record = mixin_cls.record_denoise_step
    saved_dl_step = denoise_loop.set_forward_context_denoise_step_idx
    saved_dl_total = denoise_loop.set_forward_context_denoise_total_steps
    had_orig_step = hasattr(fc, "_tpu_orig_set_forward_context_denoise_step_idx")
    had_orig_total = hasattr(fc, "_tpu_orig_set_forward_context_denoise_total_steps")
    had_orig_record = hasattr(mixin_cls, "_tpu_orig_record_denoise_step")
    had_override = DiffusionAttentionBackendEnum.RAINFUSION_ATTN.is_overridden()
    prev_path = (
        DiffusionAttentionBackendEnum.RAINFUSION_ATTN.get_path()
        if had_override
        else None
    )

    # Start clean (as if block-sparse had never been selected).
    fc.set_forward_context_denoise_step_idx = orig_fc_step
    fc.set_forward_context_denoise_total_steps = orig_fc_total
    mixin_cls.record_denoise_step = orig_record
    denoise_loop.set_forward_context_denoise_step_idx = orig_fc_step
    denoise_loop.set_forward_context_denoise_total_steps = orig_fc_total
    if hasattr(fc, "_tpu_orig_set_forward_context_denoise_step_idx"):
        delattr(fc, "_tpu_orig_set_forward_context_denoise_step_idx")
    if hasattr(fc, "_tpu_orig_set_forward_context_denoise_total_steps"):
        delattr(fc, "_tpu_orig_set_forward_context_denoise_total_steps")
    if hasattr(mixin_cls, "_tpu_orig_record_denoise_step"):
        delattr(mixin_cls, "_tpu_orig_record_denoise_step")
    if hasattr(fc, "_tpu_block_sparse_step_state"):
        delattr(fc, "_tpu_block_sparse_step_state")
    DiffusionAttentionBackendEnum.RAINFUSION_ATTN.clear_override()
    selector._cached_get_backend_cls.cache_clear()

    monkeypatch.setattr(omni_attention, "_flash_attention", _fake_flash_attention)
    monkeypatch.setattr(
        omni_attention, "_flash_attention_kv_len", _fake_flash_attention_kv_len
    )
    monkeypatch.setattr(
        omni_attention, "_block_sparse_attention", _fake_block_sparse_attention
    )
    _reset_calls()
    try:
        yield SimpleNamespace(
            fc=fc,
            denoise_loop=denoise_loop,
            orig_step=orig_fc_step,
            orig_total=orig_fc_total,
        )
    finally:
        fc.set_forward_context_denoise_step_idx = saved_fc_step
        fc.set_forward_context_denoise_total_steps = saved_fc_total
        mixin_cls.record_denoise_step = saved_record
        denoise_loop.set_forward_context_denoise_step_idx = saved_dl_step
        denoise_loop.set_forward_context_denoise_total_steps = saved_dl_total
        if had_orig_step:
            fc._tpu_orig_set_forward_context_denoise_step_idx = orig_fc_step
        elif hasattr(fc, "_tpu_orig_set_forward_context_denoise_step_idx"):
            delattr(fc, "_tpu_orig_set_forward_context_denoise_step_idx")
        if had_orig_total:
            fc._tpu_orig_set_forward_context_denoise_total_steps = orig_fc_total
        elif hasattr(fc, "_tpu_orig_set_forward_context_denoise_total_steps"):
            delattr(fc, "_tpu_orig_set_forward_context_denoise_total_steps")
        if had_orig_record:
            mixin_cls._tpu_orig_record_denoise_step = orig_record
        elif hasattr(mixin_cls, "_tpu_orig_record_denoise_step"):
            delattr(mixin_cls, "_tpu_orig_record_denoise_step")
        DiffusionAttentionBackendEnum.RAINFUSION_ATTN.clear_override()
        if had_override and prev_path is not None:
            from vllm_omni.diffusion.attention.backends.registry import (
                register_diffusion_backend,
            )

            register_diffusion_backend(
                DiffusionAttentionBackendEnum.RAINFUSION_ATTN, prev_path
            )
        selector._cached_get_backend_cls.cache_clear()
        _reset_calls()


def test_default_path_untouched_and_no_kernel_import_at_plugin_load():
    """Default plugin load and dense backend leave block-sparse completely inert."""
    code = """
import sys
from vllm_omni.diffusion import data as diff_data
from vllm_omni.diffusion import forward_context as fc
from vllm_omni.diffusion.attention.backends.registry import (
    DiffusionAttentionBackendEnum,
)
import vllm_omni_torchtpu
from vllm_omni_torchtpu import patches
from vllm_omni_torchtpu.platform import OmniTpuPlatform

platform = OmniTpuPlatform()
assert "vllm_omni_torchtpu.kernels.diffusion_attention.block_sparse" not in sys.modules
assert not getattr(
    fc.set_forward_context_denoise_step_idx,
    patches._BLOCK_SPARSE_STEP_GATE_PATCHED,
    False,
)
assert not getattr(
    fc.set_forward_context_denoise_total_steps,
    patches._BLOCK_SPARSE_STEP_GATE_PATCHED,
    False,
)
assert not getattr(
    fc.DenoiseProgressMixin.record_denoise_step,
    patches._BLOCK_SPARSE_STEP_GATE_PATCHED,
    False,
)
assert not DiffusionAttentionBackendEnum.RAINFUSION_ATTN.is_overridden()
assert diff_data.BLOCK_SPARSE_BACKENDS == frozenset({"RAINFUSION_ATTN"})

for req, expected in (
    (None, "vllm_omni_torchtpu.attention.TpuFlashAttentionBackend"),
    ("FLASH_ATTN", "vllm_omni_torchtpu.attention.TpuFlashAttentionBackend"),
    ("SDPA", "vllm_omni_torchtpu.attention.TpuSDPABackend"),
):
    got = platform.get_diffusion_attn_backend_cls(req, 128)
    assert got == expected, (req, got)

from vllm_omni_torchtpu.attention import TpuFlashAttentionImpl

_impl = TpuFlashAttentionImpl(num_heads=2, head_size=128, softmax_scale=128**-0.5)
assert _impl is not None
assert "vllm_omni_torchtpu.kernels.diffusion_attention.block_sparse" not in sys.modules
assert not getattr(
    fc.set_forward_context_denoise_step_idx,
    patches._BLOCK_SPARSE_STEP_GATE_PATCHED,
    False,
)
assert not DiffusionAttentionBackendEnum.RAINFUSION_ATTN.is_overridden()
assert diff_data.BLOCK_SPARSE_BACKENDS == frozenset({"RAINFUSION_ATTN"})
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env.pop("VLLM_OMNI_COMPILE", None)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_compile_eager_op_prebuild_does_not_import_block_sparse_kernel():
    """VLLM_OMNI_COMPILE=regional + _build_dit_ops_eagerly() keeps kernel unloaded."""
    code = """
import sys
from vllm_omni_torchtpu import patches
from vllm_omni_torchtpu.platform import OmniTpuPlatform

platform = OmniTpuPlatform()
assert (
    platform.get_diffusion_attn_backend_cls(None, 128)
    == "vllm_omni_torchtpu.attention.TpuFlashAttentionBackend"
)
patches._build_dit_ops_eagerly()
assert "vllm_omni_torchtpu.kernels.diffusion_attention.block_sparse" not in sys.modules
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["VLLM_OMNI_COMPILE"] = "regional"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_rainfusion_routing_and_selector_without_mutating_omni_constants(
    monkeypatch, isolated_block_sparse_state
):
    """RAINFUSION_ATTN routes to TPU block-sparse via platform and selector."""
    from vllm_omni.diffusion import data as diff_data
    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.attention.backends.registry import (
        DiffusionAttentionBackendEnum,
    )
    from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, BlockSparseSpec

    monkeypatch.setattr(patches, "apply_omni_model_specific_patches", lambda: None)

    orig_backends = diff_data.BLOCK_SPARSE_BACKENDS
    assert orig_backends == frozenset({"RAINFUSION_ATTN"})

    # Default selection stays dense and does NOT install the step-gate wrapper.
    assert (
        OmniTpuPlatform.get_diffusion_attn_backend_cls(None, 128)
        == "vllm_omni_torchtpu.attention.TpuFlashAttentionBackend"
    )
    assert not getattr(
        isolated_block_sparse_state.fc.set_forward_context_denoise_step_idx,
        patches._BLOCK_SPARSE_STEP_GATE_PATCHED,
        False,
    )
    assert not DiffusionAttentionBackendEnum.RAINFUSION_ATTN.is_overridden()

    # Selecting RAINFUSION_ATTN (case-insensitive) routes to TPU block-sparse.
    for name in ("RAINFUSION_ATTN", "rainfusion_attn"):
        assert (
            OmniTpuPlatform.get_diffusion_attn_backend_cls(name, 128)
            == "vllm_omni_torchtpu.attention.TpuBlockSparseAttentionBackend"
        )

    assert diff_data.BLOCK_SPARSE_BACKENDS is orig_backends
    assert set(diff_data.BLOCK_SPARSE_BACKENDS) == {"RAINFUSION_ATTN"}
    assert DiffusionAttentionBackendEnum.RAINFUSION_ATTN.is_overridden()
    assert getattr(
        isolated_block_sparse_state.fc.set_forward_context_denoise_step_idx,
        patches._BLOCK_SPARSE_STEP_GATE_PATCHED,
        False,
    )
    assert getattr(
        isolated_block_sparse_state.fc.set_forward_context_denoise_total_steps,
        patches._BLOCK_SPARSE_STEP_GATE_PATCHED,
        False,
    )
    assert getattr(
        isolated_block_sparse_state.fc.DenoiseProgressMixin.record_denoise_step,
        patches._BLOCK_SPARSE_STEP_GATE_PATCHED,
        False,
    )

    backend_cls = omni_attention.TpuBlockSparseAttentionBackend
    assert backend_cls.supports_prefix_kv_slicing is True
    assert backend_cls.supports_attention_mask() is True
    assert backend_cls.get_name() == "TPU_BLOCK_SPARSE"
    assert backend_cls.get_impl_cls() is omni_attention.TpuBlockSparseAttentionImpl

    # Verify selector.get_attn_backend_for_role and get_attn_backend_for_capability.
    import vllm_omni.platforms as omni_platforms

    monkeypatch.setattr(omni_platforms, "current_omni_platform", OmniTpuPlatform)
    selector._cached_get_backend_cls.cache_clear()

    cfg = AttentionConfig(
        default=AttentionSpec(
            backend="RAINFUSION_ATTN",
            block_sparse=BlockSparseSpec(sparsity=0.75, start_step=10),
        )
    )
    resolved_cls, resolved_spec = selector.get_attn_backend_for_role(
        role="self", head_size=128, attention_config=cfg
    )
    assert resolved_cls is backend_cls
    assert resolved_spec is not None
    assert resolved_spec.block_sparse is not None
    assert resolved_spec.block_sparse.sparsity == 0.75
    assert resolved_spec.block_sparse.start_step == 10

    cap_cls = selector.get_attn_backend_for_capability(
        role="self", attention_config=cfg
    )
    assert cap_cls is backend_cls


def test_block_sparse_spec_defaults_and_validation(
    monkeypatch, isolated_block_sparse_state
):
    """Read sparsity/start_step/end_step from BlockSparseSpec with no extra defaults."""
    from vllm_omni.diffusion.data import AttentionSpec, BlockSparseSpec

    # Explicit spec values flow through unchanged.
    spec = AttentionSpec(
        backend="RAINFUSION_ATTN",
        block_sparse=BlockSparseSpec(
            sparsity=0.75,
            start_step=10,
            end_step=2,
            skip_layers="0-1,48",
        ),
    )
    impl = omni_attention.TpuBlockSparseAttentionImpl(
        num_heads=4,
        head_size=128,
        softmax_scale=128**-0.5,
        prefix="blocks.5.attn",
        backend_kwargs=spec.backend_kwargs(),
    )
    assert impl.sparsity == 0.75
    assert impl.max_density == pytest.approx(0.25)
    assert impl.start_step == 10
    assert impl.end_step == 2
    assert impl.skip_layers == frozenset({0, 1, 48})
    assert impl.layer_index == 5

    # Default spec and omitted backend_kwargs both match BlockSparseSpec() defaults.
    default_spec = BlockSparseSpec()
    for bkw in (AttentionSpec(backend="RAINFUSION_ATTN").backend_kwargs(), None, {}):
        impl_def = omni_attention.TpuBlockSparseAttentionImpl(
            num_heads=4,
            head_size=128,
            softmax_scale=128**-0.5,
            prefix="blocks.5.attn",
            backend_kwargs=bkw,
        )
        assert impl_def.sparsity == default_spec.sparsity
        assert impl_def.start_step == default_spec.start_step
        assert impl_def.end_step == default_spec.end_step

    # Non-bf16 precision warns once.
    mock_warn = MagicMock()
    monkeypatch.setattr(omni_attention.logger, "warning_once", mock_warn)
    omni_attention.TpuBlockSparseAttentionImpl(
        num_heads=4,
        head_size=128,
        softmax_scale=128**-0.5,
        backend_kwargs={"sparsity": 0.75, "precision": "fp8"},
    )
    mock_warn.assert_called_once()

    # Validation errors on bad arguments.
    for bad_kw in (
        {"sparsity": -0.1},
        {"sparsity": 1.0},
        {"start_step": -1},
        {"end_step": -1},
        {"block_size": 0},
        {"block_size": 100},
    ):
        with pytest.raises(ValueError):
            omni_attention.TpuBlockSparseAttentionImpl(
                num_heads=4,
                head_size=128,
                softmax_scale=128**-0.5,
                backend_kwargs=bad_kw,
            )

    # Validation errors on forward inputs.
    q = torch.randn(1, 512, 4, 128, dtype=torch.bfloat16)
    k_bad_gqa = torch.randn(1, 512, 3, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="multiple of"):
        impl.forward(q, k_bad_gqa, k_bad_gqa)

    for bad_len in (True, 0, -1, 513, 128.0):
        with pytest.raises(ValueError, match="valid_kv_length"):
            impl.forward(
                q,
                q,
                q,
                SimpleNamespace(attn_mask=None, extra={"valid_kv_length": bad_len}),
            )


def test_step_gate_dense_warmup_sparse_tail_and_request_reset(
    monkeypatch, isolated_block_sparse_state
):
    """Steps 0..start_step-1 and trailing end_step run dense flash kv_len."""
    from vllm_omni.diffusion.attention.backends.abstract import (
        AttentionMetadata,
        VideoTokenLayout,
        VideoTokenSpan,
    )
    from vllm_omni.diffusion.data import AttentionSpec, BlockSparseSpec
    from vllm_omni.diffusion.forward_context import (
        ForwardContext,
        override_forward_context,
    )

    monkeypatch.setattr(patches, "apply_omni_model_specific_patches", lambda: None)
    # Trigger selection (which installs _patch_block_sparse_step_gate and rebinds
    # already-imported denoise_loop.set_forward_context_denoise_step_idx).
    assert (
        OmniTpuPlatform.get_diffusion_attn_backend_cls("RAINFUSION_ATTN", 128)
        == "vllm_omni_torchtpu.attention.TpuBlockSparseAttentionBackend"
    )
    # Second call is idempotent.
    wrapped_step = isolated_block_sparse_state.fc.set_forward_context_denoise_step_idx
    patches._patch_block_sparse_step_gate()
    assert (
        isolated_block_sparse_state.fc.set_forward_context_denoise_step_idx
        is wrapped_step
    )

    spec = AttentionSpec(
        backend="RAINFUSION_ATTN",
        block_sparse=BlockSparseSpec(
            sparsity=0.75, start_step=10, end_step=2, skip_layers="0-1"
        ),
    )
    bkw = {**(spec.backend_kwargs() or {}), "block_size": 128}
    imp_skip = omni_attention.TpuBlockSparseAttentionImpl(
        2, 128, 128**-0.5, prefix="blocks.0.attn", backend_kwargs=bkw, role="self"
    )
    imp_refiner = omni_attention.TpuBlockSparseAttentionImpl(
        2,
        128,
        128**-0.5,
        prefix="token_refiner.blocks.0.attn",
        backend_kwargs=bkw,
        role="minimax_h3.token_refiner",
    )
    imp_active = omni_attention.TpuBlockSparseAttentionImpl(
        2, 128, 128**-0.5, prefix="blocks.2.attn", backend_kwargs=bkw, role="self"
    )
    assert not imp_skip._sparse_step_active
    assert not imp_refiner._sparse_step_active
    assert not imp_active._sparse_step_active

    q = torch.ones(1, 512, 2, 128, dtype=torch.bfloat16)
    meta_padded = AttentionMetadata(
        attn_mask=None,
        extra={"valid_kv_length": 480},
        video_layout=VideoTokenLayout(prefix_len=140, latent_grid=(2, 10, 17)),
    )
    meta_full = AttentionMetadata(
        attn_mask=None,
        extra={"valid_kv_length": 512},
        video_layout=VideoTokenLayout(prefix_len=140, latent_grid=(2, 12, 16)),
    )

    publish = (
        isolated_block_sparse_state.denoise_loop.minimax_h3_publish_denoise_progress
    )
    total_steps = 15

    with override_forward_context(ForwardContext()):
        # Warmup steps 0..9 -> dense Pallas flash with mask-free kv_len.
        for step in range(10):
            publish(step, 1.0 - step / total_steps, total_steps)
            assert not imp_active._sparse_step_active
            _reset_calls()
            out_pad = imp_active.forward(q, q, q, meta_padded)
            assert _KV_LEN_CALLS == [[480]]
            assert _SPARSE_CALLS == []
            assert float(out_pad[0, 0, 0, 0]) == 1.0

        # Unpadded warmup call routes to plain flash op.
        _reset_calls()
        imp_active.forward(q, q, q, meta_full)
        assert len(_DENSE_CALLS) == 1
        assert _KV_LEN_CALLS == []
        assert _SPARSE_CALLS == []

        # Sparse steps 10..12 -> sparse op with prefix_tokens from VideoTokenLayout.
        for step in range(10, 13):
            publish(step, 1.0 - step / total_steps, total_steps)
            assert imp_active._sparse_step_active
            assert not imp_skip._sparse_step_active
            assert not imp_refiner._sparse_step_active
            _reset_calls()
            out_sp = imp_active.forward(q, q, q, meta_padded)
            assert len(_SPARSE_CALLS) == 1
            assert _SPARSE_CALLS[0][1] == [480]  # kv_len tensor
            assert _SPARSE_CALLS[0][2] == 2  # prefix_blocks = ceil(140 / 128)
            assert _SPARSE_CALLS[0][3] == 128  # block
            assert _SPARSE_CALLS[0][4] == pytest.approx(0.25)  # max_density
            assert float(out_sp[0, 0, 0, 0]) == 2.0

            # Skipped layer and token refiner stay dense even during sparse steps.
            _reset_calls()
            imp_skip.forward(q, q, q, meta_padded)
            imp_refiner.forward(q, q, q, meta_padded)
            assert _KV_LEN_CALLS == [[480], [480]]
            assert _SPARSE_CALLS == []

        # Multi-span VideoTokenLayout extracts target span start -> prefix_blocks.
        meta_spans = AttentionMetadata(
            attn_mask=None,
            extra={"valid_kv_length": 480},
            video_layout=VideoTokenLayout(
                used_len=480,
                video_spans=(
                    VideoTokenSpan(start=20, latent_grid=(1, 4, 4), role="reference"),
                    VideoTokenSpan(start=100, latent_grid=(2, 10, 19), role="target"),
                ),
            ),
        )
        _reset_calls()
        imp_active.forward(q, q, q, meta_spans)
        assert _SPARSE_CALLS[0][2] == 1  # ceil(100 / 128)

        # Explicit extra["prefix_tokens"] quantizes to the same prefix_blocks
        # for token counts inside the same block (64 and 100 -> 1; 140 and 200 -> 2).
        for pfx_tok, exp_blocks in ((64, 1), (100, 1), (140, 2), (200, 2)):
            meta_explicit_prefix = AttentionMetadata(
                attn_mask=None,
                extra={"valid_kv_length": 480, "prefix_tokens": pfx_tok},
                video_layout=VideoTokenLayout(prefix_len=140, latent_grid=(2, 10, 17)),
            )
            _reset_calls()
            imp_active.forward(q, q, q, meta_explicit_prefix)
            assert _SPARSE_CALLS[0][2] == exp_blocks

        # Non-sparse fallbacks even during active step (mask, float32, short seq).
        _reset_calls()
        meta_masked = AttentionMetadata(
            attn_mask=torch.ones(1, 512, dtype=torch.bool),
            extra={"valid_kv_length": 480},
        )
        imp_active.forward(q, q, q, meta_masked)
        assert _SPARSE_CALLS == [] and _KV_LEN_CALLS == [[512]]

        _reset_calls()
        imp_active.forward(q.float(), q.float(), q.float(), None)
        assert _SPARSE_CALLS == []

        _reset_calls()
        short_q = torch.ones(1, 256, 2, 128, dtype=torch.bfloat16)
        imp_active.forward(short_q, short_q, short_q, None)
        assert _SPARSE_CALLS == [] and len(_DENSE_CALLS) == 1

        # Trailing end_step steps (13..14) return to dense flash kv_len.
        for step in (13, 14):
            publish(step, 1.0 - step / total_steps, total_steps)
            assert not imp_active._sparse_step_active
            _reset_calls()
            imp_active.forward(q, q, q, meta_padded)
            assert _KV_LEN_CALLS == [[480]]
            assert _SPARSE_CALLS == []

        # Request reset clears active state so the next request starts dense.
        publish(None, None, None)
        assert not imp_active._sparse_step_active
        _reset_calls()
        imp_active.forward(q, q, q, meta_padded)
        assert _KV_LEN_CALLS == [[480]]
        assert _SPARSE_CALLS == []

    # Step-gate updates also work outside ForwardContext.
    fc = isolated_block_sparse_state.fc
    fc.set_forward_context_denoise_total_steps(15)
    fc.set_forward_context_denoise_step_idx(9)
    assert not imp_active._sparse_step_active
    fc.set_forward_context_denoise_step_idx(10)
    assert imp_active._sparse_step_active
    fc.set_forward_context_denoise_step_idx(None)
    assert not imp_active._sparse_step_active


def test_record_denoise_step_with_end_step_updates_gate_after_total_steps(
    monkeypatch, isolated_block_sparse_state
):
    """DenoiseProgressMixin.record_denoise_step(step, total_steps=N) updates gates."""
    from vllm_omni.diffusion.data import AttentionSpec, BlockSparseSpec
    from vllm_omni.diffusion.forward_context import (
        DenoiseProgressMixin,
        ForwardContext,
        override_forward_context,
    )

    monkeypatch.setattr(patches, "apply_omni_model_specific_patches", lambda: None)
    assert (
        OmniTpuPlatform.get_diffusion_attn_backend_cls("RAINFUSION_ATTN", 128)
        == "vllm_omni_torchtpu.attention.TpuBlockSparseAttentionBackend"
    )

    class _DummyPipeline(DenoiseProgressMixin):
        pass

    spec = AttentionSpec(
        backend="RAINFUSION_ATTN",
        block_sparse=BlockSparseSpec(sparsity=0.75, start_step=3, end_step=2),
    )
    impl = omni_attention.TpuBlockSparseAttentionImpl(
        2,
        128,
        128**-0.5,
        prefix="blocks.2.attn",
        backend_kwargs={**(spec.backend_kwargs() or {}), "block_size": 128},
        role="self",
    )
    pipe = _DummyPipeline()

    # Request 1 (total_steps=15): steps 0..2 dense, 3..12 sparse, 13..14 dense.
    with override_forward_context(ForwardContext()):
        for step in range(15):
            pipe.record_denoise_step(step, total_steps=15)
            expected_sparse = 3 <= step < 13
            assert impl._sparse_step_active is expected_sparse, (15, step)

    # Request 2 (different total_steps=10): steps 0..2 dense, 3..7 sparse, 8..9 dense.
    with override_forward_context(ForwardContext()):
        for step in range(10):
            pipe.record_denoise_step(step, total_steps=10)
            expected_sparse = 3 <= step < 8
            assert impl._sparse_step_active is expected_sparse, (10, step)
        pipe.record_denoise_step(None, total_steps=None)
        assert not impl._sparse_step_active


def _build_small_h3_block_with_block_sparse(
    impl: omni_attention.TpuBlockSparseAttentionImpl,
):
    """Build a real upstream ``MiniMaxH3DiTBlock`` using TpuBlockSparseAttention."""
    from vllm_omni.diffusion.layers.activation import SiluAndMul
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3_mod

    head_dim = 128
    rot_dim = 96
    num_heads = 2
    hidden_size = num_heads * head_dim
    time_dim = 64
    ffn_hidden = 512
    modality_num = 3
    eps = 1e-6

    class _ParallelLinear(torch.nn.Linear):
        def forward(self, x: torch.Tensor):
            return super().forward(x), None

    class _RMSNorm(torch.nn.Module):
        def __init__(self, size: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(size, dtype=torch.bfloat16))
            self.variance_epsilon = eps

    class _AttnLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn_backend = omni_attention.TpuBlockSparseAttentionBackend
            self.attention = impl
            self.use_ring = False
            self.skip_sequence_parallel = True
            self._schedule_configured = False

        def effective_attention(self):
            return self.attention, self.attn_backend, None

        def forward(self, query, key, value, attn_metadata=None):
            return self.attention.forward(query, key, value, attn_metadata)

    torch.manual_seed(0)
    adaln = h3_mod.MiniMaxH3AdalnProj.__new__(h3_mod.MiniMaxH3AdalnProj)
    torch.nn.Module.__init__(adaln)
    adaln._adaln_cache = None
    adaln._offload_weights = False
    adaln._weight_stager = None
    adaln._host_signature = None
    adaln._cache_name = "blocks.2.adaln_proj.linear"
    adaln.expand_ratio = 6
    adaln.modality_num = modality_num
    adaln.hidden_size = hidden_size
    adaln.linear = _ParallelLinear(
        time_dim, 6 * hidden_size * modality_num, bias=True, dtype=torch.bfloat16
    )

    attn = h3_mod.MiniMaxH3Attention.__new__(h3_mod.MiniMaxH3Attention)
    torch.nn.Module.__init__(attn)
    attn._prefix = "blocks.2.attn"
    attn.num_heads = num_heads
    attn.num_kv_heads = num_heads
    attn.head_dim = head_dim
    attn.rot_dim = rot_dim
    attn.vdn = None
    attn.to_gate_compress = None
    attn.vsa_sparsity = None
    attn.vsa_tile_size = 64
    attn.vsa_ref_policy = None
    attn.vsa_ref_keep_rate = None
    attn.rope = SimpleNamespace(is_neox_style=True)
    attn.qkv_proj = _ParallelLinear(
        hidden_size, 3 * hidden_size, bias=False, dtype=torch.bfloat16
    )
    attn.out_proj = _ParallelLinear(
        hidden_size, hidden_size, bias=False, dtype=torch.bfloat16
    )
    attn.q_norm = _RMSNorm(head_dim)
    attn.k_norm = _RMSNorm(head_dim)
    attn.attention = _AttnLayer()

    mlp = h3_mod.MiniMaxH3MLP.__new__(h3_mod.MiniMaxH3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.fc1 = _ParallelLinear(
        hidden_size, 2 * ffn_hidden, bias=False, dtype=torch.bfloat16
    )
    act = SiluAndMul.__new__(SiluAndMul)
    torch.nn.Module.__init__(act)
    act._forward_method = act.forward_native
    mlp.act_fn = act
    mlp.fc2 = _ParallelLinear(ffn_hidden, hidden_size, bias=False, dtype=torch.bfloat16)

    block = h3_mod.MiniMaxH3DiTBlock.__new__(h3_mod.MiniMaxH3DiTBlock)
    torch.nn.Module.__init__(block)
    block.layer_index = 2
    block.norm1 = _RMSNorm(hidden_size)
    block.norm2 = _RMSNorm(hidden_size)
    block.attn = attn
    block.mlp = mlp
    block.adaln_proj = adaln
    return block


def test_block_sparse_step_gate_dynamo_zero_graph_breaks_and_no_per_step_recompile(
    monkeypatch, isolated_block_sparse_state
):
    """Step-gated forward traces with 0 graph breaks and <=2 graphs across all steps."""
    from vllm_omni.diffusion.attention.backends.abstract import VideoTokenLayout
    from vllm_omni.diffusion.data import AttentionSpec, BlockSparseSpec
    from vllm_omni.diffusion.forward_context import (
        ForwardContext,
        override_forward_context,
    )
    from vllm_omni.diffusion.layers import indexed_modulation as idx_mod
    from vllm_omni.diffusion.models.minimax_h3 import (
        minimax_h3_blocks as h3_blocks_mod,
    )
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3_mod

    monkeypatch.setattr(patches, "apply_omni_model_specific_patches", lambda: None)
    assert (
        OmniTpuPlatform.get_diffusion_attn_backend_cls("RAINFUSION_ATTN", 128)
        == "vllm_omni_torchtpu.attention.TpuBlockSparseAttentionBackend"
    )

    # Wire MiniMax-H3 compile-path patches with CPU custom ops.
    orig_attn_cls = h3_mod.MiniMaxH3Attention
    orig_forward = orig_attn_cls.__dict__.get(
        "_tpu_orig_forward", orig_attn_cls.forward
    )
    orig_packed = orig_attn_cls.__dict__.get(
        "_tpu_orig_run_packed_attention", orig_attn_cls._run_packed_attention
    )
    monkeypatch.setattr(orig_attn_cls, "forward", orig_forward)
    monkeypatch.delattr(orig_attn_cls, "_tpu_orig_forward", raising=False)
    monkeypatch.setattr(orig_attn_cls, "_run_packed_attention", orig_packed)
    monkeypatch.delattr(orig_attn_cls, "_tpu_orig_run_packed_attention", raising=False)
    for fn_name, _, _ in compat.INDEXED_MODULATION_FUNCTIONS:
        marker = f"_tpu_orig_{fn_name}"
        orig_fn = getattr(idx_mod, marker, getattr(idx_mod, fn_name))
        monkeypatch.setattr(idx_mod, fn_name, orig_fn)
        monkeypatch.delattr(idx_mod, marker, raising=False)
        if hasattr(h3_mod, fn_name):
            monkeypatch.setattr(h3_mod, fn_name, orig_fn)
        if hasattr(h3_blocks_mod, fn_name):
            monkeypatch.setattr(h3_blocks_mod, fn_name, orig_fn)

    monkeypatch.setattr(omni_rope, "_minimax_h3_qk_norm_rope", _fake_h3_qk_norm_rope)
    monkeypatch.setattr(
        qk_rope, "_minimax_h3_qk_norm_rope_fn", omni_rope.minimax_h3_qk_norm_rope
    )
    monkeypatch.setattr(qk_rope, "_H3_ROPE_TABLES", [None, None])
    monkeypatch.setattr(qk_rope, "_is_tpu", lambda _v: True)
    monkeypatch.setattr(h3_compile, "_is_tpu", lambda _v: True)
    monkeypatch.setattr(compat, "upstream_handles_device", lambda _t: False)

    assert compat.patch_indexed_modulation() is True
    assert qk_rope.patch_attention_fused_qk_norm_rope() is True
    assert h3_compile.patch_packed_attention_compile_through() is True

    spec = AttentionSpec(
        backend="RAINFUSION_ATTN",
        block_sparse=BlockSparseSpec(sparsity=0.75, start_step=5),
    )
    impl = omni_attention.TpuBlockSparseAttentionImpl(
        num_heads=2,
        head_size=128,
        softmax_scale=128**-0.5,
        prefix="blocks.2.attn",
        backend_kwargs={**(spec.backend_kwargs() or {}), "block_size": 128},
        role="self",
    )
    block = _build_small_h3_block_with_block_sparse(impl)

    packed_total = 512
    valid_kv = 480
    video_layout = VideoTokenLayout(prefix_len=140, latent_grid=(2, 10, 17))

    def _make_inputs(seed: int, *, kv_len: int = valid_kv):
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn(packed_total, 256, generator=gen, dtype=torch.bfloat16)
        t_emb = torch.randn(4, 64, generator=gen, dtype=torch.bfloat16)
        combined_indices = torch.randint(
            0, 12, (packed_total,), generator=gen, dtype=torch.long
        )
        theta = torch.randn(packed_total, 48, generator=gen)
        rope_table = torch.cat((theta.cos(), theta.sin()), dim=-1).to(torch.bfloat16)
        cu_seqlens = torch.tensor([0, kv_len, packed_total], dtype=torch.int32)
        return x, {
            "t_emb": t_emb,
            "combined_indices": combined_indices,
            "rope_table": rope_table,
            "cu_seqlens": cu_seqlens,
            "max_seqlen": kv_len,
            "packed_total": packed_total,
            "num_requests": 1,
            "video_layout": video_layout,
        }

    publish = (
        isolated_block_sparse_state.denoise_loop.minimax_h3_publish_denoise_progress
    )
    torch._dynamo.reset()
    try:
        with override_forward_context(ForwardContext()), torch.no_grad():
            x0, kw0 = _make_inputs(1)

            # 1. Zero graph breaks in dense warmup phase (step 2 < start_step=5).
            publish(2, 0.8, 10)
            expl_dense = torch._dynamo.explain(block)(x0, **kw0)
            assert expl_dense.graph_count == 1, expl_dense
            assert expl_dense.graph_break_count == 0, expl_dense.break_reasons

            # 2. Zero graph breaks in sparse phase (step 6 >= start_step=5).
            torch._dynamo.reset()
            publish(6, 0.4, 10)
            expl_sparse = torch._dynamo.explain(block)(x0, **kw0)
            assert expl_sparse.graph_count == 1, expl_sparse
            assert expl_sparse.graph_break_count == 0, expl_sparse.break_reasons

            # 3. Full multi-step compile loop: at most 2 graphs total (dense + sparse),
            #    zero per-step recompiles, and zero recompiles on a second request.
            torch._dynamo.reset()
            graphs = []

            def recording_backend(gm, example_inputs):
                graphs.append(gm)
                return gm.forward

            compiled = torch.compile(
                block, backend=recording_backend, fullgraph=True, dynamic=False
            )

            # Request 1, steps 0..4 (dense)
            _reset_calls()
            publish(0, 1.0, 10)
            compiled(x0, **kw0)
            assert len(graphs) == 1
            assert list(_KV_LEN_CALLS) == [[valid_kv]] and _SPARSE_CALLS == []
            with torch._dynamo.config.patch(error_on_recompile=True):
                for step in range(1, 5):
                    publish(step, 1.0 - step / 10.0, 10)
                    xs, kws = _make_inputs(step + 10)
                    compiled(xs, **kws)
            assert len(graphs) == 1
            assert len(_KV_LEN_CALLS) == 5 and _SPARSE_CALLS == []

            # Request 1, steps 5..9 (sparse; compiles once at step 5)
            _reset_calls()
            publish(5, 0.5, 10)
            x5, kw5 = _make_inputs(50)
            compiled(x5, **kw5)
            assert len(graphs) == 2
            assert _KV_LEN_CALLS == [] and len(_SPARSE_CALLS) == 1
            assert _SPARSE_CALLS[0][1] == [valid_kv]
            assert _SPARSE_CALLS[0][2] == 2  # ceil(140 / 128) from VideoTokenLayout
            with torch._dynamo.config.patch(error_on_recompile=True):
                for step in range(6, 10):
                    publish(step, 1.0 - step / 10.0, 10)
                    xs, kws = _make_inputs(step + 50)
                    compiled(xs, **kws)
            assert len(graphs) == 2
            assert _KV_LEN_CALLS == [] and len(_SPARSE_CALLS) == 5

            # Verify graph targets contain our custom ops.
            dense_targets = {
                str(n.target) for n in graphs[0].graph.nodes if n.op == "call_function"
            }
            sparse_targets = {
                str(n.target) for n in graphs[1].graph.nodes if n.op == "call_function"
            }
            assert any("h3bstest.flash_attention_kv_len" in t for t in dense_targets)
            assert any(
                "h3bstest.diffusion_block_sparse_attention" in t for t in sparse_targets
            )

            # Request reset + Request 2 with a DIFFERENT valid_kv_length (420 vs 480)
            # at the same packed_total: zero new compilations across all 10 steps.
            publish(None, None, None)
            assert not impl._sparse_step_active
            _reset_calls()
            with torch._dynamo.config.patch(error_on_recompile=True):
                for step in range(10):
                    publish(step, 1.0 - step / 10.0, 10)
                    xs, kws = _make_inputs(step + 100, kv_len=420)
                    compiled(xs, **kws)
            assert len(graphs) == 2
            assert _KV_LEN_CALLS == [[420]] * 5
            assert [c[1] for c in _SPARSE_CALLS] == [[420]] * 5

            publish(None, None, None)
            assert not impl._sparse_step_active
    finally:
        torch._dynamo.reset()


def test_record_denoise_step_accepts_wan22_sigma_kwarg(
    monkeypatch, isolated_block_sparse_state
):
    """Step-gate wrapper accepts Wan2.2's sigma kwarg (forward_context.py:602)."""
    from vllm_omni.diffusion.data import AttentionSpec, BlockSparseSpec
    from vllm_omni.diffusion.forward_context import (
        DenoiseProgressMixin,
        ForwardContext,
        override_forward_context,
    )

    monkeypatch.setattr(patches, "apply_omni_model_specific_patches", lambda: None)
    assert (
        OmniTpuPlatform.get_diffusion_attn_backend_cls("RAINFUSION_ATTN", 128)
        == "vllm_omni_torchtpu.attention.TpuBlockSparseAttentionBackend"
    )

    class _Wan22Pipeline(DenoiseProgressMixin):
        scheduler = SimpleNamespace(
            config=SimpleNamespace(num_train_timesteps=1000),
            sigmas=torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2, 0.0]),
        )

    spec = AttentionSpec(
        backend="RAINFUSION_ATTN",
        block_sparse=BlockSparseSpec(sparsity=0.75, start_step=2, end_step=1),
    )
    impl = omni_attention.TpuBlockSparseAttentionImpl(
        2,
        128,
        128**-0.5,
        prefix="blocks.2.attn",
        backend_kwargs={**(spec.backend_kwargs() or {}), "block_size": 128},
        role="self",
    )
    pipe = _Wan22Pipeline()

    # Exact Wan2.2 call signature (pipeline_wan2_2.py@v0.34.0:737-748):
    # record_denoise_step(step_idx, t, total_steps=total_steps, sigma=...)
    ctx = ForwardContext()
    ctx.attention_sigma_schedule = ((0.0, 1.0, "default"),)
    with override_forward_context(ctx):
        pipe.record_denoise_step(0, 900.0, total_steps=5, sigma=None)
        assert not impl._sparse_step_active

        pipe.record_denoise_step(2, 500.0, total_steps=5, sigma=0.75)
        assert impl._sparse_step_active is True
        assert ctx.denoise_sigma == 0.75
        assert ctx.total_denoise_steps == 5

        pipe.record_denoise_step(4, 100.0, total_steps=5, sigma=0.1)
        assert not impl._sparse_step_active
        assert ctx.denoise_sigma == 0.1

        pipe.record_denoise_step(None, None, total_steps=None, sigma=None)
        assert not impl._sparse_step_active
        assert ctx.denoise_sigma is None


def test_rainfusion_excluded_from_tpu_flash_and_ring_predicate():
    """RAINFUSION_ATTN is excluded from #33's dense flash/ring predicate."""
    assert omni_attention.uses_tpu_flash_diffusion_backend(None) is True
    assert omni_attention.uses_tpu_flash_diffusion_backend("FLASH_ATTN") is True
    assert omni_attention.uses_tpu_flash_diffusion_backend("TPU_FLASH_ATTN") is True
    assert omni_attention.uses_tpu_flash_diffusion_backend("SDPA") is False
    assert omni_attention.uses_tpu_flash_diffusion_backend("RAINFUSION_ATTN") is False
    assert omni_attention.uses_tpu_flash_diffusion_backend("rainfusion_attn") is False

    q = torch.zeros(1, 16, 2, 16, dtype=torch.bfloat16)
    ring_runner = SimpleNamespace(
        attn_backend_pref="RAINFUSION_ATTN",
        _sp_group=SimpleNamespace(ring_world_size=2),
    )
    assert not omni_attention.can_run_tpu_ring_attention(ring_runner, q, q, q, None)


def test_block_sparse_rejects_q_prescaled_log2_key(isolated_block_sparse_state):
    """TpuBlockSparseAttentionImpl rejects Q_PRESCALED_LOG2_KEY on all steps."""
    impl = omni_attention.TpuBlockSparseAttentionImpl(
        2,
        128,
        128**-0.5,
        prefix="blocks.2.attn",
        backend_kwargs={"block_size": 128, "sparsity": 0.75},
        role="self",
    )
    q = torch.ones(1, 512, 2, 128, dtype=torch.bfloat16)
    meta_prescaled = SimpleNamespace(
        attn_mask=None,
        extra={omni_attention.Q_PRESCALED_LOG2_KEY: True},
    )
    for sparse_active in (True, False):
        impl._sparse_step_active = sparse_active
        _reset_calls()
        with pytest.raises(
            RuntimeError,
            match=(
                "Q_PRESCALED_LOG2_KEY is not supported by TpuBlockSparseAttentionImpl"
            ),
        ):
            impl.forward(q, q, q, meta_prescaled)
        assert not _SPARSE_CALLS and not _DENSE_CALLS and not _KV_LEN_CALLS

    # Falsy flag is ignored and dispatches normally.
    impl._sparse_step_active = True
    _reset_calls()
    impl.forward(
        q,
        q,
        q,
        SimpleNamespace(
            attn_mask=None,
            extra={omni_attention.Q_PRESCALED_LOG2_KEY: False},
        ),
    )
    assert len(_SPARSE_CALLS) == 1
