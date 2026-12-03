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
"""Regional DiT compile across prompt lengths on sequence-parallel ranks."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch._dynamo
import torch._dynamo.config as dynamo_config
from torch._dynamo.testing import CompileCounter

from vllm_omni_torchtpu import patches
from vllm_omni_torchtpu.platform import OmniTpuPlatform

_RUNNER = "vllm_omni.diffusion.worker.diffusion_model_runner"
_SP = 4
_HIDDEN = 8
# Ten prompt lengths, like the D4 shape probe.
_LENGTHS = tuple(range(16, 26))
# Block 0 gets the split hook's shard; blocks 1..11 get canonical tensors.
_BLOCKS = 12


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    with dynamo_config.patch(recompile_limit=8, accumulated_recompile_limit=256):
        yield
    torch._dynamo.reset()


# --------------------------------------------------------------------------
# _offset0
# --------------------------------------------------------------------------


def test_offset0_clones_rank0_chunk_view_to_canonical_strides():
    full = torch.empty(1, 8192, 3072)
    rank0 = full.chunk(4, dim=1)[0]
    # is_contiguous() ignores size-1 dims, so it cannot spot this view.
    assert rank0.is_contiguous()
    assert rank0.storage_offset() == 0
    assert rank0.stride()[0] == 25165824
    out = patches._offset0(rank0)
    assert out is not rank0
    assert out.stride() == (6291456, 3072, 1)
    assert out.storage_offset() == 0
    assert out.untyped_storage().data_ptr() != full.untyped_storage().data_ptr()


def test_offset0_clones_rank1_chunk_view_to_offset0():
    full = torch.arange(1 * 64 * 8, dtype=torch.float32).view(1, 64, 8)
    rank1 = full.chunk(4, dim=1)[1]
    assert rank1.storage_offset() == 16 * 8
    out = patches._offset0(rank1)
    assert out.storage_offset() == 0
    assert out.stride() == (16 * 8, 8, 1)
    torch.testing.assert_close(out, rank1, rtol=0, atol=0)


def test_offset0_keeps_canonical_and_empty_tensors():
    canonical = torch.empty(1, 2048, 3072)
    assert patches._offset0(canonical) is canonical
    empty = torch.empty(1, 0, 3072)
    assert patches._offset0(empty) is empty
    # numel 0 with a nonzero offset is passed through too.
    empty_view = torch.empty(1, 8, 16)[:, 8:]
    assert empty_view.numel() == 0 and empty_view.storage_offset() != 0
    assert patches._offset0(empty_view) is empty_view
    assert patches._offset0(None) is None
    assert patches._offset0(3) == 3


def test_offset0_gives_every_batch2_rank_the_same_canonical_strides():
    length = 16
    full = torch.arange(2 * _SP * length * _HIDDEN, dtype=torch.float32)
    shards = full.view(2, _SP * length, _HIDDEN).chunk(_SP, dim=1)
    # With B >= 2 rank 0 is at offset 0 but not contiguous, so a check that
    # only looks at is_contiguous() would clone ranks 1..3 and skip rank 0.
    assert shards[0].storage_offset() == 0
    assert not shards[0].is_contiguous()
    outs = [patches._offset0(shard) for shard in shards]
    assert all(out is not shard for out, shard in zip(outs, shards))
    assert {out.stride() for out in outs} == {(length * _HIDDEN, _HIDDEN, 1)}
    assert all(out.storage_offset() == 0 for out in outs)
    for out, shard in zip(outs, shards):
        torch.testing.assert_close(out, shard, rtol=0, atol=0)


# --------------------------------------------------------------------------
# Dynamo cache entries per prompt length
# --------------------------------------------------------------------------


def _offset0_by_offset_only(fn):
    # PR #29's original _offset0 (storage offset only), for contrast.
    def wrapper(**kwargs):
        kwargs = {
            k: v.clone(memory_format=torch.contiguous_format)
            if v.storage_offset() != 0
            else v
            for k, v in kwargs.items()
        }
        return fn(**kwargs)

    return wrapper


def _compiles_per_length(rank, wrap=patches._offset0_inputs):
    """New Dynamo compiles at each prompt length on one simulated SP rank.

    Every rank is a separate process, so each run starts from an empty Dynamo
    cache. Wrapping matches PR #29: the offset-0 shim sits outside the
    compiled callable, so Dynamo guards on the tensors it passes in.
    """
    torch._dynamo.reset()
    counter = CompileCounter()

    def block_forward(hidden_states, temb):
        return hidden_states * 2 + temb

    block = wrap(torch.compile(block_forward, backend=counter, dynamic=False))
    temb = torch.zeros(1, 1, _HIDDEN)
    decisions = []
    for length in _LENGTHS:
        before = counter.frame_count
        full = torch.randn(1, _SP * length, _HIDDEN)
        block(hidden_states=full.chunk(_SP, dim=1)[rank], temb=temb)
        for _ in range(_BLOCKS - 1):
            block(hidden_states=torch.randn(1, length, _HIDDEN), temb=temb)
        decisions.append(counter.frame_count - before)
    return decisions


def test_one_compile_per_prompt_length_with_raised_limit(monkeypatch):
    monkeypatch.delenv(patches.OMNI_COMPILE_RECOMPILE_LIMIT_ENV, raising=False)
    patches._raise_dynamo_recompile_limit()
    assert dynamo_config.recompile_limit == 64
    for rank in range(_SP):
        # Each length compiles exactly once and none falls back to eager.
        assert _compiles_per_length(rank) == [1] * len(_LENGTHS), rank


def test_offset_only_shim_burns_two_entries_per_length_on_rank0(monkeypatch):
    monkeypatch.delenv(patches.OMNI_COMPILE_RECOMPILE_LIMIT_ENV, raising=False)
    patches._raise_dynamo_recompile_limit()
    assert _compiles_per_length(0, _offset0_by_offset_only) == [2] * len(_LENGTHS)
    assert _compiles_per_length(1, _offset0_by_offset_only) == [1] * len(_LENGTHS)


def test_ranks_make_identical_decisions_at_default_limit():
    assert dynamo_config.recompile_limit == 8
    rank0 = _compiles_per_length(0)
    rank1 = _compiles_per_length(1)
    # Both ranks compile the first 8 lengths and fall back to eager on the
    # rest, at the same lengths.
    assert rank0 == rank1 == [1] * 8 + [0] * (len(_LENGTHS) - 8)
    # With the offset-only shim rank 0 runs out of entries first: it falls
    # back while rank 1 still compiles, so their collectives would diverge.
    old0 = _compiles_per_length(0, _offset0_by_offset_only)
    old1 = _compiles_per_length(1, _offset0_by_offset_only)
    assert [d > 0 for d in old0] != [d > 0 for d in old1]


# --------------------------------------------------------------------------
# VLLM_OMNI_COMPILE_RECOMPILE_LIMIT
# --------------------------------------------------------------------------


def test_recompile_limit_env_parsing(monkeypatch):
    env = patches.OMNI_COMPILE_RECOMPILE_LIMIT_ENV
    monkeypatch.delenv(env, raising=False)
    assert patches.omni_compile_recompile_limit() == 64
    monkeypatch.setenv(env, "")
    assert patches.omni_compile_recompile_limit() == 64
    monkeypatch.setenv(env, "128")
    assert patches.omni_compile_recompile_limit() == 128
    monkeypatch.setenv(env, "8")
    assert patches.omni_compile_recompile_limit() == 8
    warning = MagicMock()
    monkeypatch.setattr(patches.logger, "warning", warning)
    monkeypatch.setenv(env, "4")
    assert patches.omni_compile_recompile_limit() == 8
    warning.assert_called_once()
    assert env in warning.call_args.args
    monkeypatch.setenv(env, "many")
    with pytest.raises(ValueError, match=env):
        patches.omni_compile_recompile_limit()


@pytest.fixture
def runner(monkeypatch):
    module = types.ModuleType(_RUNNER)
    module.regionally_compile = MagicMock(side_effect=lambda model, **kw: model)
    monkeypatch.setitem(sys.modules, _RUNNER, module)
    monkeypatch.setattr(patches, "_register_tpu_dynamo_backend", lambda: None)
    monkeypatch.setattr(patches, "_build_dit_ops_eagerly", lambda: None)
    monkeypatch.delenv(patches.OMNI_COMPILE_SPMD_SAFE_ENV, raising=False)
    monkeypatch.delenv(patches.OMNI_COMPILE_RECOMPILE_LIMIT_ENV, raising=False)
    model = torch.nn.Linear(2, 2)
    return SimpleNamespace(
        pipeline=SimpleNamespace(transformer=model),
        od_config=SimpleNamespace(diffusion_compile_granularity="regional"),
        regionally_compile=module.regionally_compile,
    )


def test_compile_off_leaves_dynamo_config_untouched(monkeypatch, runner):
    monkeypatch.setenv(patches.OMNI_COMPILE_RECOMPILE_LIMIT_ENV, "128")
    for mode in (None, "0"):
        if mode is None:
            monkeypatch.delenv(patches.OMNI_COMPILE_ENV, raising=False)
        else:
            monkeypatch.setenv(patches.OMNI_COMPILE_ENV, mode)
        with dynamo_config.patch(recompile_limit=8, accumulated_recompile_limit=16):
            patches.tpu_compile_transformer(runner, "transformer")
            assert dynamo_config.recompile_limit == 8
            assert dynamo_config.accumulated_recompile_limit == 16
    runner.regionally_compile.assert_not_called()


@pytest.mark.parametrize("mode", ["regional", "full"])
def test_compile_on_raises_dynamo_limits(monkeypatch, runner, mode):
    monkeypatch.setenv(patches.OMNI_COMPILE_ENV, mode)
    runner.pipeline.transformer.compile = MagicMock()
    with dynamo_config.patch(recompile_limit=8, accumulated_recompile_limit=16):
        patches.tpu_compile_transformer(runner, "transformer")
        assert dynamo_config.recompile_limit == 64
        assert dynamo_config.accumulated_recompile_limit == 64
    with dynamo_config.patch(recompile_limit=8, accumulated_recompile_limit=256):
        patches.tpu_compile_transformer(runner, "transformer")
        assert dynamo_config.recompile_limit == 64
        assert dynamo_config.accumulated_recompile_limit == 256
    # Never lowers a larger limit the user set.
    with dynamo_config.patch(recompile_limit=100, accumulated_recompile_limit=256):
        patches.tpu_compile_transformer(runner, "transformer")
        assert dynamo_config.recompile_limit == 100


# --------------------------------------------------------------------------
# Regional compile without VLLM_OMNI_COMPILE_SPMD_SAFE
# --------------------------------------------------------------------------


class _PromptBlock(torch.nn.Module):
    def forward(self, hidden_states, temb):
        return hidden_states * 2 + temb


class _PromptDiT(torch.nn.Module):
    _repeated_blocks = ["_PromptBlock"]

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_PromptBlock()])


def _regional_compiles_per_length(monkeypatch, runner, rank):
    """_compiles_per_length through tpu_compile_transformer's regional path."""
    torch._dynamo.reset()
    counter = CompileCounter()

    def regionally_compile(model, **kwargs):
        # vLLM-Omni's regionally_compile with a counting backend.
        assert kwargs == {"backend": "tpu", "dynamic": False}
        for block in model.blocks:
            block.forward = torch.compile(block.forward, backend=counter, dynamic=False)
        return model

    monkeypatch.setattr(sys.modules[_RUNNER], "regionally_compile", regionally_compile)
    model = _PromptDiT()
    runner.pipeline.transformer = model
    patches.tpu_compile_transformer(runner, "transformer")
    block = model.blocks[0]
    temb = torch.zeros(1, 1, _HIDDEN)
    decisions = []
    for length in _LENGTHS:
        before = counter.frame_count
        full = torch.randn(1, _SP * length, _HIDDEN)
        block(hidden_states=full.chunk(_SP, dim=1)[rank], temb=temb)
        for _ in range(_BLOCKS - 1):
            block(hidden_states=torch.randn(1, length, _HIDDEN), temb=temb)
        decisions.append(counter.frame_count - before)
    return decisions


def test_regional_without_spmd_safe_compiles_once_per_length_on_every_rank(
    monkeypatch, runner
):
    monkeypatch.setenv(patches.OMNI_COMPILE_ENV, "regional")
    assert not patches.omni_compile_spmd_safe()
    for rank in range(_SP):
        # Rank 0's chunk view is fed canonical strides like the other ranks'.
        decisions = _regional_compiles_per_length(monkeypatch, runner, rank)
        assert decisions == [1] * len(_LENGTHS), rank


# --------------------------------------------------------------------------
# OmniTpuPlatform.supports_strided_sp_shards
# --------------------------------------------------------------------------


def test_supports_strided_sp_shards_follows_compile_mode(monkeypatch):
    monkeypatch.delenv(patches.OMNI_COMPILE_ENV, raising=False)
    assert OmniTpuPlatform.supports_strided_sp_shards() is True
    monkeypatch.setenv(patches.OMNI_COMPILE_ENV, "0")
    assert OmniTpuPlatform.supports_strided_sp_shards() is True
    for mode in ("regional", "full"):
        monkeypatch.setenv(patches.OMNI_COMPILE_ENV, mode)
        assert OmniTpuPlatform.supports_strided_sp_shards() is False
