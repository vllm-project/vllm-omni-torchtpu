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
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.distributed.sp_plan import (
    SequenceParallelInput,
    SequenceParallelPartialInput,
)
from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

from vllm_omni_torchtpu import patches

_RUNNER = "vllm_omni.diffusion.worker.diffusion_model_runner"
_SP = 4
_HIDDEN = 8
# Ten prompt lengths, like the D4 shape probe.
_LENGTHS = tuple(range(16, 26))
# Block 0 gets the split hook's shard; blocks 1..11 get canonical tensors.
_BLOCKS = 12
_HIDDEN_STATES = SequenceParallelInput(split_dim=1, expected_dims=3)


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    with dynamo_config.patch(recompile_limit=8, accumulated_recompile_limit=256):
        yield
    torch._dynamo.reset()


@pytest.fixture(autouse=True)
def _restore_split_hook(monkeypatch):
    # Start each test from upstream's split hook, even if another test module
    # installed _patch_sp_split_clone_shard, and undo it after the test.
    hook_cls = sp_hooks.SequenceParallelSplitHook
    orig = hook_cls._prepare_sp_input
    while getattr(orig, patches._SP_SPLIT_CLONE_PATCHED, False):
        orig = orig.__wrapped__
    monkeypatch.setattr(hook_cls, "_prepare_sp_input", orig)


def _split(monkeypatch, rank):
    """The real split hook's _prepare_sp_input as seen by one SP rank."""
    monkeypatch.setattr(
        sp_hooks,
        "sp_shard",
        lambda x, dim, validate=True: x.chunk(_SP, dim=dim)[rank],
    )
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: _SP)
    monkeypatch.setattr(
        "vllm_omni.diffusion.forward_context.get_ulysses_mode",
        lambda default=None: "strict",
    )
    hook = object.__new__(sp_hooks.SequenceParallelSplitHook)
    hook.config = SimpleNamespace(sequence_parallel_size=_SP, ulysses_degree=_SP)

    def split(full, spec=_HIDDEN_STATES):
        return hook._prepare_sp_input(full, spec)

    return split


def _is_canonical(x):
    expected = 1
    for size, stride in zip(reversed(x.shape), reversed(x.stride())):
        if stride != expected:
            return False
        expected *= size
    return x.storage_offset() == 0


# --------------------------------------------------------------------------
# Split hook
# --------------------------------------------------------------------------


@pytest.mark.parametrize("rank", range(_SP))
def test_unpatched_split_hands_out_chunk_views(monkeypatch, rank):
    full = torch.empty(1, _SP * 16, _HIDDEN)
    shard = _split(monkeypatch, rank)(full)
    assert shard.untyped_storage().data_ptr() == full.untyped_storage().data_ptr()
    # Every rank keeps the full tensor's batch stride; ranks 1..3 also start
    # at a nonzero storage offset. is_contiguous() misses rank 0's case.
    assert shard.stride()[0] == full.stride()[0]
    assert shard.storage_offset() == rank * 16 * _HIDDEN
    assert not _is_canonical(shard)


@pytest.mark.parametrize("rank", range(_SP))
@pytest.mark.parametrize("batch", [1, 2])
def test_patched_split_clones_each_shard_to_canonical_strides(monkeypatch, rank, batch):
    patches._patch_sp_split_clone_shard()
    full = torch.arange(batch * _SP * 16 * _HIDDEN, dtype=torch.float32).view(
        batch, _SP * 16, _HIDDEN
    )
    shard = _split(monkeypatch, rank)(full)
    assert _is_canonical(shard)
    assert shard.stride() == (16 * _HIDDEN, _HIDDEN, 1)
    assert shard.untyped_storage().data_ptr() != full.untyped_storage().data_ptr()
    torch.testing.assert_close(shard, full.chunk(_SP, dim=1)[rank], rtol=0, atol=0)


def test_patched_split_covers_output_splits_and_keeps_specs(monkeypatch):
    patches._patch_sp_split_clone_shard()
    split = _split(monkeypatch, 1)
    # RoPE tables are split on the module output through the same method.
    rope_spec = SequenceParallelInput(split_dim=0, expected_dims=2, split_output=True)
    assert _is_canonical(split(torch.randn(_SP * 16, _HIDDEN), rope_spec))
    # The plan's own (frozen) spec is not modified.
    assert rope_spec.clone_shard is False
    # Specs that already clone are passed through as is.
    cloning_spec = SequenceParallelInput(split_dim=1, expected_dims=3, clone_shard=True)
    assert _is_canonical(split(torch.randn(1, _SP * 16, _HIDDEN), cloning_spec))


def test_patched_split_leaves_partial_inputs_alone(monkeypatch):
    # Partial splits concatenate text and image parts, so the result is fresh.
    hook_cls = sp_hooks.SequenceParallelSplitHook
    seen = []

    def fake_prepare(self, x, sp_input, *args, **kwargs):
        seen.append(sp_input)
        return x

    monkeypatch.setattr(hook_cls, "_prepare_sp_input", fake_prepare)
    patches._patch_sp_split_clone_shard()
    spec = SequenceParallelPartialInput(split_dim=1, text_len_source=4)
    x = torch.randn(1, 8, _HIDDEN)
    assert object.__new__(hook_cls)._prepare_sp_input(x, spec) is x
    assert seen == [spec]


def test_patch_is_idempotent():
    patches._patch_sp_split_clone_shard()
    once = sp_hooks.SequenceParallelSplitHook._prepare_sp_input
    patches._patch_sp_split_clone_shard()
    assert sp_hooks.SequenceParallelSplitHook._prepare_sp_input is once


# --------------------------------------------------------------------------
# Dynamo cache entries per prompt length
# --------------------------------------------------------------------------


def _offset_only_copy(x):
    # PR #29's original block shim (copies by storage offset only), for contrast.
    return x.clone(memory_format=torch.contiguous_format) if x.storage_offset() else x


def _compiles_per_length(block_input):
    """New Dynamo compiles at each prompt length on one simulated SP rank.

    ``block_input(full)`` is what block 0 receives for the full hidden states;
    blocks 1..11 get fresh canonical tensors. Every rank is a separate
    process, so each run starts from an empty Dynamo cache.
    """
    torch._dynamo.reset()
    counter = CompileCounter()

    def block_forward(hidden_states, temb):
        return hidden_states * 2 + temb

    block = torch.compile(block_forward, backend=counter, dynamic=False)
    temb = torch.zeros(1, 1, _HIDDEN)
    decisions = []
    for length in _LENGTHS:
        before = counter.frame_count
        full = torch.randn(1, _SP * length, _HIDDEN)
        block(hidden_states=block_input(full), temb=temb)
        for _ in range(_BLOCKS - 1):
            block(hidden_states=torch.randn(1, length, _HIDDEN), temb=temb)
        decisions.append(counter.frame_count - before)
    return decisions


def test_one_compile_per_prompt_length_with_raised_limit(monkeypatch):
    patches._raise_dynamo_recompile_limit()
    assert dynamo_config.recompile_limit == patches._DIT_RECOMPILE_LIMIT
    patches._patch_sp_split_clone_shard()
    for rank in range(_SP):
        # Each length compiles exactly once and none falls back to eager.
        split = _split(monkeypatch, rank)
        assert _compiles_per_length(split) == [1] * len(_LENGTHS), rank


def test_offset_only_copy_burns_two_entries_per_length_on_rank0(monkeypatch):
    patches._raise_dynamo_recompile_limit()
    rank0 = _split(monkeypatch, 0)
    decisions0 = _compiles_per_length(lambda full: _offset_only_copy(rank0(full)))
    assert decisions0 == [2] * len(_LENGTHS)
    rank1 = _split(monkeypatch, 1)
    decisions1 = _compiles_per_length(lambda full: _offset_only_copy(rank1(full)))
    assert decisions1 == [1] * len(_LENGTHS)


def test_ranks_make_identical_decisions_at_default_limit(monkeypatch):
    assert dynamo_config.recompile_limit == 8
    patches._patch_sp_split_clone_shard()
    rank0 = _compiles_per_length(_split(monkeypatch, 0))
    rank1 = _compiles_per_length(_split(monkeypatch, 1))
    # Canonical shards alone keep the ranks in step: both compile the first 8
    # lengths and fall back to eager on the rest, at the same lengths.
    assert rank0 == rank1 == [1] * 8 + [0] * (len(_LENGTHS) - 8)


def test_ranks_diverge_at_default_limit_with_offset_only_copy(monkeypatch):
    # Without the split-site clone, rank 0 runs out of entries first: it falls
    # back while rank 1 still compiles, so their collectives would diverge.
    rank0 = _split(monkeypatch, 0)
    old0 = _compiles_per_length(lambda full: _offset_only_copy(rank0(full)))
    rank1 = _split(monkeypatch, 1)
    old1 = _compiles_per_length(lambda full: _offset_only_copy(rank1(full)))
    assert [d > 0 for d in old0] != [d > 0 for d in old1]


# --------------------------------------------------------------------------
# tpu_compile_transformer
# --------------------------------------------------------------------------


@pytest.fixture
def runner(monkeypatch):
    module = types.ModuleType(_RUNNER)
    module.regionally_compile = MagicMock(side_effect=lambda model, **kw: model)
    monkeypatch.setitem(sys.modules, _RUNNER, module)
    monkeypatch.setattr(patches, "_register_tpu_dynamo_backend", lambda: None)
    monkeypatch.setattr(patches, "_build_dit_ops_eagerly", lambda: None)
    monkeypatch.delenv(patches.OMNI_COMPILE_SPMD_SAFE_ENV, raising=False)
    model = torch.nn.Linear(2, 2)
    return SimpleNamespace(
        pipeline=SimpleNamespace(transformer=model),
        od_config=SimpleNamespace(diffusion_compile_granularity="regional"),
        regionally_compile=module.regionally_compile,
    )


def _split_hook_patched():
    return getattr(
        sp_hooks.SequenceParallelSplitHook._prepare_sp_input,
        patches._SP_SPLIT_CLONE_PATCHED,
        False,
    )


def test_compile_off_leaves_dynamo_config_and_split_hook_untouched(monkeypatch, runner):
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
    assert not _split_hook_patched()


@pytest.mark.parametrize("mode", ["regional", "full"])
def test_compile_on_raises_dynamo_limits(monkeypatch, runner, mode):
    limit = patches._DIT_RECOMPILE_LIMIT
    monkeypatch.setenv(patches.OMNI_COMPILE_ENV, mode)
    runner.pipeline.transformer.compile = MagicMock()
    with dynamo_config.patch(recompile_limit=8, accumulated_recompile_limit=16):
        patches.tpu_compile_transformer(runner, "transformer")
        assert dynamo_config.recompile_limit == limit
        assert dynamo_config.accumulated_recompile_limit == limit
    with dynamo_config.patch(recompile_limit=8, accumulated_recompile_limit=256):
        patches.tpu_compile_transformer(runner, "transformer")
        assert dynamo_config.recompile_limit == limit
        assert dynamo_config.accumulated_recompile_limit == 256
    # Never lowers a larger limit the user set.
    with dynamo_config.patch(recompile_limit=100, accumulated_recompile_limit=256):
        patches.tpu_compile_transformer(runner, "transformer")
        assert dynamo_config.recompile_limit == 100
    # Only regional compile clones at the split hook.
    assert _split_hook_patched() is (mode == "regional")


class _PromptBlock(torch.nn.Module):
    def forward(self, hidden_states, temb):
        return hidden_states * 2 + temb


class _PromptDiT(torch.nn.Module):
    _repeated_blocks = ["_PromptBlock"]

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_PromptBlock()])


def test_regional_compile_keeps_every_rank_at_one_compile_per_length(
    monkeypatch, runner
):
    monkeypatch.setenv(patches.OMNI_COMPILE_ENV, "regional")
    assert not patches.omni_compile_spmd_safe()
    for rank in range(_SP):
        torch._dynamo.reset()
        counter = CompileCounter()

        def regionally_compile(model, counter=counter, **kwargs):
            # vLLM-Omni's regionally_compile with a counting backend.
            assert kwargs == {"backend": "tpu", "dynamic": False}
            for block in model.blocks:
                block.forward = torch.compile(
                    block.forward, backend=counter, dynamic=False
                )
            return model

        monkeypatch.setattr(
            sys.modules[_RUNNER], "regionally_compile", regionally_compile
        )
        model = _PromptDiT()
        runner.pipeline.transformer = model
        patches.tpu_compile_transformer(runner, "transformer")
        assert _split_hook_patched()
        block = model.blocks[0]
        split = _split(monkeypatch, rank)
        temb = torch.zeros(1, 1, _HIDDEN)
        decisions = []
        for length in _LENGTHS:
            before = counter.frame_count
            full = torch.randn(1, _SP * length, _HIDDEN)
            block(hidden_states=split(full), temb=temb)
            for _ in range(_BLOCKS - 1):
                block(hidden_states=torch.randn(1, length, _HIDDEN), temb=temb)
            decisions.append(counter.frame_count - before)
        assert decisions == [1] * len(_LENGTHS), rank
