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
"""CPU tests for the MiniMax-H3 Ulysses full-span embed TPU patch.

The vLLM-Omni transformer and SP parallel_state modules are stand-ins
registered in ``sys.modules`` under the upstream names. The stand-in
``MiniMaxH3DiTModel._rope_local_span`` returns a 1/U slice like upstream's
(minimax_h3_transformer.py:1471-1481 at vllm-omni 0.32.0rc1). TPU dispatch is
exercised by forcing ``parallelism._is_tpu``; everything runs on CPU.
"""

import sys
import types

import pytest
import torch

from vllm_omni_torchtpu.patches import minimax_h3
from vllm_omni_torchtpu.patches.minimax_h3 import compat, parallelism

SEQ_LEN = 2432


def _install(monkeypatch, module: types.ModuleType) -> types.ModuleType:
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def _fake_transformer_module(monkeypatch) -> types.ModuleType:
    module = types.ModuleType(parallelism.TRANSFORMER_MODULE)

    class MiniMaxH3DiTModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(2, 2)
            self.span_calls = []

        def _rope_local_span(self, seq_len: int) -> tuple[int, int]:
            self.span_calls.append(seq_len)
            world = parallelism.sequence_parallel_world_size()
            return 0, seq_len // world

    module.MiniMaxH3DiTModel = MiniMaxH3DiTModel
    return _install(monkeypatch, module)


def _set_sp_world(monkeypatch, world: int | None) -> None:
    """Install a parallel_state stand-in; ``None`` means SP not initialized."""
    module = types.ModuleType(parallelism.SP_PARALLEL_STATE_MODULE)

    def get_sequence_parallel_world_size() -> int:
        assert world is not None, "pipeline model parallel group is not initialized"
        return world

    module.get_sequence_parallel_world_size = get_sequence_parallel_world_size
    _install(monkeypatch, module)


def _force_tpu(monkeypatch, on_tpu: bool = True) -> None:
    monkeypatch.setattr(parallelism, "_is_tpu", lambda value: on_tpu)


def _capture_logs(monkeypatch):
    infos: list[str] = []
    warnings: list[str] = []

    def _fmt(msg, *args):
        return msg % args if args else str(msg)

    monkeypatch.setattr(
        parallelism.logger,
        "info",
        lambda msg, *args, **kw: infos.append(_fmt(msg, *args)),
    )
    monkeypatch.setattr(
        parallelism.logger,
        "warning",
        lambda msg, *args, **kw: warnings.append(_fmt(msg, *args)),
    )
    return infos, warnings


def test_sequence_parallel_world_size(monkeypatch):
    monkeypatch.setitem(sys.modules, parallelism.SP_PARALLEL_STATE_MODULE, None)
    assert parallelism.sequence_parallel_world_size() == 1
    _set_sp_world(monkeypatch, None)
    assert parallelism.sequence_parallel_world_size() == 1
    for world in (1, 2, 4, 8):
        _set_sp_world(monkeypatch, world)
        assert parallelism.sequence_parallel_world_size() == world


def test_patch_installs_idempotent_and_noop(monkeypatch):
    module = _fake_transformer_module(monkeypatch)
    cls = module.MiniMaxH3DiTModel
    original = cls._rope_local_span
    infos, warnings = _capture_logs(monkeypatch)
    assert parallelism.patch_ulysses_full_span_embed()
    assert infos == ["minimax_h3 patch installed: patch_ulysses_full_span_embed"]
    assert cls.__dict__["_tpu_orig_rope_local_span"] is original
    assert cls._rope_local_span.__wrapped__ is original
    patched = cls._rope_local_span
    assert not parallelism.patch_ulysses_full_span_embed()
    assert cls._rope_local_span is patched

    monkeypatch.setitem(sys.modules, parallelism.TRANSFORMER_MODULE, None)
    assert parallelism.patch_ulysses_full_span_embed() is False
    _install(monkeypatch, types.ModuleType(parallelism.TRANSFORMER_MODULE))
    assert parallelism.patch_ulysses_full_span_embed() is False
    assert any(
        "minimax_h3 patch skipped: patch_ulysses_full_span_embed:" in w
        for w in warnings
    )


def test_subclass_of_patched_class_is_patched_once(monkeypatch):
    module = _fake_transformer_module(monkeypatch)
    assert parallelism.patch_ulysses_full_span_embed()
    patched = module.MiniMaxH3DiTModel._rope_local_span

    class Sub(module.MiniMaxH3DiTModel):
        pass

    module.MiniMaxH3DiTModel = Sub
    # The marker is looked up in the class __dict__, not inherited.
    assert parallelism.patch_ulysses_full_span_embed()
    assert Sub.__dict__["_tpu_orig_rope_local_span"] is patched


@pytest.mark.parametrize("on_tpu", [True, False])
def test_sp_world_one_calls_upstream(monkeypatch, on_tpu):
    module = _fake_transformer_module(monkeypatch)
    assert parallelism.patch_ulysses_full_span_embed()
    _force_tpu(monkeypatch, on_tpu)
    model = module.MiniMaxH3DiTModel()
    for world in (None, 1):
        _set_sp_world(monkeypatch, world)
        want = model._tpu_orig_rope_local_span(SEQ_LEN)
        assert model._rope_local_span(SEQ_LEN) == want == (0, SEQ_LEN)
    monkeypatch.setitem(sys.modules, parallelism.SP_PARALLEL_STATE_MODULE, None)
    assert model._rope_local_span(SEQ_LEN) == (0, SEQ_LEN)
    assert model.span_calls == [SEQ_LEN] * 5


@pytest.mark.parametrize("world", [2, 4, 8])
def test_cpu_keeps_upstream_local_span(monkeypatch, world):
    module = _fake_transformer_module(monkeypatch)
    assert parallelism.patch_ulysses_full_span_embed()
    _force_tpu(monkeypatch, False)
    _set_sp_world(monkeypatch, world)
    model = module.MiniMaxH3DiTModel()
    assert model._rope_local_span(SEQ_LEN) == (0, SEQ_LEN // world)
    assert model.span_calls == [SEQ_LEN]


@pytest.mark.parametrize("world", [2, 4, 8])
def test_tpu_sp_returns_full_span(monkeypatch, world):
    module = _fake_transformer_module(monkeypatch)
    assert parallelism.patch_ulysses_full_span_embed()
    _force_tpu(monkeypatch)
    _set_sp_world(monkeypatch, world)
    model = module.MiniMaxH3DiTModel()
    assert model._rope_local_span(SEQ_LEN) == (0, SEQ_LEN)
    assert model.span_calls == []


def test_tpu_dispatch_reads_model_parameters(monkeypatch):
    module = _fake_transformer_module(monkeypatch)
    assert parallelism.patch_ulysses_full_span_embed()
    _set_sp_world(monkeypatch, 4)
    seen = []

    def is_tpu(value):
        seen.append(value)
        return False

    monkeypatch.setattr(parallelism, "_is_tpu", is_tpu)
    model = module.MiniMaxH3DiTModel()
    model._rope_local_span(SEQ_LEN)
    assert len(seen) == 1 and seen[0] is next(model.parameters())


def test_apply_installs_full_span_patch(monkeypatch):
    pipeline = types.ModuleType(compat.PIPELINE_MODULE)
    pipeline.dist = torch.distributed

    def _broadcast_tensor(tensor, *, dtype, device):
        raise AssertionError("unpatched _broadcast_tensor")

    class MiniMaxH3Pipeline:
        def _encoder_group_broadcast_tensor(self, tensor, *, dtype, device):
            raise AssertionError("unpatched")

        def _distribute_encode_inputs(self, ids, vision_kwargs):
            raise AssertionError("unpatched")

    pipeline._broadcast_tensor = _broadcast_tensor
    pipeline.MiniMaxH3Pipeline = MiniMaxH3Pipeline
    _install(monkeypatch, pipeline)
    monkeypatch.setitem(sys.modules, compat.INDEXED_MODULATION_MODULE, None)
    module = _fake_transformer_module(monkeypatch)
    original = module.MiniMaxH3DiTModel._rope_local_span
    assert minimax_h3.apply_minimax_h3_patches()
    assert module.MiniMaxH3DiTModel._tpu_orig_rope_local_span is original
    assert not minimax_h3.apply_minimax_h3_patches()
