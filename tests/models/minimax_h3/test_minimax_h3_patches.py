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
"""CPU tests for the MiniMax-H3 / vLLM-Omni TPU patches.

The pipeline under test is a stand-in module exposing the attributes the patches
replace, so these tests never import the full MiniMax-H3 pipeline. Only the
indexed-modulation reference check loads vLLM-Omni's indexed_modulation.py from
sys.path by file location (skipped if absent).
"""

import importlib
import importlib.util
import os
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from vllm_omni_torchtpu.patches import minimax_h3
from vllm_omni_torchtpu.patches.minimax_h3 import compat

_CPU = torch.device("cpu")


def _assert_same(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    assert torch.equal(actual, expected)


def _fake_video_vae_cls() -> type:
    """Fresh stand-in for vae.MiniMaxH3VideoVAE (one class per call)."""

    class MiniMaxH3VideoVAE(torch.nn.Module):
        def __init__(self, device_module):
            super().__init__()
            self.proj = torch.nn.Linear(2, 2)
            self.device_module = device_module  # vae.py:377

    return MiniMaxH3VideoVAE


def _fake_pipeline_module() -> types.ModuleType:
    module = types.ModuleType("fake_pipeline_minimax_h3")
    module.MiniMaxH3VideoVAE = _fake_video_vae_cls()
    return module


def _capture_logs(monkeypatch, mod):
    infos: list[str] = []
    warnings: list[str] = []

    def _fmt(msg, *args):
        return msg % args if args else str(msg)

    monkeypatch.setattr(
        mod.logger, "info", lambda msg, *args, **kw: infos.append(_fmt(msg, *args))
    )
    monkeypatch.setattr(
        mod.logger,
        "warning",
        lambda msg, *args, **kw: warnings.append(_fmt(msg, *args)),
    )
    return infos, warnings


# -----------------------------------------------------------------------------
# Idempotency, no-op without vLLM-Omni, and unloaded-module guards
# -----------------------------------------------------------------------------


def test_minimax_h3_patches_idempotent(monkeypatch):
    pipeline = _fake_pipeline_module()
    monkeypatch.setitem(sys.modules, compat.PIPELINE_MODULE, pipeline)
    monkeypatch.delitem(sys.modules, compat.VAE_MODULE, raising=False)
    modulation, transformer, _ = _fake_indexed_modulation(monkeypatch)
    infos, warnings = _capture_logs(monkeypatch, compat)

    def patched_state():
        return (
            pipeline.MiniMaxH3VideoVAE.__dict__["device_module"],
            *(getattr(modulation, name) for name in _INDEXED_NAMES),
            *(getattr(transformer, name) for name in _INDEXED_NAMES),
        )

    assert minimax_h3.apply_minimax_h3_patches()
    state = patched_state()
    assert isinstance(state[0], compat._VideoVAEDeviceModule)
    assert "minimax_h3 patch installed: patch_video_vae_device_module" in infos
    assert "minimax_h3 patch installed: patch_indexed_modulation" in infos
    assert warnings == []
    infos.clear()
    assert not minimax_h3.apply_minimax_h3_patches()
    assert patched_state() == state
    assert infos == []


def test_patches_noop_without_vllm_omni(monkeypatch):
    monkeypatch.setitem(sys.modules, compat.PIPELINE_MODULE, None)
    assert minimax_h3.apply_minimax_h3_patches() is False


def test_patches_skip_modules_that_are_not_loaded(monkeypatch):
    # apply_omni_model_specific_patches runs for every Omni model: MiniMax-H3
    # modules that are not already loaded must not be imported.
    h3_names = (
        compat.PIPELINE_MODULE,
        compat.VAE_MODULE,
        compat.INDEXED_MODULATION_MODULE,
        *compat.INDEXED_MODULATION_IMPORTERS,
    )
    for name in h3_names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    import_module = importlib.import_module

    def guarded_import(name, package=None):
        assert name not in h3_names, f"unexpected import of {name}"
        return import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", guarded_import)
    infos, warnings = _capture_logs(monkeypatch, compat)
    assert minimax_h3.apply_minimax_h3_patches() is False
    assert compat.patch_video_vae_device_module() is False
    assert compat.patch_indexed_modulation() is False
    assert all(name not in sys.modules for name in h3_names)
    assert infos == []
    assert warnings == []

    # A loaded indexed_modulation is patched; an importer that is not loaded
    # is skipped rather than imported.
    modulation, transformer, _ = _fake_indexed_modulation(monkeypatch)
    monkeypatch.delitem(sys.modules, transformer.__name__)
    assert compat.patch_indexed_modulation()
    assert transformer.__name__ not in sys.modules
    assert modulation.indexed_gate is not transformer.indexed_gate


# -----------------------------------------------------------------------------
# Indexed modulation PyTorch reference
# -----------------------------------------------------------------------------

_INDEXED_NAMES = tuple(name for name, _, _ in compat.INDEXED_MODULATION_FUNCTIONS)
_UPSTREAM = object()
_EPS = 1e-6


def _fake_indexed_modulation(monkeypatch):
    """Stand-ins for indexed_modulation and the transformer importing from it."""
    calls = []
    modulation = types.ModuleType(compat.INDEXED_MODULATION_MODULE)
    for name in _INDEXED_NAMES:

        def original(*args, _name=name, **kwargs):
            calls.append(_name)
            return _UPSTREAM

        original.__name__ = name
        setattr(modulation, name, original)
    transformer = types.ModuleType(compat.INDEXED_MODULATION_IMPORTERS[0])
    for name in _INDEXED_NAMES:
        setattr(transformer, name, getattr(modulation, name))
    for module in (modulation, transformer):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return modulation, transformer, calls


def _modulation_inputs(
    dtype, mod_dtype, *, rows=333, hidden=1280, mod_rows=6, device=_CPU
):
    """AdaLN inputs of one DiT block: ``rows`` packed tokens, ``mod_rows``
    (requests x modalities) modulation rows and per-token ``indices``
    (combined_indices) selecting a modulation row."""
    gen = torch.Generator().manual_seed(0)

    def randn(*shape, dt, std=1.0, mean=0.0):
        return (torch.randn(*shape, generator=gen) * std + mean).to(dt).to(device)

    return SimpleNamespace(
        x=randn(rows, hidden, dt=dtype, std=2.0),
        branch=randn(rows, hidden, dt=dtype),
        weight=randn(hidden, dt=dtype, std=0.1, mean=1.0),
        shift=randn(mod_rows, hidden, dt=mod_dtype, std=0.5),
        scale=randn(mod_rows, hidden, dt=mod_dtype, std=0.1),
        gate=randn(mod_rows, hidden, dt=mod_dtype, std=0.5),
        indices=torch.randint(0, mod_rows, (rows,), generator=gen).to(device),
    )


def _indexed_args(name, a):
    return {
        "indexed_scale_shift_": lambda: (a.x.clone(), a.shift, a.scale, a.indices),
        "indexed_gate": lambda: (a.x, a.gate, a.branch, a.indices),
        "rms_norm_indexed_scale_shift": lambda: (
            a.x,
            a.weight,
            a.shift,
            a.scale,
            a.indices,
            _EPS,
        ),
        "indexed_gate_rms_norm_scale_shift": lambda: (
            a.x,
            a.gate,
            a.branch,
            a.weight,
            a.shift,
            a.scale,
            a.indices,
            _EPS,
        ),
    }[name]()


def _as_tuple(out):
    return out if isinstance(out, tuple) else (out,)


@pytest.fixture(scope="module")
def upstream_indexed_modulation():
    """vLLM-Omni's indexed_modulation.py, loaded by path under a private name.

    Loading by path under a private name avoids registering or mutating the
    installed ``vllm_omni`` module in ``sys.modules``.
    """
    relative = os.path.join("vllm_omni", "diffusion", "layers", "indexed_modulation.py")
    for entry in sys.path:
        path = os.path.join(entry or os.getcwd(), relative)
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location(
                "_upstream_indexed_modulation", path
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    pytest.skip(f"{relative} not found on sys.path")


@pytest.mark.parametrize(
    ("dtype", "mod_dtype"),
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.float32),
    ],
)
@pytest.mark.parametrize("hidden", [1280, 5120])
def test_indexed_modulation_reference_matches_upstream_cpu(
    upstream_indexed_modulation, dtype, mod_dtype, hidden
):
    upstream = upstream_indexed_modulation
    inputs = _modulation_inputs(dtype, mod_dtype, hidden=hidden)
    for name, reference, _ in compat.INDEXED_MODULATION_FUNCTIONS:
        original = getattr(upstream, name)
        expected = _as_tuple(original(*_indexed_args(name, inputs)))
        args = _indexed_args(name, inputs)
        actual = _as_tuple(reference(*args))
        if name == "indexed_scale_shift_":
            assert actual[0] is args[0]  # in place, like upstream
        assert len(actual) == len(expected)
        for out, ref in zip(actual, expected):
            assert out.dtype == dtype
            _assert_same(out, ref)
            assert not torch.equal(out, inputs.x)


def test_indexed_modulation_dispatch(monkeypatch):
    triton_utils = pytest.importorskip("vllm.triton_utils")
    modulation, _, calls = _fake_indexed_modulation(monkeypatch)
    assert compat.patch_indexed_modulation()
    meta = _modulation_inputs(
        torch.bfloat16, torch.float32, device=torch.device("meta")
    )

    # No Triton and a non-CPU tensor: the reference runs, never upstream.
    monkeypatch.setattr(triton_utils, "HAS_TRITON", False)
    for name in _INDEXED_NAMES:
        for out in _as_tuple(getattr(modulation, name)(*_indexed_args(name, meta))):
            assert out.device.type == "meta"
            assert out.shape == meta.x.shape
            assert out.dtype == torch.bfloat16
    out = modulation.indexed_gate(
        x=meta.x, gate=meta.gate, other=meta.branch, indices=meta.indices
    )
    assert out.device.type == "meta"
    assert calls == []

    # Triton on a non-TPU device, and CPU tensors: the upstream function.
    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    assert modulation.indexed_gate(*_indexed_args("indexed_gate", meta)) is _UPSTREAM
    monkeypatch.setattr(triton_utils, "HAS_TRITON", False)
    cpu = _modulation_inputs(torch.bfloat16, torch.bfloat16, rows=4, hidden=8)
    assert modulation.indexed_gate(*_indexed_args("indexed_gate", cpu)) is _UPSTREAM
    assert calls == ["indexed_gate", "indexed_gate"]

    # TPU tensors take the reference even if vLLM found Triton.
    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    tpu = SimpleNamespace(is_cpu=False, device=SimpleNamespace(type="tpu"))
    assert not compat.upstream_handles_device(tpu)


def test_indexed_modulation_rebinds_importers(monkeypatch):
    modulation, blocks, _ = _fake_indexed_modulation(monkeypatch)
    originals = {name: getattr(modulation, name) for name in _INDEXED_NAMES}
    assert (
        "vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks"
        in compat.INDEXED_MODULATION_IMPORTERS
    )
    transformer = types.ModuleType(compat.INDEXED_MODULATION_IMPORTERS[1])
    transformer.indexed_scale_shift_ = originals["indexed_scale_shift_"]
    monkeypatch.setitem(sys.modules, transformer.__name__, transformer)
    other = types.ModuleType("vllm_omni.fake_other_importer")
    other.indexed_scale_shift_ = originals["indexed_scale_shift_"]
    other.indexed_gate = "unrelated"
    monkeypatch.setitem(sys.modules, other.__name__, other)

    assert compat.patch_indexed_modulation()
    for name, reference, _ in compat.INDEXED_MODULATION_FUNCTIONS:
        wrapper = getattr(modulation, name)
        assert wrapper is not originals[name]
        assert getattr(modulation, f"_tpu_orig_{name}") is originals[name]
        assert wrapper.__wrapped__ is originals[name]
        assert wrapper._tpu_reference is reference
        assert getattr(blocks, name) is wrapper
    assert transformer.indexed_scale_shift_ is modulation.indexed_scale_shift_
    assert other.indexed_scale_shift_ is modulation.indexed_scale_shift_
    assert other.indexed_gate == "unrelated"


def test_indexed_modulation_patch_idempotent(monkeypatch):
    modulation, transformer, _ = _fake_indexed_modulation(monkeypatch)
    infos, _ = _capture_logs(monkeypatch, compat)
    assert compat.patch_indexed_modulation()
    assert infos == ["minimax_h3 patch installed: patch_indexed_modulation"]
    modules = (modulation, transformer)
    state = [getattr(m, name) for m in modules for name in _INDEXED_NAMES]
    assert not compat.patch_indexed_modulation()
    assert state == [getattr(m, name) for m in modules for name in _INDEXED_NAMES]

    # A module that bound an original later is rebound, without re-wrapping.
    late = types.ModuleType("vllm_omni.fake_late_importer")
    late.indexed_gate = modulation._tpu_orig_indexed_gate
    monkeypatch.setitem(sys.modules, late.__name__, late)
    assert compat.patch_indexed_modulation()
    assert late.indexed_gate is modulation.indexed_gate is state[1]
    assert modulation.indexed_gate.__wrapped__ is modulation._tpu_orig_indexed_gate
    assert infos == ["minimax_h3 patch installed: patch_indexed_modulation"]


def test_indexed_modulation_noop_and_missing_attr_warning(monkeypatch):
    monkeypatch.setitem(sys.modules, compat.INDEXED_MODULATION_MODULE, None)
    assert compat.patch_indexed_modulation() is False

    partial = types.ModuleType(compat.INDEXED_MODULATION_MODULE)
    monkeypatch.setitem(sys.modules, compat.INDEXED_MODULATION_MODULE, partial)
    _, warnings = _capture_logs(monkeypatch, compat)
    assert compat.patch_indexed_modulation() is False
    assert any(
        "minimax_h3 patch skipped: patch_indexed_modulation:" in w for w in warnings
    )


# -----------------------------------------------------------------------------
# Video VAE device context
# -----------------------------------------------------------------------------


class _FakeTpuDeviceModule:
    """Stand-in for torch_tpu's TpuDeviceModule (``device`` is internal)."""

    marker = "fake-tpu-device-module"

    def __init__(self, events):
        self.events = events

    def device(self, device):
        raise AssertionError("TpuDeviceModule.device is internal to torch_tpu")

    def manual_seed(self, seed):
        self.events.append(("manual_seed", seed))


class _RecordedDeviceIndex:
    def __init__(self, idx, events):
        self.idx = idx
        self.events = events

    def __enter__(self):
        self.events.append(("enter", self.idx))

    def __exit__(self, *exc_info):
        self.events.append(("exit", self.idx))


@pytest.fixture
def device_index_recorder(monkeypatch):
    """Replace torch.accelerator.device_index (restored by monkeypatch)."""
    recorder = SimpleNamespace(events=[], contexts=[])

    def fake_device_index(idx):
        recorder.events.append(("device_index", idx))
        context = _RecordedDeviceIndex(idx, recorder.events)
        recorder.contexts.append(context)
        return context

    monkeypatch.setattr(torch.accelerator, "device_index", fake_device_index)
    return recorder


def _set_accelerator(monkeypatch, accelerator_type):
    accelerator = (
        None if accelerator_type is None else SimpleNamespace(type=accelerator_type)
    )
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: accelerator)


def _tpu_device_type() -> str:
    """Return "tpu", or "privateuseone" before torch_tpu renames PrivateUse1."""
    try:
        torch.device("tpu")
    except RuntimeError:
        return "privateuseone"
    return "tpu"


_TPU = _tpu_device_type()


def test_tpu_device_module_view_device(device_index_recorder):
    view = compat._TpuDeviceModuleView(_FakeTpuDeviceModule([]))
    devices = (torch.device(_TPU, 0), f"{_TPU}:0", 0, None, torch.device(_TPU, 3))
    returned = [view.device(device) for device in devices]
    assert device_index_recorder.events == [
        ("device_index", 0),
        ("device_index", 0),
        ("device_index", 0),
        ("device_index", None),
        ("device_index", 3),
    ]
    assert returned == device_index_recorder.contexts
    assert all(isinstance(index, int) for _, index in device_index_recorder.events[:3])


def test_tpu_device_module_view_forwards_attributes():
    events = []
    module = _FakeTpuDeviceModule(events)
    view = compat._TpuDeviceModuleView(module)
    view.manual_seed(7)
    assert events == [("manual_seed", 7)]
    assert view.manual_seed.__self__ is module
    assert view.marker == "fake-tpu-device-module"
    assert view._target is module
    with pytest.raises(AttributeError):
        _ = view.missing_attribute
    assert compat._TpuDeviceModuleView.__slots__ == ("_target",)


@pytest.mark.parametrize("accelerator_type", ["tpu", "cuda", None])
def test_video_vae_device_module_descriptor(monkeypatch, accelerator_type):
    cls = _fake_video_vae_cls()
    pipeline = types.ModuleType("fake_pipeline_minimax_h3")
    pipeline.MiniMaxH3VideoVAE = cls
    module = _FakeTpuDeviceModule([])
    # Built before the patch: through nn.Module.__setattr__ and directly.
    early = cls(module)
    early_raw = object.__new__(cls)
    early_raw.__dict__["device_module"] = module

    assert compat.patch_video_vae_device_module(pipeline)
    assert cls._tpu_orig_device_module is None
    assert isinstance(cls.device_module, compat._VideoVAEDeviceModule)
    # Built after the patch: nn.Module.__setattr__ reaches the descriptor's
    # __set__, which stores the raw module in the instance __dict__.
    late = cls(module)
    late_raw = object.__new__(cls)
    late_raw.device_module = module
    for vae in (late, late_raw):
        assert vae.__dict__["device_module"] is module

    _set_accelerator(monkeypatch, accelerator_type)
    for vae in (early, early_raw, late, late_raw):
        got = vae.device_module
        if accelerator_type == "tpu":
            assert isinstance(got, compat._TpuDeviceModuleView)
            assert got._target is module
        else:
            assert got is module

    del late.device_module
    assert "device_module" not in late.__dict__
    with pytest.raises(AttributeError):
        _ = late.device_module


def test_video_vae_keyframe_reseed_loop(monkeypatch, device_index_recorder):
    events = device_index_recorder.events
    cls = _fake_video_vae_cls()
    pipeline = types.ModuleType("fake_pipeline_minimax_h3")
    pipeline.MiniMaxH3VideoVAE = cls
    vae = cls(_FakeTpuDeviceModule(events))
    assert compat.patch_video_vae_device_module(pipeline)
    _set_accelerator(monkeypatch, "tpu")

    # vae.py:751-753 (encode_image) / :920-922 (encode_video).
    with vae.device_module.device(torch.device(_TPU, 0)):
        vae.device_module.manual_seed(42)
    assert events == [
        ("device_index", 0),
        ("enter", 0),
        ("manual_seed", 42),
        ("exit", 0),
    ]


def test_video_vae_device_module_patch_idempotent(monkeypatch):
    cls = _fake_video_vae_cls()
    original = object()
    cls.device_module = original  # e.g. a class attribute from a mixin
    pipeline = types.ModuleType("fake_pipeline_minimax_h3")
    pipeline.MiniMaxH3VideoVAE = cls
    infos, warnings = _capture_logs(monkeypatch, compat)
    assert compat.patch_video_vae_device_module(pipeline)
    assert infos == ["minimax_h3 patch installed: patch_video_vae_device_module"]
    descriptor = cls.__dict__["device_module"]
    assert cls._tpu_orig_device_module is original
    assert not compat.patch_video_vae_device_module(pipeline)
    assert cls.__dict__["device_module"] is descriptor
    assert cls._tpu_orig_device_module is original

    assert not compat.patch_video_vae_device_module(
        types.ModuleType("pipeline_without_video_vae")
    )
    assert any(
        "minimax_h3 patch skipped: patch_video_vae_device_module:" in w
        for w in warnings
    )
