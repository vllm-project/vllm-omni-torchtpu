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
"""CPU tests for the sync-free MiniMax-H3 denoise loop TPU patches.

vLLM-Omni's own sampler.py, denoise_loop.py, latent_mask.py, sampling.py and
scheduling_minimax_h3_euler_ancestral.py are imported from sys.path under
their real module names (skipped if absent), with small stand-ins for the
rest of vllm_omni. TPU dispatch is exercised by forcing ``denoise._is_tpu``;
the math stays on CPU, where ``_flush_stream`` is a no-op.
"""

import functools
import importlib
import importlib.util
import os
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode

from vllm_omni_torchtpu.patches.minimax_h3 import denoise

_PKG = "vllm_omni.diffusion.models.minimax_h3"
_SUBMODULES = (
    "scheduling_minimax_h3_euler_ancestral",
    "sampling",
    "latent_mask",
    "denoise_loop",
)
_CPU = torch.device("cpu")
_STEPS = 8


class _Record:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def upstream_root() -> str | None:
    relative = os.path.join(
        "vllm_omni", "diffusion", "models", "minimax_h3", "denoise_loop.py"
    )
    for entry in sys.path:
        base = entry or os.getcwd()
        if os.path.isfile(os.path.join(base, relative)):
            return base
    return None


def _load_module_from_path(name: str, path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_upstream_minimax_h3(root: str, setitem) -> SimpleNamespace:
    """Import upstream's v0.34 sampler + denoise loop files with small stand-ins."""
    progress: list[tuple[str, object]] = []
    cancellation_calls: list[bool] = []
    directory = os.path.join(root, "vllm_omni", "diffusion", "models", "minimax_h3")
    sampler_path = os.path.join(root, "vllm_omni", "diffusion", "sampler.py")

    abstract = types.ModuleType("vllm_omni.diffusion.attention.backends.abstract")
    abstract.VideoTokenLayout = _Record
    abstract.VideoTokenSpan = _Record
    cancellation = types.ModuleType("vllm_omni.diffusion.cancellation")
    cancellation.check_request_cancellation = (
        lambda *, synchronize=False: cancellation_calls.append(bool(synchronize))
    )
    forward_context = types.ModuleType("vllm_omni.diffusion.forward_context")
    for name in ("step_idx", "sigma", "timestep", "total_steps"):
        setattr(
            forward_context,
            f"set_forward_context_denoise_{name}",
            lambda value, name=name: progress.append((name, value)),
        )
    forward_context.is_forward_context_available = lambda: False
    forward_context.get_forward_context = lambda: None
    platforms = types.ModuleType("vllm_omni.platforms")
    platforms.current_omni_platform = SimpleNamespace(is_npu=lambda: False)
    batched_packing = types.ModuleType(f"{_PKG}.batched_packing")
    batched_packing.minimax_h3_batched_forward_kwargs = lambda **kw: kw
    package = types.ModuleType(_PKG)
    package.__path__ = [directory]
    for module in (
        abstract,
        cancellation,
        forward_context,
        platforms,
        batched_packing,
        package,
    ):
        setitem(module.__name__, module)

    sampler_mod = _load_module_from_path(denoise.SAMPLER_MODULE, sampler_path)
    setitem(denoise.SAMPLER_MODULE, sampler_mod)
    loop = importlib.import_module(f"{_PKG}.denoise_loop")
    return SimpleNamespace(
        loop=loop,
        sampler=sampler_mod,
        scheduling=sys.modules[f"{_PKG}.scheduling_minimax_h3_euler_ancestral"],
        sampling=sys.modules[f"{_PKG}.sampling"],
        progress=progress,
        cancellation_calls=cancellation_calls,
    )


@pytest.fixture
def upstream(monkeypatch):
    root = upstream_root()
    if root is None:
        pytest.skip("vllm_omni/diffusion/models/minimax_h3 not found on sys.path")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setitem(sys.modules, denoise.SAMPLER_MODULE, None)
    monkeypatch.delitem(sys.modules, denoise.SAMPLER_MODULE)
    for name in (*_SUBMODULES, "batched_packing"):
        monkeypatch.setitem(sys.modules, f"{_PKG}.{name}", None)
        monkeypatch.delitem(sys.modules, f"{_PKG}.{name}")
    return load_upstream_minimax_h3(
        root, lambda name, module: monkeypatch.setitem(sys.modules, name, module)
    )


# Packed layouts: video update mask, audio update mask, locked audio rows,
# audio rows packed ahead of the video rows (ref2va).
_LAYOUTS = {
    "t2va": ([True] * 12, [True] * 6, False, False),
    "fl2va-first": ([False] * 4 + [True] * 12, [True] * 6, False, False),
    "fl2va-last": ([True] * 12 + [False] * 4, [True] * 6, False, False),
    "fl2va-first-last": (
        [False] * 4 + [True] * 12 + [False] * 4,
        [True] * 6,
        False,
        False,
    ),
    "ref2va-image": ([False] * 4 + [True] * 12, [True] * 6, False, True),
    "ref2va-audio": ([True] * 12, [False] * 4 + [True] * 6, False, True),
    "ref2va-mixed": ([False] * 4 + [True] * 12, [False] * 4 + [True] * 6, False, True),
    "t2va-locked-audio": ([True] * 12, [True] * 6, True, False),
}


def _branch(upstream, layout: str):
    video_update, audio_update, locked, audio_first = _LAYOUTS[layout]
    generator = torch.Generator().manual_seed(0)
    text_len, pad = 5, 3
    n_img, n_audio = len(video_update), len(audio_update)
    first, second = (n_audio, n_img) if audio_first else (n_img, n_audio)
    first_pos = torch.arange(text_len, text_len + first)
    second_pos = torch.arange(text_len + first, text_len + first + second)
    img_pos, audio_pos = (
        (second_pos, first_pos) if audio_first else (first_pos, second_pos)
    )
    used = text_len + n_img + n_audio
    seq_len = used + pad
    packed = {
        "seq_len": seq_len,
        "img_pos": img_pos,
        "audio_pos": audio_pos,
        "text_pos": torch.arange(text_len),
        "update_mask": torch.tensor(video_update),
        "audio_update_mask": torch.tensor(audio_update),
        "cu_seqlens": torch.tensor([0, used], dtype=torch.int32),
        "img_position_ids": torch.zeros(seq_len, 3, dtype=torch.long),
        "video_row_start": int(img_pos[0]),
        "latent_grid": torch.tensor([1, 2, 2]),
    }
    branch = upstream.loop.MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.randn(text_len, 8, generator=generator),
        token_tags=torch.zeros(seq_len, dtype=torch.long),
        device=_CPU,
    )
    if locked:
        branch.locked_audio_rows = torch.randn(
            int(branch.audio_update_mask.sum()), 32, generator=generator
        )
    return branch


def _loop_inputs(branch) -> dict:
    generator = torch.Generator().manual_seed(1)
    n_cond = int((~branch.update_mask).sum())
    n_audio_ref = int((~branch.audio_update_mask).sum())
    return {
        "initial_video_rows": torch.randn(
            branch.img_pos.shape[0], 96, generator=generator
        ),
        "initial_audio_rows": torch.randn(
            branch.audio_pos.shape[0], 32, generator=generator
        ),
        "keyframe_cond_rows": (
            torch.randn(n_cond, 96, generator=generator) if n_cond else None
        ),
        "audio_ref_rows": (
            torch.randn(n_audio_ref, 32, generator=generator) if n_audio_ref else None
        ),
    }


def _schedule(shift: float) -> list[float]:
    return [
        0.0
        if i == _STEPS
        else shift * (1 - i / _STEPS) / (1 + (shift - 1) * (1 - i / _STEPS))
        for i in range(_STEPS + 1)
    ]


_VIDEO_SIGMAS = _schedule(3.0)
_AUDIO_SIGMAS = _schedule(2.0)


def _step_kwargs(step: int) -> dict:
    t_video = 1.0 - _VIDEO_SIGMAS[step]
    t_audio = 1.0 - _AUDIO_SIGMAS[step]
    return {
        "t_video": t_video,
        "t_audio": t_audio,
        "imgvid_cond_timestep": max(t_video, 0.999),
        "audio_ref_cond_timestep": max(t_audio, 1.0),
    }


class _VelocityModel:
    """Deterministic toy DiT: reads every packed input and timestep row."""

    def __init__(self, branch, nan_step: int | None = None):
        self.img_pos = branch.img_pos
        self.audio_pos = branch.audio_pos
        self.nan_step = nan_step
        self.rope_calls = 0
        self.inputs: list[tuple[torch.Tensor, ...]] = []

    def prepare_rope_table(self, img_position_ids, *, seq_len):
        self.rope_calls += 1
        return torch.ones(seq_len, 4, dtype=torch.bfloat16)

    def __call__(self, **kwargs):
        step = len(self.inputs)
        x = kwargs["x"]
        audio_x = kwargs["audio_x"]
        unique_t = kwargs["unique_timesteps"]
        inverse = kwargs["inverse_indices"]
        self.inputs.append(
            (x.clone(), audio_x.clone(), unique_t.clone(), inverse.clone())
        )
        row_t = unique_t.index_select(0, inverse)
        v_video = -0.25 * x[0].index_select(0, self.img_pos) + 0.1 * row_t.index_select(
            0, self.img_pos
        ).unsqueeze(-1)
        v_audio = -0.2 * audio_x[0].index_select(
            0, self.audio_pos
        ) + 0.05 * row_t.index_select(0, self.audio_pos).unsqueeze(-1)
        if step == self.nan_step:
            v_video[v_video.shape[0] // 2, 0] = float("nan")
        return v_video.to(torch.bfloat16), v_audio.to(torch.bfloat16)


def _denoise(upstream, branch, model, sampler: str = "euler", **extra):
    """Run upstream's loop on ``branch`` with the shared schedules."""
    return upstream.loop.minimax_h3_denoise_loop(
        model=model,
        positive=branch,
        **_loop_inputs(branch),
        sigmas_video=_VIDEO_SIGMAS,
        sigmas_audio=_AUDIO_SIGMAS,
        device=_CPU,
        sampler=sampler,
        **extra,
    )


def _run(upstream, layout: str, sampler: str = "euler", nan_step=None):
    branch = _branch(upstream, layout)
    model = _VelocityModel(branch, nan_step=nan_step)
    steps = []
    rows = _denoise(
        upstream,
        branch,
        model,
        sampler,
        update_progress=lambda step, video, audio: steps.append(step),
    )
    return rows, model, branch, steps


def _patch_tpu(monkeypatch) -> list:
    """Install the loop patches, force TPU dispatch, count stream flushes."""
    assert denoise.patch_denoise_branch_timestep_rows()
    assert denoise.patch_scheduler_finite_checks()
    assert denoise.patch_denoise_loop_rope_table()
    monkeypatch.setattr(denoise, "_is_tpu", lambda value: True)
    flushes = []
    monkeypatch.setattr(denoise, "_flush_stream", flushes.append)
    return flushes


def _capture_logs(monkeypatch):
    infos: list[str] = []
    warnings: list[str] = []

    def _fmt(msg, *args):
        return msg % args if args else str(msg)

    monkeypatch.setattr(
        denoise.logger,
        "info",
        lambda msg, *args, **kw: infos.append(_fmt(msg, *args)),
    )
    monkeypatch.setattr(
        denoise.logger,
        "warning",
        lambda msg, *args, **kw: warnings.append(_fmt(msg, *args)),
    )
    return infos, warnings


class _SyncSpy(TorchFunctionMode):
    """Record host-syncing torch ops while active."""

    def __init__(self) -> None:
        super().__init__()
        self.active = False
        self.item_calls = 0
        self.count_nonzero_calls = 0
        self.bool_mask_index_calls = 0
        self.unique_calls = 0

    @staticmethod
    def _has_bool_tensor(obj) -> bool:
        if isinstance(obj, torch.Tensor):
            return obj.dtype == torch.bool
        if isinstance(obj, (tuple, list)):
            return any(_SyncSpy._has_bool_tensor(item) for item in obj)
        return False

    def __torch_function__(self, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.active:
            if func is torch.Tensor.item:
                self.item_calls += 1
            elif func in (torch.count_nonzero, torch.Tensor.count_nonzero):
                self.count_nonzero_calls += 1
            elif func in (torch.Tensor.__getitem__, torch.Tensor.__setitem__):
                if len(args) >= 2 and self._has_bool_tensor(args[1]):
                    self.bool_mask_index_calls += 1
            elif (
                func is torch.unique
                and args
                and isinstance(args[0], torch.Tensor)
                and args[0].is_floating_point()
                and args[0].numel() > 5
            ):
                self.unique_calls += 1
        return func(*args, **kwargs)


# -----------------------------------------------------------------------------
# API / signature contract match checks
# -----------------------------------------------------------------------------


def test_upstream_api_contracts_match_v034(upstream, monkeypatch):
    branch_cls = upstream.loop.MiniMaxH3DenoiseBranch
    assert (
        denoise._host_timestep_table_contract(branch_cls, branch_cls.forward_kwargs)
        is None
    )
    assert (
        denoise._sync_free_denoise_loop_contract(
            upstream.loop, upstream.loop.minimax_h3_denoise_loop
        )
        is None
    )
    infos, warnings = _capture_logs(monkeypatch)
    assert denoise.patch_denoise_branch_timestep_rows()
    assert denoise.patch_scheduler_finite_checks()
    assert denoise.patch_denoise_loop_rope_table()
    assert warnings == []
    assert infos == [
        "minimax_h3 patch installed: patch_denoise_branch_timestep_rows",
        "minimax_h3 patch installed: host_timestep_table",
        "minimax_h3 patch installed: patch_scheduler_finite_checks",
        "minimax_h3 patch installed: patch_denoise_loop_rope_table",
        "minimax_h3 patch installed: minimax_h3_denoise_loop_tpu",
    ]


# -----------------------------------------------------------------------------
# Host-built timestep table
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_host_timestep_table_matches_torch_unique(upstream, monkeypatch, layout):
    cls = upstream.loop.MiniMaxH3DenoiseBranch
    original = cls.forward_kwargs
    flushes = _patch_tpu(monkeypatch)
    rows = denoise.H3_UNIQUE_TIMESTEP_ROWS
    branch = _branch(upstream, layout)
    generator = torch.Generator().manual_seed(3)
    for step in range(_STEPS):
        kwargs = {
            "video_rows": torch.randn(branch.img_pos.shape[0], 96, generator=generator),
            "audio_rows": torch.randn(
                branch.audio_pos.shape[0], 32, generator=generator
            ),
            **_step_kwargs(step),
        }
        expected = original(branch, **kwargs)
        actual = branch.forward_kwargs(**kwargs)
        assert set(actual) == set(expected)
        assert torch.equal(actual["x"], expected["x"])
        assert torch.equal(actual["audio_x"], expected["audio_x"])
        assert actual["unique_timesteps"].shape == (rows,)
        assert torch.equal(
            actual["unique_timesteps"].index_select(0, actual["inverse_indices"]),
            expected["unique_timesteps"].index_select(0, expected["inverse_indices"]),
        )
        assert torch.equal(actual["inverse_indices"], expected["inverse_indices"])
    assert len(flushes) == _STEPS
    assert set(flushes) == {_CPU}


def test_host_timestep_table_skips_latent_edits(upstream, monkeypatch):
    _patch_tpu(monkeypatch)
    branch = _branch(upstream, "fl2va-first")
    edit = torch.linspace(0.05, 0.95, int(branch.update_mask.sum()))
    out = branch.forward_kwargs(
        video_rows=torch.zeros(branch.img_pos.shape[0], 96),
        audio_rows=torch.zeros(branch.audio_pos.shape[0], 32),
        **_step_kwargs(2),
        video_target_timesteps=edit,
    )
    assert "_tpu_timestep_plan" not in branch.__dict__
    assert out["unique_timesteps"].shape[0] > denoise.H3_UNIQUE_TIMESTEP_ROWS


def test_host_table_cutoff_between_measured_shapes():
    assert 33_540 < denoise._HOST_TABLE_MAX_SEQ_LEN < 37_800


@pytest.mark.parametrize(("offset", "host"), [(-1, True), (0, False)])
def test_host_timestep_table_only_below_cutoff(upstream, monkeypatch, offset, host):
    _patch_tpu(monkeypatch)
    branch = _branch(upstream, "fl2va-first")
    monkeypatch.setattr(denoise, "_HOST_TABLE_MAX_SEQ_LEN", branch.seq_len - offset)
    cls = upstream.loop.MiniMaxH3DenoiseBranch
    orig_calls = []
    orig = cls._tpu_orig_forward_kwargs

    @functools.wraps(orig)
    def spy(self, *args, **kwargs):
        orig_calls.append(self.seq_len)
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(cls, "_tpu_orig_forward_kwargs", spy)
    monkeypatch.setattr(cls, "forward_kwargs", spy)
    assert denoise.patch_denoise_branch_timestep_rows() is False
    del cls._tpu_orig_forward_kwargs
    assert denoise.patch_denoise_branch_timestep_rows() is True
    out = branch.forward_kwargs(
        video_rows=torch.zeros(branch.img_pos.shape[0], 96),
        audio_rows=torch.zeros(branch.audio_pos.shape[0], 32),
        **_step_kwargs(2),
    )
    assert ("_tpu_timestep_plan" in branch.__dict__) is host
    assert bool(orig_calls) is (not host)
    assert out["unique_timesteps"].shape == (denoise.H3_UNIQUE_TIMESTEP_ROWS,)


# -----------------------------------------------------------------------------
# Sync-free TPU loop: parity, zero per-step syncs, and delegation
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_tpu_loop_bit_identical(upstream, monkeypatch, layout):
    upstream.progress.clear()
    (video_ref, audio_ref), model_ref, _, steps_ref = _run(upstream, layout, "euler")
    progress_ref = list(upstream.progress)

    flushes = _patch_tpu(monkeypatch)
    upstream.progress.clear()
    (video, audio), model, branch, steps = _run(upstream, layout, "euler")

    assert "_tpu_row_indices" in branch.__dict__
    assert "_tpu_timestep_plan" in branch.__dict__
    assert model.rope_calls == 1
    assert steps == steps_ref == list(range(_STEPS))
    assert upstream.progress == progress_ref
    assert torch.equal(video, video_ref)
    assert torch.equal(audio, audio_ref)
    for (x, audio_x, t, inverse), (x_ref, audio_x_ref, t_ref, inverse_ref) in zip(
        model.inputs, model_ref.inputs, strict=True
    ):
        assert torch.equal(x, x_ref)
        assert torch.equal(audio_x, audio_x_ref)
        assert torch.equal(
            t.index_select(0, inverse), t_ref.index_select(0, inverse_ref)
        )
        assert torch.equal(inverse, inverse_ref)
    assert len(flushes) > 0
    assert set(flushes) == {_CPU}


@pytest.mark.parametrize("layout", ["t2va", "fl2va-first-last", "ref2va-mixed"])
def test_tpu_default_euler_zero_sync_classes(upstream, monkeypatch, layout):
    """Default TPU Euler path performs none of the 4 v0.34 per-step sync classes.

    First proves the spy catches all 4 classes on unpatched v0.34, then runs
    the patched TPU Euler path and asserts zero hits for all 4 classes from
    denoise_loop.py:397 through the entire step loop (stopping right before
    the single post-loop deferred check readback).
    """
    orig_prepare = upstream.loop.minimax_h3_prepare_denoise_rows

    def run_spied(spy: _SyncSpy, *, patched: bool):
        upstream.cancellation_calls.clear()
        branch = _branch(upstream, layout)
        model = _VelocityModel(branch)

        def prepare_then_arm(*args, **kwargs):
            rows = orig_prepare(*args, **kwargs)
            spy.active = True
            return rows

        monkeypatch.setattr(
            upstream.loop, "minimax_h3_prepare_denoise_rows", prepare_then_arm
        )
        if patched:
            orig_sample = upstream.sampler.KSAMPLER.sample

            def sample_then_disarm(self, *args, **kwargs):
                try:
                    return orig_sample(self, *args, **kwargs)
                finally:
                    spy.active = False

            monkeypatch.setattr(upstream.sampler.KSAMPLER, "sample", sample_then_disarm)
        try:
            with spy:
                return _denoise(upstream, branch, model, "euler"), branch
        finally:
            spy.active = False
            monkeypatch.setattr(
                upstream.loop, "minimax_h3_prepare_denoise_rows", orig_prepare
            )

    # Unpatched v0.34 must trigger all 4 sync classes (proves spy has no false negs).
    baseline_spy = _SyncSpy()
    (video_ref, audio_ref), _ = run_spied(baseline_spy, patched=False)
    assert baseline_spy.item_calls > 0
    assert baseline_spy.count_nonzero_calls == 2 * _STEPS
    assert baseline_spy.bool_mask_index_calls > 0
    assert baseline_spy.unique_calls == _STEPS
    assert sum(upstream.cancellation_calls) == _STEPS

    # Patched TPU Euler path: zero hits across all 4 sync classes.
    _patch_tpu(monkeypatch)
    tpu_spy = _SyncSpy()
    (video_tpu, audio_tpu), branch = run_spied(tpu_spy, patched=True)
    assert "_tpu_row_indices" in branch.__dict__
    assert tpu_spy.item_calls == 0
    assert tpu_spy.count_nonzero_calls == 0
    assert tpu_spy.bool_mask_index_calls == 0
    assert tpu_spy.unique_calls == 0
    assert not any(upstream.cancellation_calls)
    assert torch.equal(video_tpu, video_ref)
    assert torch.equal(audio_tpu, audio_ref)


def test_tpu_loop_delegates_unsupported_conditions_to_upstream(upstream, monkeypatch):
    """Each delegation condition routes cleanly to upstream minimax_h3_denoise_loop."""
    _patch_tpu(monkeypatch)
    orig = upstream.loop._tpu_orig_minimax_h3_denoise_loop
    delegated_calls = []
    on_enter_orig = []

    @functools.wraps(orig)
    def spy_orig(*args, **kwargs):
        for hook in on_enter_orig:
            hook()
        delegated_calls.append(kwargs.get("sampler", "euler"))
        return orig(*args, **kwargs)

    # Re-install wrapper around spy_orig so delegation is directly observed.
    monkeypatch.setattr(upstream.loop, "minimax_h3_denoise_loop", spy_orig)
    del upstream.loop._tpu_orig_minimax_h3_denoise_loop
    assert denoise.patch_denoise_loop_rope_table()

    # 1. sampler != "euler" (res_multistep and heun).
    for sampler in ("res_multistep", "heun"):
        delegated_calls.clear()
        branch = _branch(upstream, "fl2va-first")
        model = _VelocityModel(branch)
        v_tpu, a_tpu = _denoise(upstream, branch, model, sampler=sampler)
        assert delegated_calls == [sampler]
        assert "_tpu_row_indices" not in branch.__dict__
        assert model.rope_calls == 1
        ref_branch = _branch(upstream, "fl2va-first")
        ref_model = _VelocityModel(ref_branch)
        v_ref, a_ref = orig(
            model=ref_model,
            positive=ref_branch,
            **_loop_inputs(ref_branch),
            sigmas_video=_VIDEO_SIGMAS,
            sigmas_audio=_AUDIO_SIGMAS,
            device=_CPU,
            sampler=sampler,
        )
        assert torch.equal(v_tpu, v_ref)
        assert torch.equal(a_tpu, a_ref)

    # 2. reference_kv_state pre-populated in branch.static_kwargs.
    delegated_calls.clear()
    branch = _branch(upstream, "fl2va-first")
    ref_events: list[str] = []
    fake_ref_state = SimpleNamespace(
        begin_step=lambda step, sigma=None: ref_events.append(f"begin:{step}"),
        end_step=lambda: ref_events.append("end"),
        close=lambda: ref_events.append("close"),
    )
    branch.static_kwargs["reference_kv_state"] = fake_ref_state
    model = _VelocityModel(branch)
    _denoise(upstream, branch, model, sampler="euler")
    assert delegated_calls == ["euler"]
    assert "_tpu_row_indices" not in branch.__dict__
    assert len(ref_events) == 2 * _STEPS

    # 3. kv_offload_config checked without calling create_reference_kv_state().
    create_calls = 0
    closed_states = []

    class _RefKVModel(_VelocityModel):
        def __init__(self, br, kv_offload_config, vdn_config=None):
            super().__init__(br)
            self.od_config = SimpleNamespace(kv_offload_config=kv_offload_config)
            self.vdn_config = vdn_config

        def create_reference_kv_state(self, *, global_reference_rows, device):
            nonlocal create_calls
            create_calls += 1
            if self.od_config.kv_offload_config is None:
                raise AssertionError("unexpected call when kv_offload_config is None")
            return SimpleNamespace(
                begin_step=lambda step, sigma=None: None,
                end_step=lambda: None,
                close=lambda: closed_states.append(global_reference_rows),
            )

    # 3a. Configured kv_offload_config with visual reference rows -> delegates
    # without calling create_reference_kv_state during the probe (upstream calls
    # and closes it exactly once).
    delegated_calls.clear()
    calls_at_entry: list[int] = []
    on_enter_orig.append(lambda: calls_at_entry.append(create_calls))
    try:
        branch = _branch(upstream, "fl2va-first")
        model = _RefKVModel(branch, {"mode": "on"})
        _denoise(upstream, branch, model, sampler="euler")
    finally:
        on_enter_orig.clear()
    assert delegated_calls == ["euler"]
    assert calls_at_entry == [0]
    assert create_calls == 1
    assert "_tpu_row_indices" not in branch.__dict__
    assert len(closed_states) == 1

    # 3b. Unset kv_offload_config -> runs TPU loop without calling factory.
    delegated_calls.clear()
    create_calls = 0
    closed_states.clear()
    branch = _branch(upstream, "fl2va-first")
    model = _RefKVModel(branch, None)
    _denoise(upstream, branch, model, sampler="euler")
    assert delegated_calls == []
    assert create_calls == 0
    assert "_tpu_row_indices" in branch.__dict__

    # 3c. Configured kv_offload_config with 0 visual reference rows (T2VA) ->
    # matches from_config() returning None and stays on the TPU loop.
    delegated_calls.clear()
    create_calls = 0
    branch = _branch(upstream, "t2va")
    model = _RefKVModel(branch, {"mode": "on"})
    _denoise(upstream, branch, model, sampler="euler")
    assert delegated_calls == []
    assert create_calls == 0
    assert "_tpu_row_indices" in branch.__dict__

    # 3d. Configured kv_offload_config with 0 reference rows + vdn_config ->
    # delegates without probing so upstream surfaces its ValueError.
    delegated_calls.clear()
    create_calls = 0
    calls_at_entry.clear()
    on_enter_orig.append(lambda: calls_at_entry.append(create_calls))
    try:
        branch = _branch(upstream, "t2va")
        model = _RefKVModel(branch, {"mode": "on"}, vdn_config=object())
        _denoise(upstream, branch, model, sampler="euler")
    finally:
        on_enter_orig.clear()
    assert delegated_calls == ["euler"]
    assert calls_at_entry == [0]

    # 4. pdd_steps is not None on model.arch.
    delegated_calls.clear()
    branch = _branch(upstream, "t2va")
    seen_pdd_steps = []

    class _PddModel(_VelocityModel):
        def __call__(self, **kw):
            seen_pdd_steps.append(kw.get("pdd_step"))
            return super().__call__(**kw)

    model = _PddModel(branch)
    model.arch = SimpleNamespace(pdd_steps=32)
    _denoise(upstream, branch, model, sampler="euler")
    assert delegated_calls == ["euler"]
    assert "_tpu_row_indices" not in branch.__dict__
    assert seen_pdd_steps == list(range(_STEPS))

    # 5. video_edit / audio_edit not None (arguments guard rejects both).
    covered = {
        "model": _VelocityModel(_branch(upstream, "t2va")),
        "positive": _branch(upstream, "t2va"),
        "initial_video_rows": None,
        "initial_audio_rows": None,
        "keyframe_cond_rows": None,
        "sigmas_video": [1.0, 0.0],
        "sigmas_audio": [1.0, 0.0],
        "device": "tpu:0",
    }
    for key in ("video_edit", "audio_edit"):
        assert (
            denoise._tpu_denoise_loop_arguments(orig, {**covered, key: object()})
            is None
        )


def test_tpu_loop_above_host_table_cutoff(upstream, monkeypatch):
    (video_ref, audio_ref), model_ref, _, _ = _run(upstream, "fl2va-first")
    flushes = _patch_tpu(monkeypatch)
    monkeypatch.setattr(denoise, "_HOST_TABLE_MAX_SEQ_LEN", 0)
    (video, audio), model, branch, _ = _run(upstream, "fl2va-first")

    assert "_tpu_row_indices" in branch.__dict__
    assert "_tpu_timestep_plan" not in branch.__dict__
    assert torch.equal(video, video_ref)
    assert torch.equal(audio, audio_ref)
    for (x, audio_x, t, inverse), (x_ref, audio_x_ref, t_ref, inverse_ref) in zip(
        model.inputs, model_ref.inputs, strict=True
    ):
        assert torch.equal(x, x_ref)
        assert torch.equal(audio_x, audio_x_ref)
        assert torch.equal(
            t.index_select(0, inverse), t_ref.index_select(0, inverse_ref)
        )
        assert torch.equal(inverse, inverse_ref)
    assert len(flushes) > 0


def test_tpu_loop_nan_raises_upstream_error(upstream, monkeypatch):
    with pytest.raises(ValueError, match=r"^v must be finite$"):
        _run(upstream, "fl2va-first", "euler", nan_step=3)

    _patch_tpu(monkeypatch)
    branch = _branch(upstream, "fl2va-first")
    model = _VelocityModel(branch, nan_step=3)
    with pytest.raises(ValueError, match=r"^v must be finite$"):
        _denoise(upstream, branch, model, "euler")
    assert "_tpu_row_indices" in branch.__dict__
    assert len(model.inputs) == _STEPS
    assert denoise._DEFERRED_CHECK_SCOPES == []

    # NaN in initial input raises upstream's "Model input must be finite".
    branch2 = _branch(upstream, "t2va")
    model2 = _VelocityModel(branch2)
    inputs = _loop_inputs(branch2)
    inputs["initial_video_rows"][0, 0] = float("nan")
    with pytest.raises(ValueError, match=r"^Model input must be finite$"):
        upstream.loop.minimax_h3_denoise_loop(
            model=model2,
            positive=branch2,
            **inputs,
            sigmas_video=_VIDEO_SIGMAS,
            sigmas_audio=_AUDIO_SIGMAS,
            device=_CPU,
            sampler="euler",
        )
    assert denoise._DEFERRED_CHECK_SCOPES == []


def test_deferred_checks_order():
    checks = denoise._DeferredChecks()
    checks.record("a must be finite", torch.tensor(True), fails_if=False)
    checks.record("t must be in [0, 1]", torch.tensor(False), fails_if=True)
    checks.raise_first_failure()
    checks.record("b must be finite", torch.tensor(False), fails_if=False)
    checks.record("t must be in [0, 1]", torch.tensor(True), fails_if=True)
    with pytest.raises(ValueError, match=r"^b must be finite$"):
        checks.raise_first_failure()
    denoise._DeferredChecks().raise_first_failure()


def test_finite_checks_outside_the_loop_unchanged(upstream, monkeypatch):
    _patch_tpu(monkeypatch)
    scheduling = upstream.scheduling
    sampler = upstream.sampler
    assert scheduling._require_finite_tensor.__wrapped__ is (
        scheduling._tpu_orig__require_finite_tensor
    )
    assert sampler._require_finite_tensor.__wrapped__ is (
        sampler._tpu_orig__require_finite_tensor
    )
    with pytest.raises(ValueError, match=r"^x must be finite$"):
        scheduling._require_finite_tensor(torch.tensor([float("nan")]), "x")
    with pytest.raises(ValueError, match=r"^s must be finite$"):
        sampler._require_finite_tensor(torch.tensor([float("nan")]), "s")
    with pytest.raises(ValueError, match=r"^t must be in \[0, 1\]$"):
        scheduling._validate_unit_timestep(torch.tensor(2.0), "t")
    with pytest.raises(ValueError, match=r"^t must be a torch.Tensor$"):
        scheduling._validate_unit_timestep(0.5, "t")
    scheduling.minimax_h3_rf_v_to_x0(
        torch.zeros(2, 3), torch.ones(2, 3), torch.tensor(0.5)
    )


def test_scheduler_patch_idempotent_and_noop(upstream, monkeypatch):
    scheduling = upstream.scheduling
    sampler = upstream.sampler
    importer = types.ModuleType("vllm_omni.fake_finite_importer")
    importer._require_finite_tensor = scheduling._require_finite_tensor
    monkeypatch.setitem(sys.modules, importer.__name__, importer)
    infos, _ = _capture_logs(monkeypatch)
    assert denoise.patch_scheduler_finite_checks()
    assert infos == ["minimax_h3 patch installed: patch_scheduler_finite_checks"]
    wrapper = scheduling._require_finite_tensor
    assert importer._require_finite_tensor is wrapper
    assert (
        sampler._require_finite_tensor is not sampler._tpu_orig__require_finite_tensor
    )
    assert not denoise.patch_scheduler_finite_checks()
    assert scheduling._require_finite_tensor is wrapper

    monkeypatch.setitem(sys.modules, denoise.SCHEDULER_MODULE, None)
    monkeypatch.setitem(sys.modules, denoise.SAMPLER_MODULE, None)
    assert denoise.patch_scheduler_finite_checks() is False


# -----------------------------------------------------------------------------
# API / signature contract mismatch and fallback paths
# -----------------------------------------------------------------------------


def test_denoise_loop_contract_mismatch_falls_back_cleanly(upstream, monkeypatch):
    """Missing helper or legacy signature logs WARNING and falls back cleanly."""
    (video_ref, audio_ref), _, _, _ = _run(upstream, "fl2va-first-last")

    # Case 1: legacy v0.32 signature (on_step instead of update_progress).
    orig_loop = upstream.loop.minimax_h3_denoise_loop

    def legacy_loop(
        *,
        model,
        positive,
        initial_video_rows,
        initial_audio_rows,
        keyframe_cond_rows=None,
        audio_ref_rows=None,
        video_edit=None,
        audio_edit=None,
        sigmas_video,
        sigmas_audio,
        device,
        imgvid_cond_noise_aug_for_inference=0.999,
        audio_cond_noise_aug_for_inference=1.0,
        on_step=None,
        step_profiler=None,
        sampler="euler",
    ):
        return orig_loop(
            model=model,
            positive=positive,
            initial_video_rows=initial_video_rows,
            initial_audio_rows=initial_audio_rows,
            keyframe_cond_rows=keyframe_cond_rows,
            audio_ref_rows=audio_ref_rows,
            video_edit=video_edit,
            audio_edit=audio_edit,
            sigmas_video=sigmas_video,
            sigmas_audio=sigmas_audio,
            device=device,
            imgvid_cond_noise_aug_for_inference=imgvid_cond_noise_aug_for_inference,
            audio_cond_noise_aug_for_inference=audio_cond_noise_aug_for_inference,
            update_progress=on_step,
            step_profiler=step_profiler,
            sampler=sampler,
        )

    monkeypatch.setattr(upstream.loop, "minimax_h3_denoise_loop", legacy_loop)
    infos, warnings = _capture_logs(monkeypatch)
    assert denoise.patch_denoise_branch_timestep_rows()
    assert denoise.patch_denoise_loop_rope_table()
    assert "minimax_h3 patch installed: patch_denoise_loop_rope_table" in infos
    assert "minimax_h3 patch installed: minimax_h3_denoise_loop_tpu" not in infos
    assert any(
        "minimax_h3 patch skipped: minimax_h3_denoise_loop_tpu:" in w and "on_step" in w
        for w in warnings
    )
    monkeypatch.setattr(denoise, "_is_tpu", lambda value: True)
    branch = _branch(upstream, "fl2va-first-last")
    model = _VelocityModel(branch)
    video, audio = upstream.loop.minimax_h3_denoise_loop(
        model=model,
        positive=branch,
        **_loop_inputs(branch),
        sigmas_video=_VIDEO_SIGMAS,
        sigmas_audio=_AUDIO_SIGMAS,
        device=_CPU,
        sampler="euler",
    )
    assert "_tpu_row_indices" not in branch.__dict__
    assert "_tpu_timestep_plan" in branch.__dict__
    assert model.rope_calls == 1  # RoPE table still prepared once
    assert torch.equal(video, video_ref)
    assert torch.equal(audio, audio_ref)

    # Case 2: missing sampler_object helper on module.
    monkeypatch.delattr(upstream.loop, "sampler_object")
    reason = denoise._sync_free_denoise_loop_contract(upstream.loop, orig_loop)
    assert reason is not None and "sampler_object" in reason


def test_host_timestep_table_contract_mismatch_falls_back_cleanly(
    upstream, monkeypatch
):
    """When _unique_step_timesteps exists upstream (#10859) or forward_kwargs /
    fill_timesteps signatures drift, host_timestep_table logs a WARNING and
    falls back cleanly while keeping fixed-width unique_timesteps padding."""
    cls = upstream.loop.MiniMaxH3DenoiseBranch
    monkeypatch.setattr(
        cls, "_unique_step_timesteps", lambda self, **kw: None, raising=False
    )
    infos, warnings = _capture_logs(monkeypatch)
    assert denoise.patch_denoise_branch_timestep_rows()
    assert "minimax_h3 patch installed: patch_denoise_branch_timestep_rows" in infos
    assert "minimax_h3 patch installed: host_timestep_table" not in infos
    assert any(
        "minimax_h3 patch skipped: host_timestep_table:" in w
        and "_unique_step_timesteps" in w
        for w in warnings
    )
    monkeypatch.setattr(denoise, "_is_tpu", lambda value: True)
    branch = _branch(upstream, "fl2va-first")
    out = branch.forward_kwargs(
        video_rows=torch.zeros(16, 96),
        audio_rows=torch.zeros(6, 32),
        **_step_kwargs(3),
    )
    assert "_tpu_timestep_plan" not in branch.__dict__
    assert out["unique_timesteps"].shape == (denoise.H3_UNIQUE_TIMESTEP_ROWS,)

    class BadBranch:
        def forward_kwargs(self, *, video_rows):
            return {}

        def fill_timesteps(self, timesteps, *, t_video):
            return None

    reason = denoise._host_timestep_table_contract(BadBranch, BadBranch.forward_kwargs)
    assert reason is not None and "forward_kwargs missing expected parameters" in reason


def test_scheduler_finite_checks_contract_mismatch_skips_cleanly(upstream, monkeypatch):
    """Modified validator signature or upstream sampler.deferred_checks (#11153)
    logs a WARNING and skips cleanly."""
    # Case 1: upstream sampler.deferred_checks already present (#11153).
    monkeypatch.setattr(
        upstream.sampler, "deferred_checks", lambda: None, raising=False
    )
    infos, warnings = _capture_logs(monkeypatch)
    original_req = upstream.scheduling._require_finite_tensor
    original_samp_req = upstream.sampler._require_finite_tensor
    assert denoise.patch_scheduler_finite_checks() is False
    assert upstream.scheduling._require_finite_tensor is original_req
    assert upstream.sampler._require_finite_tensor is original_samp_req
    assert infos == []
    assert any(
        "minimax_h3 patch skipped: patch_scheduler_finite_checks:" in w
        and "deferred_checks" in w
        for w in warnings
    )

    # Case 2: _require_finite_tensor signature drift skips only that validator.
    monkeypatch.delattr(upstream.sampler, "deferred_checks")
    warnings.clear()

    def drifted_require(tensor, name, *, strict=True):
        return original_req(tensor, name)

    monkeypatch.setattr(upstream.scheduling, "_require_finite_tensor", drifted_require)
    assert denoise.patch_scheduler_finite_checks() is True
    assert upstream.scheduling._require_finite_tensor is drifted_require
    assert "_tpu_orig__validate_unit_timestep" in vars(upstream.scheduling)
    assert "_tpu_orig__require_finite_tensor" in vars(upstream.sampler)
    assert any(
        "minimax_h3 patch skipped: patch_scheduler_finite_checks:" in w
        and "_require_finite_tensor signature mismatch" in w
        for w in warnings
    )


def test_tpu_loop_skips_latent_edits_and_other_devices(upstream):
    original = upstream.loop.minimax_h3_denoise_loop
    covered = {
        "model": object(),
        "positive": object(),
        "initial_video_rows": None,
        "initial_audio_rows": None,
        "keyframe_cond_rows": None,
        "sigmas_video": [1.0, 0.0],
        "sigmas_audio": [1.0, 0.0],
        "device": "tpu:0",
    }
    arguments = denoise._tpu_denoise_loop_arguments(original, covered)
    assert arguments["sampler"] == "euler"
    assert arguments["imgvid_cond_noise_aug_for_inference"] == (
        upstream.loop.MINIMAX_H3_IMGVID_COND_TIMESTEP
    )
    assert arguments["audio_ref_rows"] is None and arguments["update_progress"] is None
    for extra in (
        {"video_edit": object()},
        {"audio_edit": object()},
        {"sampler": "res_multistep"},
        {"sampler": "heun"},
        {"sampler": "unknown"},
        {"unexpected": 1},
    ):
        assert (
            denoise._tpu_denoise_loop_arguments(original, {**covered, **extra}) is None
        ), extra
    assert denoise._tpu_denoise_loop_arguments(original, {"model": 1}) is None
    # CPU runs upstream's loop (no row-index cache on the branch).
    assert denoise.patch_denoise_loop_rope_table()
    _, _, branch, _ = _run(upstream, "t2va")
    assert "_tpu_row_indices" not in branch.__dict__


def test_flush_stream_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(
        denoise, "_synchronize_tensors", lambda: lambda *, wait=True: calls.append(wait)
    )
    denoise._flush_stream("tpu:0")
    denoise._flush_stream(SimpleNamespace(type="tpu"))
    denoise._flush_stream(_CPU)
    denoise._flush_stream(None)
    assert calls == [False, False]


def test_tpu_loop_deferred_failure_obscured_by_runtime_error(upstream, monkeypatch):
    """If an earlier step produced NaN and a later step raises RuntimeError,
    the deferred ValueError from the earlier step takes precedence."""
    _patch_tpu(monkeypatch)
    branch = _branch(upstream, "fl2va-first")

    class ModelWithRuntimeError(_VelocityModel):
        def __call__(self, **kwargs):
            if len(self.inputs) == 5:
                raise RuntimeError("downstream failure after NaN")
            return super().__call__(**kwargs)

    model = ModelWithRuntimeError(branch, nan_step=2)
    with pytest.raises(ValueError, match=r"^v must be finite$"):
        _denoise(upstream, branch, model, "euler")
    assert denoise._DEFERRED_CHECK_SCOPES == []


def test_tpu_loop_plain_runtime_error_propagates(upstream, monkeypatch):
    _patch_tpu(monkeypatch)
    branch = _branch(upstream, "fl2va-first")

    class ModelWithPlainRuntimeError(_VelocityModel):
        def __call__(self, **kwargs):
            if len(self.inputs) == 2:
                raise RuntimeError("unrelated runtime failure")
            return super().__call__(**kwargs)

    model = ModelWithPlainRuntimeError(branch, nan_step=None)
    with pytest.raises(RuntimeError, match=r"^unrelated runtime failure$"):
        _denoise(upstream, branch, model, "euler")
    assert denoise._DEFERRED_CHECK_SCOPES == []


def test_tpu_loop_deferred_materialization_raises(upstream, monkeypatch):
    """If raise_first_failure() raises a non-ValueError during error recovery,
    the original loop exception still propagates."""
    _patch_tpu(monkeypatch)
    branch = _branch(upstream, "fl2va-first")

    class ModelCorruptingDeferredChecks(_VelocityModel):
        def __call__(self, **kwargs):
            if len(self.inputs) == 1:
                denoise._DEFERRED_CHECK_SCOPES[-1]._checks.append(
                    ("corrupt", "not-a-tensor", False)
                )
                raise RuntimeError("original loop exception")
            return super().__call__(**kwargs)

    model = ModelCorruptingDeferredChecks(branch, nan_step=None)
    with pytest.raises(RuntimeError, match=r"^original loop exception$"):
        _denoise(upstream, branch, model, "euler")
    assert denoise._DEFERRED_CHECK_SCOPES == []
