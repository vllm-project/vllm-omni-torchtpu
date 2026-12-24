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
"""Unit tests for src/vllm_omni_torchtpu/patches/wan_unipc.py."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import sys

import pytest
import torch
from vllm_omni.diffusion.models import wan2_2
from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from vllm_omni.diffusion.registry import _DIFFUSION_MODELS

from vllm_omni_torchtpu.patches import wan_host_schedule
from vllm_omni_torchtpu.patches import wan_unipc as wan_unipc_patches
from vllm_omni_torchtpu.patches.wan_unipc import (
    _HOST_SCHEDULE_PATCHED,
    _WAN_UNIPC_PIPELINE_MODULES,
    _patch_wan_host_resident_schedule,
)

_UPSTREAM_SET_TIMESTEPS = FlowUniPCMultistepScheduler.set_timesteps


def _reset_wan_unipc_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        FlowUniPCMultistepScheduler,
        "set_timesteps",
        _UPSTREAM_SET_TIMESTEPS,
    )
    for mod_name in _WAN_UNIPC_PIPELINE_MODULES:
        monkeypatch.setattr(
            importlib.import_module(mod_name),
            "FlowUniPCMultistepScheduler",
            FlowUniPCMultistepScheduler,
        )


def _run_unipc_rollout(
    scheduler: FlowUniPCMultistepScheduler,
    *,
    num_steps: int,
    steps_to_run: int,
    shift: float,
    latents: torch.Tensor,
    model_outputs: list[torch.Tensor],
) -> torch.Tensor:
    scheduler.set_timesteps(num_steps, device="cpu", shift=shift)
    sample = latents.clone()
    for step_idx in range(steps_to_run):
        t = scheduler.timesteps[step_idx]
        sample = scheduler.step(model_outputs[step_idx], t, sample, return_dict=False)[
            0
        ]
    return sample


@pytest.mark.parametrize("solver_order", [1, 2, 3])
@pytest.mark.parametrize("predict_x0", [True, False])
@pytest.mark.parametrize("solver_type", ["bh1", "bh2"])
def test_wan_unipc_host_scalar_math_matches_upstream_40_steps(
    monkeypatch: pytest.MonkeyPatch,
    solver_order: int,
    predict_x0: bool,
    solver_type: str,
) -> None:
    """Host-side UniPC scalar math matches upstream over a 40-step solve."""
    _reset_wan_unipc_patches(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_WAN_UNIPC_HOST_MATH", "1")
    _patch_wan_host_resident_schedule()
    wan_unipc_patches._patch_wan_unipc_host_scalar_math()
    wan_unipc_patches._patch_wan_unipc_host_scalar_math()  # idempotent

    wan_mod = importlib.import_module(wan_unipc_patches._WAN_UNIPC_PIPELINE_MODULES[0])
    patched_cls = wan_mod.FlowUniPCMultistepScheduler
    assert getattr(patched_cls, wan_unipc_patches._UNIPC_HOST_MATH_PATCHED, False)
    assert patched_cls is not FlowUniPCMultistepScheduler

    gen = torch.Generator().manual_seed(42)
    num_steps = 40
    # Upstream FlowUniPCMultistepScheduler always appends sigma=0.0 at step 39,
    # where upstream itself yields NaN for solver_type="bh1" or predict_x0=False.
    steps_to_run = num_steps if (solver_type == "bh2" and predict_x0) else num_steps - 1
    latents = torch.randn((1, 4, 3, 8, 8), generator=gen, dtype=torch.float32)
    # Match Wan2.2 T2V: bf16 transformer noise prediction, fp32 latents.
    model_outputs = [
        torch.randn((1, 4, 3, 8, 8), generator=gen, dtype=torch.bfloat16)
        for _ in range(num_steps)
    ]

    kwargs = dict(
        num_train_timesteps=1000,
        solver_order=solver_order,
        prediction_type="flow_prediction",
        shift=1.0,
        predict_x0=predict_x0,
        solver_type=solver_type,
    )
    ref_sched = FlowUniPCMultistepScheduler(**kwargs)
    cand_sched = patched_cls(**kwargs)

    ref_out = _run_unipc_rollout(
        ref_sched,
        num_steps=num_steps,
        steps_to_run=steps_to_run,
        shift=5.0,
        latents=latents,
        model_outputs=model_outputs,
    )
    cand_out = _run_unipc_rollout(
        cand_sched,
        num_steps=num_steps,
        steps_to_run=steps_to_run,
        shift=5.0,
        latents=latents,
        model_outputs=model_outputs,
    )

    assert cand_out.dtype == ref_out.dtype == torch.float32
    assert torch.isfinite(cand_out).all()
    torch.testing.assert_close(cand_out, ref_out, rtol=1e-6, atol=1e-6)


def test_wan_unipc_host_scalar_math_runs_on_meta_without_device_scalars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With host scalar math, UniPC never creates device scalar tensors or runs
    linalg.solve on the accelerator device (verified on meta tensors)."""
    _reset_wan_unipc_patches(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_WAN_UNIPC_HOST_MATH", "1")
    _patch_wan_host_resident_schedule()
    wan_unipc_patches._patch_wan_unipc_host_scalar_math()

    wan_mod = importlib.import_module(wan_unipc_patches._WAN_UNIPC_PIPELINE_MODULES[0])
    sched = wan_mod.FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1.0,
    )
    sched.set_timesteps(6, device="meta", shift=5.0)
    assert sched.timesteps.device.type == "cpu"

    # Upstream fails on meta tensors because torch.tensor([meta_scalar], device="meta")
    # cannot extract scalar items from meta tensors. The host-math path completes
    # all steps cleanly on meta latents with zero device-scalar materializations.
    sample = torch.empty((1, 16, 2, 4, 4), device="meta", dtype=torch.float32)
    noise = torch.empty((1, 16, 2, 4, 4), device="meta", dtype=torch.bfloat16)
    for t in sched.timesteps:
        sample = sched.step(noise, t, sample, return_dict=False)[0]
        assert sample.device.type == "meta"
        assert sample.dtype == torch.float32


def test_wan_unipc_host_scalar_math_env_toggle_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLLM_OMNI_WAN_UNIPC_HOST_MATH=0 leaves Commit 1 untouched."""
    _reset_wan_unipc_patches(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_WAN_UNIPC_HOST_MATH", "0")
    _patch_wan_host_resident_schedule()
    wan_unipc_patches._patch_wan_unipc_host_scalar_math()

    wan_mod = importlib.import_module(wan_unipc_patches._WAN_UNIPC_PIPELINE_MODULES[0])
    patched_cls = wan_mod.FlowUniPCMultistepScheduler
    assert not getattr(patched_cls, wan_unipc_patches._UNIPC_HOST_MATH_PATCHED, False)


def _reset_wan_async_step_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod_name, cls_name in wan_unipc_patches._WAN_ASYNC_STEP_PIPELINE_TARGETS:
        cls = getattr(importlib.import_module(mod_name), cls_name)
        if "scheduler_step_maybe_with_cfg" in cls.__dict__:
            monkeypatch.delattr(cls, "scheduler_step_maybe_with_cfg")


def test_wan_async_step_flush_flushes_live_cross_step_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async step flush syncs latents, last_sample, and model_outputs non-blockingly
    without mutating the shared base mixin."""
    _reset_wan_async_step_flush(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_WAN_ASYNC_STEP_FLUSH", "1")

    wan_mod = importlib.import_module(
        wan_unipc_patches._WAN_ASYNC_STEP_PIPELINE_TARGETS[0][0]
    )
    i2v_mod = importlib.import_module(
        wan_unipc_patches._WAN_ASYNC_STEP_PIPELINE_TARGETS[1][0]
    )
    wan_cls = wan_mod.Wan22Pipeline
    i2v_cls = i2v_mod.Wan22I2VPipeline
    base_method = wan_cls.scheduler_step_maybe_with_cfg

    wan_unipc_patches._patch_wan_async_step_flush()
    wan_unipc_patches._patch_wan_async_step_flush()  # idempotent

    assert getattr(
        wan_cls.scheduler_step_maybe_with_cfg,
        wan_unipc_patches._WAN_ASYNC_STEP_FLUSH_PATCHED,
        False,
    )
    assert getattr(
        i2v_cls.scheduler_step_maybe_with_cfg,
        wan_unipc_patches._WAN_ASYNC_STEP_FLUSH_PATCHED,
        False,
    )
    # Shared base mixin must remain untouched.
    assert not getattr(
        base_method, wan_unipc_patches._WAN_ASYNC_STEP_FLUSH_PATCHED, False
    )

    calls: list[tuple[list[torch.Tensor], bool]] = []

    def record_sync(tensors: list[torch.Tensor], *, wait: bool = True) -> None:
        calls.append((list(tensors), wait))

    monkeypatch.setattr("vllm_torchtpu.utils.synchronize_tensors", record_sync)
    try:
        pp_mod = importlib.import_module(
            "vllm_omni.diffusion.distributed.pipeline_parallel"
        )
    except ModuleNotFoundError:
        pp_mod = None
    if pp_mod is not None and hasattr(pp_mod, "get_pipeline_parallel_world_size"):
        monkeypatch.setattr(pp_mod, "get_pipeline_parallel_world_size", lambda: 1)

    class _DummyWan(wan_cls):
        def __init__(self, scheduler: FlowUniPCMultistepScheduler) -> None:
            self.scheduler = scheduler

        def scheduler_step(
            self,
            noise_pred: torch.Tensor,
            t: torch.Tensor,
            latents: torch.Tensor,
            per_request_scheduler: object | None = None,
            generator: object | None = None,
        ) -> torch.Tensor:
            sched = per_request_scheduler or self.scheduler
            return sched.step(noise_pred, t, latents, return_dict=False)[0]

    sched = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1.0,
    )
    sched.set_timesteps(4, device="cpu", shift=5.0)
    pipe = _DummyWan(sched)
    latents = torch.randn((1, 4, 2, 4, 4), dtype=torch.float32)
    noise = torch.randn((1, 4, 2, 4, 4), dtype=torch.bfloat16)

    for step_idx in range(3):
        latents = pipe.scheduler_step_maybe_with_cfg(
            noise, sched.timesteps[step_idx], latents, True
        )
        assert len(calls) == step_idx + 1
        flushed, wait_flag = calls[-1]
        assert wait_flag is False
        flushed_ids = [id(t) for t in flushed]
        assert len(flushed_ids) == len(set(flushed_ids))
        assert id(latents) in flushed_ids
        assert id(sched.last_sample) in flushed_ids
        for out in sched.model_outputs:
            if out is not None:
                assert id(out) in flushed_ids

    # Verify per_request_scheduler override flushes the override scheduler's state.
    override_sched = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        prediction_type="flow_prediction",
        shift=1.0,
    )
    override_sched.set_timesteps(4, device="cpu", shift=5.0)
    latents = pipe.scheduler_step_maybe_with_cfg(
        noise,
        override_sched.timesteps[0],
        latents,
        True,
        per_request_scheduler=override_sched,
    )
    flushed, wait_flag = calls[-1]
    assert wait_flag is False
    flushed_ids = {id(t) for t in flushed}
    assert id(latents) in flushed_ids
    assert id(override_sched.last_sample) in flushed_ids
    assert id(override_sched.model_outputs[-1]) in flushed_ids


def test_wan_async_step_flush_env_toggle_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VLLM_OMNI_WAN_ASYNC_STEP_FLUSH=0 skips installing the step-flush hook."""
    _reset_wan_async_step_flush(monkeypatch)
    monkeypatch.setenv("VLLM_OMNI_WAN_ASYNC_STEP_FLUSH", "0")
    wan_unipc_patches._patch_wan_async_step_flush()

    wan_mod = importlib.import_module(
        wan_unipc_patches._WAN_ASYNC_STEP_PIPELINE_TARGETS[0][0]
    )
    assert not getattr(
        wan_mod.Wan22Pipeline.scheduler_step_maybe_with_cfg,
        wan_unipc_patches._WAN_ASYNC_STEP_FLUSH_PATCHED,
        False,
    )


def test_collect_cross_step_tensors_deduplicates_and_skips_non_tensors() -> None:
    """Tuple outputs, duplicate references, and non-tensor placeholders are safe."""
    t1 = torch.zeros(2)
    t2 = torch.ones(2)
    sched = type(
        "_S",
        (),
        {"last_sample": t1, "model_outputs": [None, t1, t2]},
    )()
    collected = wan_unipc_patches._collect_cross_step_tensors((t1, object()), sched)
    assert [id(t) for t in collected] == [id(t1), id(t2)]


def _reset_wan_host_schedule(monkeypatch):
    monkeypatch.setattr(
        FlowUniPCMultistepScheduler,
        "set_timesteps",
        _UPSTREAM_SET_TIMESTEPS,
    )
    for module_name in _WAN_UNIPC_PIPELINE_MODULES:
        monkeypatch.setattr(
            importlib.import_module(module_name),
            "FlowUniPCMultistepScheduler",
            FlowUniPCMultistepScheduler,
        )


def _pipeline_mro_model_modules(pipeline_cls: type) -> list:
    return [
        sys.modules[base.__module__]
        for base in pipeline_cls.__mro__
        if base.__module__.startswith("vllm_omni.diffusion.models.")
    ]


def _build_pipeline_unipc_schedulers(pipeline_cls: type) -> list:
    schedulers = []
    for mod in _pipeline_mro_model_modules(pipeline_cls):
        if hasattr(mod, "build_wan_scheduler"):
            schedulers.append(mod.build_wan_scheduler("unipc", 5.0))
        if hasattr(mod, "FlowUniPCMultistepScheduler"):
            schedulers.append(
                mod.FlowUniPCMultistepScheduler(
                    num_train_timesteps=1000,
                    shift=1.0,
                    prediction_type="flow_prediction",
                )
            )
    return schedulers


def test_flow_unipc_schedule_stays_on_host(monkeypatch):
    # The Wan UniPC schedule is created on the host whatever device the Wan
    # pipeline asks for, while FlowUniPCMultistepScheduler instances created
    # outside the Wan pipelines keep upstream device behaviour.
    _reset_wan_host_schedule(monkeypatch)
    _patch_wan_host_resident_schedule()
    target_modules = [
        importlib.import_module(name) for name in _WAN_UNIPC_PIPELINE_MODULES
    ]
    patched_cls = target_modules[0].FlowUniPCMultistepScheduler
    assert getattr(patched_cls, _HOST_SCHEDULE_PATCHED, False)
    assert getattr(patched_cls.set_timesteps, _HOST_SCHEDULE_PATCHED, False)
    for mod in target_modules:
        assert mod.FlowUniPCMultistepScheduler is patched_cls
    assert FlowUniPCMultistepScheduler.set_timesteps is _UPSTREAM_SET_TIMESTEPS
    infos = []
    monkeypatch.setattr(
        "vllm_omni_torchtpu.patches.wan_unipc.logger.info", infos.append
    )
    _patch_wan_host_resident_schedule()
    assert infos == []
    assert target_modules[0].FlowUniPCMultistepScheduler is patched_cls

    want_scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        shift=1.0,
        prediction_type="flow_prediction",
    )
    _UPSTREAM_SET_TIMESTEPS(want_scheduler, 4, device="cpu", shift=5.0)

    schedulers = []
    for model_arch, (mod_folder, mod_relname, cls_name) in _DIFFUSION_MODELS.items():
        if "wan" not in model_arch.lower() and "wan" not in mod_folder.lower():
            continue
        mod = importlib.import_module(
            f"vllm_omni.diffusion.models.{mod_folder}.{mod_relname}"
        )
        schedulers.extend(_build_pipeline_unipc_schedulers(getattr(mod, cls_name)))
    assert schedulers

    for scheduler in schedulers:
        assert isinstance(scheduler, FlowUniPCMultistepScheduler)
        assert type(scheduler) is patched_cls
        scheduler.set_timesteps(4, device="meta", shift=5.0)
        assert scheduler.timesteps.device.type == "cpu"
        assert scheduler.num_inference_steps == 4
        assert torch.equal(scheduler.timesteps, want_scheduler.timesteps)
        assert torch.equal(scheduler.sigmas, want_scheduler.sigmas)

        scheduler.set_timesteps(num_inference_steps=3, device=torch.device("meta"))
        assert scheduler.timesteps.device.type == "cpu"
        assert len(scheduler.timesteps) == 3

        scheduler.set_timesteps(3, "meta")
        assert scheduler.timesteps.device.type == "cpu"
        assert scheduler.index_for_timestep(scheduler.timesteps[1]) == 1

    # A scheduler instance created outside the Wan pipeline keeps upstream
    # device behaviour.
    outside_scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=3.0)
    outside_scheduler.set_timesteps(4, device="meta", shift=5.0)
    assert outside_scheduler.timesteps.device.type == "meta"
    assert outside_scheduler.num_inference_steps == 4


def test_flow_unipc_schedule_stays_on_host_registry_scope(monkeypatch):
    # Walk vllm-omni's diffusion pipeline registry in both directions so every
    # Wan pipeline using FlowUniPCMultistepScheduler gets the host-schedule
    # subclass and no non-Wan pipeline gets it.
    _reset_wan_host_schedule(monkeypatch)

    wan_folders = set()
    importable = {}
    for model_arch, (mod_folder, mod_relname, _) in _DIFFUSION_MODELS.items():
        is_wan = "wan" in model_arch.lower() or "wan" in mod_folder.lower()
        if is_wan:
            wan_folders.add(mod_folder)
        try:
            importable[model_arch] = importlib.import_module(
                f"vllm_omni.diffusion.models.{mod_folder}.{mod_relname}"
            )
        except ImportError:
            # Some non-Wan pipelines need optional or newer dependencies
            # (e.g. a transformers symbol) that the test image may lack.
            # Every Wan pipeline must still import.
            if is_wan:
                raise
    for _, submod_name, _ in pkgutil.walk_packages(
        wan2_2.__path__, f"{wan2_2.__name__}."
    ):
        importlib.import_module(submod_name)

    wan_unipc_modules = set()
    non_wan_unipc_modules = set()
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("vllm_omni.diffusion.models."):
            continue
        if mod_name.startswith("vllm_omni.diffusion.models.schedulers"):
            continue
        sched_cls = getattr(mod, "FlowUniPCMultistepScheduler", None)
        if not (
            isinstance(sched_cls, type)
            and issubclass(sched_cls, FlowUniPCMultistepScheduler)
        ):
            continue
        assert sched_cls is FlowUniPCMultistepScheduler, mod_name
        if mod_name.split(".")[3] in wan_folders:
            wan_unipc_modules.add(mod_name)
        else:
            non_wan_unipc_modules.add(mod_name)

    assert len(_WAN_UNIPC_PIPELINE_MODULES) == len(set(_WAN_UNIPC_PIPELINE_MODULES))
    assert wan_unipc_modules == set(_WAN_UNIPC_PIPELINE_MODULES)
    assert non_wan_unipc_modules

    _patch_wan_host_resident_schedule()
    patched_cls = importlib.import_module(
        _WAN_UNIPC_PIPELINE_MODULES[0]
    ).FlowUniPCMultistepScheduler
    assert issubclass(patched_cls, FlowUniPCMultistepScheduler)
    assert patched_cls is not FlowUniPCMultistepScheduler

    for mod_name in wan_unipc_modules:
        assert sys.modules[mod_name].FlowUniPCMultistepScheduler is patched_cls
    for mod_name in non_wan_unipc_modules:
        assert (
            sys.modules[mod_name].FlowUniPCMultistepScheduler
            is FlowUniPCMultistepScheduler
        )

    wan_unipc_pipelines = set()
    for model_arch, (mod_folder, _, cls_name) in _DIFFUSION_MODELS.items():
        mod = importable.get(model_arch)
        if mod is None:
            continue
        pipeline_cls = getattr(mod, cls_name)
        mro_mods = _pipeline_mro_model_modules(pipeline_cls)
        if mod_folder in wan_folders:
            for mro_mod in mro_mods:
                if "FlowUniPCMultistepScheduler" in inspect.getsource(mro_mod):
                    assert (
                        getattr(mro_mod, "FlowUniPCMultistepScheduler", None)
                        is patched_cls
                    ), (model_arch, mro_mod.__name__)
            built = _build_pipeline_unipc_schedulers(pipeline_cls)
            if built:
                wan_unipc_pipelines.add(model_arch)
                assert all(type(s) is patched_cls for s in built), model_arch
        else:
            for mro_mod in mro_mods:
                assert (
                    getattr(mro_mod, "FlowUniPCMultistepScheduler", None)
                    is not patched_cls
                ), model_arch
                assert not hasattr(mro_mod, "build_wan_scheduler"), model_arch
    assert wan_unipc_pipelines


def test_wan_unipc_patches_are_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without flags neither the scheduler nor the denoise step is touched."""
    _reset_wan_host_schedule(monkeypatch)
    _reset_wan_async_step_flush(monkeypatch)
    monkeypatch.delenv(wan_unipc_patches.WAN_UNIPC_HOST_MATH_ENV, raising=False)
    monkeypatch.delenv(wan_unipc_patches.WAN_ASYNC_STEP_FLUSH_ENV, raising=False)
    monkeypatch.delenv(wan_host_schedule.ENV, raising=False)
    wan_unipc_patches.apply_wan_unipc_patches()
    for module_name in _WAN_UNIPC_PIPELINE_MODULES:
        module = importlib.import_module(module_name)
        assert module.FlowUniPCMultistepScheduler is FlowUniPCMultistepScheduler
    for mod_name, cls_name in wan_unipc_patches._WAN_ASYNC_STEP_PIPELINE_TARGETS:
        cls = getattr(importlib.import_module(mod_name), cls_name)
        assert "scheduler_step_maybe_with_cfg" not in cls.__dict__

    # wan_host_schedule replaces the same class: with both flags it is kept.
    monkeypatch.setenv(wan_unipc_patches.WAN_UNIPC_HOST_MATH_ENV, "1")
    monkeypatch.setenv(wan_host_schedule.ENV, "1")
    wan_unipc_patches.apply_wan_unipc_patches()
    module = importlib.import_module(_WAN_UNIPC_PIPELINE_MODULES[0])
    assert module.FlowUniPCMultistepScheduler is FlowUniPCMultistepScheduler

    monkeypatch.setenv(wan_host_schedule.ENV, "0")
    wan_unipc_patches.apply_wan_unipc_patches()
    patched = module.FlowUniPCMultistepScheduler
    assert getattr(patched, wan_unipc_patches._UNIPC_HOST_MATH_PATCHED, False)
