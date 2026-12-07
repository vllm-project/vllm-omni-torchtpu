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
"""Unit tests for the Qwen-Image CPU timesteps patch."""

from __future__ import annotations

import importlib
import inspect
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from vllm_omni.diffusion.models.qwen_image import (
    pipeline_qwen_image,
    pipeline_qwen_image_edit,
    pipeline_qwen_image_edit_plus,
    pipeline_qwen_image_layered,
)

from vllm_omni_torchtpu.patches import apply_omni_model_specific_patches
from vllm_omni_torchtpu.patches import qwen_image as qwen_image_patches

_PIPELINE_MODULES = (
    pipeline_qwen_image,
    pipeline_qwen_image_edit,
    pipeline_qwen_image_edit_plus,
    pipeline_qwen_image_layered,
)

# Capture unpatched upstream functions at collection, before any test or
# autouse fixture installs patches.
_UPSTREAM_RETRIEVE_TIMESTEPS = {
    mod: inspect.unwrap(mod.retrieve_timesteps) for mod in _PIPELINE_MODULES
}


@pytest.fixture
def upstream_retrieve_timesteps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset all four Qwen-Image modules to unpatched upstream retrieve_timesteps."""
    for mod, orig in _UPSTREAM_RETRIEVE_TIMESTEPS.items():
        monkeypatch.setattr(mod, "retrieve_timesteps", orig)


def _make_scheduler() -> FlowMatchEulerDiscreteScheduler:
    return FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=1.0,
        use_dynamic_shifting=True,
        base_shift=0.5,
        max_shift=1.15,
        base_image_seq_len=256,
        max_image_seq_len=4096,
        shift_terminal=0.02,
    )


def _capture_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], list[str]]:
    infos: list[str] = []
    warnings: list[str] = []
    monkeypatch.setattr(
        qwen_image_patches.logger,
        "info",
        lambda msg, *args: infos.append(msg % args if args else msg),
    )
    monkeypatch.setattr(
        qwen_image_patches.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )
    return infos, warnings


def test_patch_forces_device_none_for_keyword_and_positional_calls(
    monkeypatch: pytest.MonkeyPatch,
    upstream_retrieve_timesteps: None,
) -> None:
    del upstream_retrieve_timesteps
    recorded: dict[str, list[tuple[tuple[Any, ...], dict[str, Any]]]] = {}

    for mod in _PIPELINE_MODULES:
        calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        recorded[mod.__name__] = calls

        def _make_stub(bucket: list[tuple[tuple[Any, ...], dict[str, Any]]]):
            def retrieve_timesteps(
                scheduler,
                num_inference_steps=None,
                device=None,
                timesteps=None,
                sigmas=None,
                **kwargs,
            ):
                bucket.append(
                    (
                        (scheduler, num_inference_steps, device, timesteps, sigmas),
                        kwargs,
                    )
                )
                return ("sentinel", num_inference_steps)

            return retrieve_timesteps

        monkeypatch.setattr(mod, "retrieve_timesteps", _make_stub(calls))

    qwen_image_patches._patch_qwen_image_cpu_timesteps()

    sched = object()
    custom_ts = [900, 500, 100]
    custom_sigmas = [1.0, 0.5, 0.1]

    for mod in _PIPELINE_MODULES:
        calls = recorded[mod.__name__]

        # 1. Keyword device (as in pipeline_qwen_image, _edit, _edit_plus).
        out = mod.retrieve_timesteps(
            sched, 20, device="tpu:0", sigmas=custom_sigmas, mu=0.8
        )
        assert out == ("sentinel", 20)
        assert calls[-1] == (
            (sched, 20, None, None, custom_sigmas),
            {"mu": 0.8},
        )

        # 2. Positional 3rd arg device (as in pipeline_qwen_image_layered).
        out = mod.retrieve_timesteps(
            sched, 12, torch.device("cpu"), sigmas=custom_sigmas, mu=0.6
        )
        assert out == ("sentinel", 12)
        assert calls[-1] == (
            (sched, 12, None, None, custom_sigmas),
            {"mu": 0.6},
        )

        # 3. Five positional args: only index 2 becomes None; rest preserved.
        out = mod.retrieve_timesteps(sched, 3, "tpu:0", custom_ts, None, mu=1.1)
        assert out == ("sentinel", 3)
        assert calls[-1] == (
            (sched, 3, None, custom_ts, None),
            {"mu": 1.1},
        )

        # 4. Omitted device passes through with upstream default None.
        out = mod.retrieve_timesteps(sched, 8, sigmas=custom_sigmas)
        assert out == ("sentinel", 8)
        assert calls[-1] == ((sched, 8, None, None, custom_sigmas), {})

        # 5. All-keyword call forces device=None.
        out = mod.retrieve_timesteps(
            scheduler=sched,
            num_inference_steps=5,
            device="tpu:0",
            timesteps=custom_ts,
            extra="ok",
        )
        assert out == ("sentinel", 5)
        assert calls[-1] == ((sched, 5, None, custom_ts, None), {"extra": "ok"})

        # 6. Duplicate device (positional + keyword) still raises TypeError.
        with pytest.raises(TypeError, match="multiple values for argument 'device'"):
            mod.retrieve_timesteps(sched, 5, "tpu:0", device="tpu:0")


def test_edit_plus_binding_patched_when_imported_before_patch(
    upstream_retrieve_timesteps: None,
) -> None:
    del upstream_retrieve_timesteps
    # Upstream edit_plus imports retrieve_timesteps by value from edit, so both
    # modules start with the same function reference.
    assert (
        pipeline_qwen_image_edit_plus.retrieve_timesteps
        is pipeline_qwen_image_edit.retrieve_timesteps
    )
    orig_edit = pipeline_qwen_image_edit.retrieve_timesteps

    # Patching only pipeline_qwen_image_edit would leave edit_plus pointing at
    # orig_edit; _patch_qwen_image_cpu_timesteps must patch edit_plus directly.
    qwen_image_patches._patch_qwen_image_cpu_timesteps()

    for mod in (pipeline_qwen_image_edit, pipeline_qwen_image_edit_plus):
        assert mod.retrieve_timesteps is not orig_edit
        assert getattr(
            mod.retrieve_timesteps,
            qwen_image_patches._QWEN_IMAGE_CPU_TIMESTEPS_PATCHED,
            False,
        )
        assert mod.retrieve_timesteps.__wrapped__ is orig_edit

    # Verify the real pipeline prepare_timesteps methods resolve their own
    # module's patched retrieve_timesteps binding (including edit_plus).
    for pipeline_cls in (
        pipeline_qwen_image.QwenImagePipeline,
        pipeline_qwen_image_edit.QwenImageEditPipeline,
        pipeline_qwen_image_edit_plus.QwenImageEditPlusPipeline,
    ):
        sched = _make_scheduler()
        stub_pipe = SimpleNamespace(scheduler=sched, device="meta")
        timesteps, steps = pipeline_cls.prepare_timesteps(stub_pipe, 8, None, 1024)
        assert steps == 8
        assert timesteps.device == torch.device("cpu")
        assert sched.sigmas.device == torch.device("cpu")


def test_cold_import_order_when_edit_plus_inherits_wrapped_edit_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When edit_plus is first imported after edit is patched, it already holds
    edit's marked wrapper: no double-wrap and the log still counts 4 pipelines.
    """
    infos, warnings = _capture_logs(monkeypatch)

    def _base_rt(
        scheduler,
        num_inference_steps=None,
        device=None,
        timesteps=None,
        sigmas=None,
        **kwargs,
    ):
        return (device, num_inference_steps, timesteps, sigmas, kwargs)

    fake_mods: dict[str, ModuleType] = {}
    for mod_name in qwen_image_patches._QWEN_IMAGE_TIMESTEP_PIPELINE_MODULES:
        m = ModuleType(mod_name)
        m.retrieve_timesteps = _base_rt  # type: ignore[attr-defined]
        fake_mods[mod_name] = m

    edit_name = "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit"
    edit_plus_name = (
        "vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus"
    )

    def _fake_import(name: str) -> ModuleType:
        mod = fake_mods[name]
        if name == edit_plus_name:
            # Simulate `from ...pipeline_qwen_image_edit import retrieve_timesteps`
            # running after pipeline_qwen_image_edit was already patched.
            mod.retrieve_timesteps = fake_mods[edit_name].retrieve_timesteps  # type: ignore[attr-defined]
        return mod

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    qwen_image_patches._patch_qwen_image_cpu_timesteps()

    assert warnings == []
    assert infos == ["Applied TPU patch: Qwen-Image CPU timesteps (4 pipelines)."]
    assert (
        fake_mods[edit_plus_name].retrieve_timesteps
        is fake_mods[edit_name].retrieve_timesteps
    )
    for mod in fake_mods.values():
        wrapped = mod.retrieve_timesteps
        assert getattr(
            wrapped, qwen_image_patches._QWEN_IMAGE_CPU_TIMESTEPS_PATCHED, False
        )
        assert wrapped.__wrapped__ is _base_rt
        assert wrapped("s", 10, device="tpu:0")[0] is None

    # Second call is a no-op with no second log.
    qwen_image_patches._patch_qwen_image_cpu_timesteps()
    assert infos == ["Applied TPU patch: Qwen-Image CPU timesteps (4 pipelines)."]


@pytest.mark.parametrize(
    ("mod", "positional_device"),
    [
        (pipeline_qwen_image, False),
        (pipeline_qwen_image_edit, False),
        (pipeline_qwen_image_edit_plus, False),
        (pipeline_qwen_image_layered, True),
    ],
    ids=["base", "edit", "edit_plus", "layered"],
)
def test_real_scheduler_timesteps_and_sigmas_stay_on_cpu(
    upstream_retrieve_timesteps: None,
    mod: ModuleType,
    positional_device: bool,
) -> None:
    del upstream_retrieve_timesteps
    num_steps = 8
    sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
    mu = 0.75

    # Reference: unpatched call with device=None.
    ref_sched = _make_scheduler()
    ref_timesteps, ref_steps = _UPSTREAM_RETRIEVE_TIMESTEPS[mod](
        ref_sched, num_steps, device=None, sigmas=sigmas, mu=mu
    )
    assert ref_timesteps.device == torch.device("cpu")
    assert ref_sched.sigmas.device == torch.device("cpu")

    # Control: unpatched call with device="meta" moves timesteps/sigmas off CPU.
    ctrl_sched = _make_scheduler()
    ctrl_timesteps, _ = _UPSTREAM_RETRIEVE_TIMESTEPS[mod](
        ctrl_sched, num_steps, device="meta", sigmas=sigmas, mu=mu
    )
    assert ctrl_timesteps.device.type == "meta"
    assert ctrl_sched.sigmas.device.type == "meta"

    # Patched: passing "meta" or "tpu:0" (keyword or positional) keeps both
    # timesteps and scheduler.sigmas on CPU and bit-equal to device=None.
    qwen_image_patches._patch_qwen_image_cpu_timesteps()
    for requested_device in ("meta", "tpu:0"):
        sched = _make_scheduler()
        if positional_device:
            got_timesteps, got_steps = mod.retrieve_timesteps(
                sched, num_steps, requested_device, sigmas=sigmas, mu=mu
            )
        else:
            got_timesteps, got_steps = mod.retrieve_timesteps(
                sched, num_steps, device=requested_device, sigmas=sigmas, mu=mu
            )
        assert got_steps == ref_steps == num_steps
        assert got_timesteps.device == torch.device("cpu")
        assert sched.sigmas.device == torch.device("cpu")
        assert torch.equal(got_timesteps, ref_timesteps)
        assert torch.equal(sched.sigmas, ref_sched.sigmas)


def test_idempotent_single_wrap_and_single_log(
    monkeypatch: pytest.MonkeyPatch,
    upstream_retrieve_timesteps: None,
) -> None:
    del upstream_retrieve_timesteps
    infos, warnings = _capture_logs(monkeypatch)

    qwen_image_patches._patch_qwen_image_cpu_timesteps()
    first_wrappers = {mod: mod.retrieve_timesteps for mod in _PIPELINE_MODULES}

    assert warnings == []
    assert infos == ["Applied TPU patch: Qwen-Image CPU timesteps (4 pipelines)."]

    # Second call must not double-wrap or log again.
    qwen_image_patches._patch_qwen_image_cpu_timesteps()
    assert infos == ["Applied TPU patch: Qwen-Image CPU timesteps (4 pipelines)."]
    assert warnings == []

    for mod in _PIPELINE_MODULES:
        wrapped = mod.retrieve_timesteps
        orig = _UPSTREAM_RETRIEVE_TIMESTEPS[mod]
        assert wrapped is first_wrappers[mod]
        assert wrapped is not orig
        assert getattr(
            wrapped, qwen_image_patches._QWEN_IMAGE_CPU_TIMESTEPS_PATCHED, False
        )
        assert wrapped.__wrapped__ is orig
        assert wrapped.__name__ == orig.__name__
        assert inspect.signature(wrapped) == inspect.signature(orig)


def _renamed_device(scheduler, num_inference_steps=None, target_device=None):
    return (scheduler, num_inference_steps, target_device)


def _too_few_params(scheduler, num_inference_steps=None):
    return (scheduler, num_inference_steps)


def _kwonly_device(scheduler, num_inference_steps=None, *, device=None):
    return (scheduler, num_inference_steps, device)


def _positional_only_device(scheduler, num_inference_steps=None, device=None, /):
    return (scheduler, num_inference_steps, device)


@pytest.mark.parametrize(
    ("mod", "drifted"),
    [
        (pipeline_qwen_image, _renamed_device),
        (pipeline_qwen_image_edit, _too_few_params),
        (pipeline_qwen_image_edit_plus, _kwonly_device),
        (pipeline_qwen_image_layered, _positional_only_device),
    ],
    ids=[
        "base-renamed-device",
        "edit-too-few-params",
        "edit_plus-kwonly-device",
        "layered-positional-only-device",
    ],
)
def test_signature_drift_raises(
    monkeypatch: pytest.MonkeyPatch,
    upstream_retrieve_timesteps: None,
    mod: ModuleType,
    drifted: Any,
) -> None:
    del upstream_retrieve_timesteps
    infos, warnings = _capture_logs(monkeypatch)
    monkeypatch.setattr(mod, "retrieve_timesteps", drifted)
    params = tuple(inspect.signature(drifted).parameters)

    with pytest.raises(RuntimeError) as exc_info:
        qwen_image_patches._patch_qwen_image_cpu_timesteps()

    assert str(exc_info.value) == (
        f"{mod.__name__}.retrieve_timesteps signature drifted "
        f"(params={params}, expected 'device' at index 2 as a "
        "positional-or-keyword parameter); cannot keep Qwen-Image scheduler "
        "timesteps on the host."
    )
    assert mod.retrieve_timesteps is drifted
    assert warnings == []
    assert infos == []


@pytest.mark.parametrize("missing_kind", ["none", "deleted", "non_callable"])
@pytest.mark.parametrize(
    "mod", _PIPELINE_MODULES, ids=["base", "edit", "edit_plus", "layered"]
)
def test_missing_or_non_callable_retrieve_timesteps_raises(
    monkeypatch: pytest.MonkeyPatch,
    upstream_retrieve_timesteps: None,
    mod: ModuleType,
    missing_kind: str,
) -> None:
    del upstream_retrieve_timesteps
    infos, warnings = _capture_logs(monkeypatch)
    replacement: Any = None
    if missing_kind == "deleted":
        monkeypatch.delattr(mod, "retrieve_timesteps")
    else:
        replacement = None if missing_kind == "none" else object()
        monkeypatch.setattr(mod, "retrieve_timesteps", replacement)

    with pytest.raises(RuntimeError) as exc_info:
        qwen_image_patches._patch_qwen_image_cpu_timesteps()

    assert str(exc_info.value) == (
        f"{mod.__name__} has no callable retrieve_timesteps; cannot keep "
        "Qwen-Image scheduler timesteps on the host."
    )
    if missing_kind == "deleted":
        assert not hasattr(mod, "retrieve_timesteps")
    else:
        assert mod.retrieve_timesteps is replacement
    assert warnings == []
    assert infos == []


@pytest.mark.parametrize("signature_error", [ValueError, TypeError])
def test_import_error_and_uninspectable_signature_warn_and_skip(
    monkeypatch: pytest.MonkeyPatch,
    upstream_retrieve_timesteps: None,
    signature_error: type[Exception],
) -> None:
    del upstream_retrieve_timesteps
    infos, warnings = _capture_logs(monkeypatch)

    real_import = importlib.import_module
    missing_mod = pipeline_qwen_image_layered.__name__

    def _failing_import(name: str, package: str | None = None) -> ModuleType:
        if name == missing_mod:
            raise ImportError("simulated missing pipeline")
        return real_import(name, package)

    def _uninspectable(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("must not be called")

    real_signature = inspect.signature

    def _failing_signature(obj: Any, *args: Any, **kwargs: Any) -> inspect.Signature:
        if obj is _uninspectable:
            raise signature_error("simulated uninspectable callable")
        return real_signature(obj, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _failing_import)
    monkeypatch.setattr(pipeline_qwen_image_edit, "retrieve_timesteps", _uninspectable)
    monkeypatch.setattr(inspect, "signature", _failing_signature)

    qwen_image_patches._patch_qwen_image_cpu_timesteps()

    assert pipeline_qwen_image_edit.retrieve_timesteps is _uninspectable
    assert (
        pipeline_qwen_image_layered.retrieve_timesteps
        is _UPSTREAM_RETRIEVE_TIMESTEPS[pipeline_qwen_image_layered]
    )
    for mod in (pipeline_qwen_image, pipeline_qwen_image_edit_plus):
        wrapped = mod.retrieve_timesteps
        assert getattr(
            wrapped, qwen_image_patches._QWEN_IMAGE_CPU_TIMESTEPS_PATCHED, False
        )
        assert wrapped.__wrapped__ is _UPSTREAM_RETRIEVE_TIMESTEPS[mod]

    prefix = "Skipping TPU patch _patch_qwen_image_cpu_timesteps: "
    assert warnings == [
        f"{prefix}could not inspect {pipeline_qwen_image_edit.__name__}"
        ".retrieve_timesteps (simulated uninspectable callable).",
        f"{prefix}could not import {missing_mod} (simulated missing pipeline).",
    ]
    assert infos == ["Applied TPU patch: Qwen-Image CPU timesteps (2 pipelines)."]


def test_all_modules_skipped_logs_no_applied_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    infos, warnings = _capture_logs(monkeypatch)

    def _always_fail(name: str, package: str | None = None) -> ModuleType:
        del package
        raise ImportError(f"missing {name}")

    monkeypatch.setattr(importlib, "import_module", _always_fail)

    qwen_image_patches._patch_qwen_image_cpu_timesteps()

    assert len(warnings) == 4
    assert all(
        w.startswith("Skipping TPU patch _patch_qwen_image_cpu_timesteps: ")
        for w in warnings
    )
    assert infos == []


def test_qwen_image_patch_module_imports_pipelines_lazily() -> None:
    """Importing patches package must not eagerly import Qwen-Image pipelines."""
    code = (
        "import sys; "
        "import vllm_omni_torchtpu.patches; "
        "import vllm_omni_torchtpu.patches.qwen_image as m; "
        "loaded = [n for n in m._QWEN_IMAGE_TIMESTEP_PIPELINE_MODULES "
        "if n in sys.modules]; "
        "assert loaded == [], f'eagerly imported: {loaded}'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_registered_in_apply_omni_model_specific_patches() -> None:
    apply_omni_model_specific_patches()
    for mod in _PIPELINE_MODULES:
        assert getattr(
            mod.retrieve_timesteps,
            qwen_image_patches._QWEN_IMAGE_CPU_TIMESTEPS_PATCHED,
            False,
        )
