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
"""Core compatibility TPU patches for vLLM-Omni MiniMax-H3.

Covers the video VAE ``torch.accelerator.device_index`` reseed context and the
Triton-less PyTorch reference fallback for ``indexed_modulation``.
"""

from __future__ import annotations

import functools
import sys
import types
from collections.abc import Callable
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

PIPELINE_MODULE = "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3"
VAE_MODULE = "vllm_omni.diffusion.models.minimax_h3.vae"
INDEXED_MODULATION_MODULE = "vllm_omni.diffusion.layers.indexed_modulation"
# Modules that bind the indexed-modulation functions by name at import time.
INDEXED_MODULATION_IMPORTERS = (
    "vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks",
    "vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer",
)


def _is_tpu(value: Any) -> bool:
    """Whether a tensor, device or device string is on torch_tpu.

    Values with no device (e.g. ``None``) count as not TPU.
    """
    device = getattr(value, "device", value)
    if isinstance(device, str):
        return device.split(":", 1)[0] == "tpu"
    return getattr(device, "type", None) == "tpu"


def _loaded_module(name: str) -> types.ModuleType | None:
    """``sys.modules[name]`` if it is a loaded module (never imports it)."""
    module = sys.modules.get(name)
    return module if isinstance(module, types.ModuleType) else None


def _rebind_vllm_omni_importers(
    name: str,
    original: Any,
    replacement: Any,
    *,
    exclude: types.ModuleType | None = None,
    priority_modules: tuple[str, ...] = (),
) -> bool:
    """Rebind ``name`` in every loaded ``vllm_omni.*`` module holding ``original``."""
    importers: list[types.ModuleType] = []
    for mod_name in priority_modules:
        loaded = _loaded_module(mod_name)
        if loaded is not None and loaded is not exclude:
            importers.append(loaded)
    for loaded_name, loaded in list(sys.modules.items()):
        if (
            loaded_name.startswith("vllm_omni.")
            and isinstance(loaded, types.ModuleType)
            and loaded is not exclude
            and all(loaded is not existing for existing in importers)
        ):
            importers.append(loaded)
    changed = False
    for importer in importers:
        if getattr(importer, "__dict__", {}).get(name) is original:
            setattr(importer, name, replacement)
            changed = True
    return changed


# -----------------------------------------------------------------------------
# Video VAE device context.
# -----------------------------------------------------------------------------


def _accelerator_is_tpu() -> bool:
    accelerator = torch.accelerator.current_accelerator()
    return accelerator is not None and accelerator.type == "tpu"


def _device_index(device: Any) -> int | None:
    """Index of ``device`` (int, str or torch.device); ``None`` stays ``None``."""
    if device is None or isinstance(device, int):
        return device
    return torch.device(device).index


class _TpuDeviceModuleView:
    """``torch.get_device_module()`` with ``device()`` via ``torch.accelerator``.

    ``device(d)`` returns ``torch.accelerator.device_index(index of d)``;
    every other attribute (``manual_seed``, ...) is the wrapped module's.
    """

    __slots__ = ("_target",)

    def __init__(self, target: Any) -> None:
        self._target = target

    def device(self, device: Any) -> Any:
        return torch.accelerator.device_index(_device_index(device))

    def __getattr__(self, name: str) -> Any:
        if name == "_target":
            raise AttributeError(name)
        return getattr(self._target, name)


class _VideoVAEDeviceModule:
    """Data descriptor for ``MiniMaxH3VideoVAE.device_module``.

    The module stays in the instance ``__dict__`` (``nn.Module.__setattr__``
    stores plain values with ``object.__setattr__``, which calls
    ``__set__``). On TPU, reads wrap it in ``_TpuDeviceModuleView``. Being a
    class attribute, it also covers VAEs built before the patch.
    """

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        if instance is None:
            return self
        try:
            module = instance.__dict__["device_module"]
        except KeyError:
            raise AttributeError("device_module") from None
        if _accelerator_is_tpu():
            return _TpuDeviceModuleView(module)
        return module

    def __set__(self, instance: Any, value: Any) -> None:
        instance.__dict__["device_module"] = value

    def __delete__(self, instance: Any) -> None:
        try:
            del instance.__dict__["device_module"]
        except KeyError:
            raise AttributeError("device_module") from None


def patch_video_vae_device_module(pipeline: Any = None) -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once vllm-project/vllm-omni#12588
    # is merged and the vllm-omni pin includes it, then override
    # OmniTpuPlatform.supports_device_module_context() -> False.
    #
    # Upstream: MiniMaxH3VideoVAE.__init__ sets self.device_module =
    # torch.get_device_module() (vllm_omni/diffusion/models/minimax_h3/vae.py:
    # 479 at vllm-omni 0.34.0), which is torch_tpu's TpuDeviceModule on TPU.
    # encode_image and encode_video reseed the keyframe encode with
    # `with self.device_module.device(device): self.device_module.manual_seed(...)`
    # (vae.py:977-978, :1146-1147).
    #
    # Problem on TPU: TpuDeviceModule.device is _DeviceContext, marked
    # internal_or_experimental(strict=True) for torch>=2.11, so the call raises
    # "RuntimeError: _DeviceContext is internal to TorchTPU and can only be
    # called by the PyTorch framework (torch and torch_tpu). Use
    # torch.accelerator.device_index instead." on FL2VA / Ref2VA tasks.
    #
    # Fix: on TPU, device_module reads as a view whose device() is
    # torch.accelerator.device_index(index) and whose other attributes are
    # TpuDeviceModule's. Other accelerators get the stored module unchanged.
    # -------------------------------------------------------------------------
    target = pipeline if pipeline is not None else _loaded_module(VAE_MODULE)
    cls = getattr(target, "MiniMaxH3VideoVAE", None)
    if cls is None:
        if pipeline is not None or _loaded_module(PIPELINE_MODULE) is not None:
            logger.warning(
                "minimax_h3 patch skipped: patch_video_vae_device_module: "
                "MiniMaxH3VideoVAE not found"
            )
        else:
            logger.debug(
                "Skipping MiniMax-H3 video VAE device_module patch: %s is not loaded.",
                VAE_MODULE,
            )
        return False
    if isinstance(cls.__dict__.get("device_module"), _VideoVAEDeviceModule):
        return False
    cls._tpu_orig_device_module = cls.__dict__.get("device_module")
    cls.device_module = _VideoVAEDeviceModule()
    logger.info("minimax_h3 patch installed: patch_video_vae_device_module")
    return True


# -----------------------------------------------------------------------------
# Indexed modulation (DiT AdaLN) PyTorch reference.
# -----------------------------------------------------------------------------


def indexed_scale_shift_reference(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Upstream CPU path of ``indexed_scale_shift_`` (updates ``x`` in place)."""
    x.copy_(
        (
            x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
        ).to(x.dtype)
    )
    return x


def indexed_gate_reference(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Upstream CPU path of ``indexed_gate``."""
    return (x + gate.index_select(0, indices) * other).to(x.dtype)


def rms_norm_indexed_scale_shift_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Upstream CPU path of ``rms_norm_indexed_scale_shift``."""
    input_dtype = x.dtype
    normalized = x.float()
    variance = normalized.pow(2).mean(-1, keepdim=True)
    normalized = normalized * torch.rsqrt(variance + eps)
    normalized = (weight.float() * normalized).to(input_dtype)
    return (
        normalized * (1.0 + scale.index_select(0, indices))
        + shift.index_select(0, indices)
    ).to(input_dtype)


def indexed_gate_rms_norm_scale_shift_reference(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream CPU path of ``indexed_gate_rms_norm_scale_shift``."""
    input_dtype = residual.dtype
    residual_out = (residual + gate.index_select(0, indices) * branch).to(input_dtype)
    normalized = residual_out.float()
    variance = normalized.pow(2).mean(-1, keepdim=True)
    normalized = normalized * torch.rsqrt(variance + eps)
    normalized = (weight.float() * normalized).to(input_dtype)
    modulated_out = (
        normalized * (1.0 + scale.index_select(0, indices))
        + shift.index_select(0, indices)
    ).to(input_dtype)
    return residual_out, modulated_out


# (public name, PyTorch reference, name of the tensor upstream dispatches on)
INDEXED_MODULATION_FUNCTIONS = (
    ("indexed_scale_shift_", indexed_scale_shift_reference, "x"),
    ("indexed_gate", indexed_gate_reference, "x"),
    ("rms_norm_indexed_scale_shift", rms_norm_indexed_scale_shift_reference, "x"),
    (
        "indexed_gate_rms_norm_scale_shift",
        indexed_gate_rms_norm_scale_shift_reference,
        "residual",
    ),
)


def _triton_available() -> bool:
    try:
        from vllm.triton_utils import HAS_TRITON
    except ImportError:
        return False
    return bool(HAS_TRITON)


def upstream_handles_device(tensor: torch.Tensor) -> bool:
    """Whether upstream indexed modulation can run on ``tensor``'s device.

    True on CPU (upstream's own PyTorch path) and on non-TPU devices when
    vLLM found Triton.
    """
    if tensor.is_cpu:
        return True
    return tensor.device.type != "tpu" and _triton_available()


def _indexed_modulation_wrapper(
    original: Callable[..., Any],
    reference: Callable[..., Any],
    dispatch_arg: str,
) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tensor = args[0] if args else kwargs[dispatch_arg]
        if upstream_handles_device(tensor):
            return original(*args, **kwargs)
        return reference(*args, **kwargs)

    wrapper._tpu_reference = reference
    return wrapper


def patch_indexed_modulation() -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once
    # vllm-project/vllm-omni#12484 is merged and
    # the vllm-omni pin includes it.
    #
    # Upstream: vllm_omni/diffusion/layers/indexed_modulation.py:8 at vllm-omni
    # 0.34.0 imports `from vllm.triton_utils import tl, triton`, which is
    # vLLM's TritonPlaceholder when Triton is unavailable. Its four public
    # functions (indexed_scale_shift_, indexed_gate,
    # rms_norm_indexed_scale_shift, indexed_gate_rms_norm_scale_shift at :176,
    # :209, :243, :284) take their PyTorch reference only under `if x.is_cpu:`
    # / `if residual.is_cpu:` (:183, :216, :252, :295) and otherwise launch
    # Triton kernels (:203, :237, :278, :331).
    #
    # Problem on TPU: the first DiT block fails with
    # "AttributeError: module 'triton' has no attribute 'next_power_of_2'".
    #
    # Fix: wrap each function so CPU tensors and Triton-capable devices call
    # the original while TPU / non-Triton devices run a copy of upstream's CPU
    # path, expression by expression. Rebind minimax_h3_blocks (:33-37),
    # minimax_h3_transformer (:40), and every other loaded vllm_omni module
    # holding an original.
    # -------------------------------------------------------------------------
    module = _loaded_module(INDEXED_MODULATION_MODULE)
    if module is None:
        if _loaded_module(PIPELINE_MODULE) is not None:
            logger.warning(
                "minimax_h3 patch skipped: patch_indexed_modulation: %s is not loaded",
                INDEXED_MODULATION_MODULE,
            )
        else:
            logger.debug(
                "Skipping indexed modulation TPU patch: %s is not loaded.",
                INDEXED_MODULATION_MODULE,
            )
        return False

    newly_installed = False
    rebound = False
    for name, reference, dispatch_arg in INDEXED_MODULATION_FUNCTIONS:
        marker = f"_tpu_orig_{name}"
        original = getattr(module, marker, None)
        if original is None:
            original = getattr(module, name, None)
            if not callable(original):
                logger.warning(
                    "minimax_h3 patch skipped: patch_indexed_modulation: "
                    "%s is not callable on %s",
                    name,
                    INDEXED_MODULATION_MODULE,
                )
                continue
            setattr(module, marker, original)
            setattr(
                module,
                name,
                _indexed_modulation_wrapper(original, reference, dispatch_arg),
            )
            newly_installed = True
        wrapper = getattr(module, name)
        rebound = (
            _rebind_vllm_omni_importers(
                name,
                original,
                wrapper,
                exclude=module,
                priority_modules=INDEXED_MODULATION_IMPORTERS,
            )
            or rebound
        )
    if newly_installed:
        logger.info("minimax_h3 patch installed: patch_indexed_modulation")
    return newly_installed or rebound
