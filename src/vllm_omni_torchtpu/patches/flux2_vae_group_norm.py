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
"""TPU runtime patch for FLUX.2 VAE decoder GroupNorm.

TODO: Remove this module and its call site in
``apply_omni_model_specific_patches`` once torch_tpu implements a native
``PrivateUse1`` forward kernel or layout-preserving decomposition for
``aten::native_group_norm``.

Problem: torch_tpu has no ``PrivateUse1`` forward kernel for
  ``aten::native_group_norm``, so PyTorch falls through to
  ``at::native::math_group_norm``, which reshapes ``(N, C, H, W)`` to
  ``(N, G, (C/G)*H*W)``. On TPU v7x every ``Conv2d`` output is in
  channel-minor ``{1, 2, 3, 0}`` layout, so flattening ``C/G`` into the
  spatial axes forces XLA to emit massive 1-D reshapes, broadcast
  materializations, and SparseCore layout copies across the 30 GroupNorms
  in ``AutoencoderKLFlux2.decoder``.
Fix: compute per-channel spatial statistics over ``dims=(2, ..., ndim-1)``
  in native N-D layout, reshape only the tiny ``(N, C)`` summary vector to
  ``(N, G, C // G)`` for the group reduction, expand back without
  ``repeat_interleave``, compute centered variance in native N-D layout,
  and apply pre-fused f32 scale/shift in a single N-D FMA.
Scope: wraps ``diffusers.models.autoencoders.autoencoder_kl_flux2``
  ``AutoencoderKLFlux2.decode`` to lazily bind the forward onto
  ``torch.nn.GroupNorm`` modules inside ``self.decoder`` on first decode,
  covering VAE instances constructed before
  ``apply_omni_model_specific_patches`` runs. Distributed tile/patch decode
  (Flux2Pipeline, and Flux2KleinPipeline after vllm-omni#7464) is not
  covered. Leaves encoder GroupNorms, global ``nn.GroupNorm`` /
  ``F.group_norm``, and other models untouched.
"""

from __future__ import annotations

import functools
import types
import weakref
from collections.abc import Callable
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_FLUX2_VAE_GN_PATCHED = "_tpu_flux2_vae_group_norm_patched"
_ORIG_DECODE_ATTR = "_tpu_flux2_vae_group_norm_orig_decode"
_HAD_OWN_DECODE_ATTR = "_tpu_flux2_vae_group_norm_had_own_decode"
_DECODER_GN_PATCHED = "_tpu_decoder_group_norm_patched"
_GROUP_NORM_PATCHED = "_tpu_group_norm_patched"
_ORIG_FORWARD_ATTR = "_tpu_group_norm_orig_forward"
_HAD_OWN_FORWARD_ATTR = "_tpu_group_norm_had_own_forward"

_PATCHED_CLASSES: list[type[Any]] = []
_PATCHED_DECODERS: weakref.WeakSet[torch.nn.Module] = weakref.WeakSet()


def _is_tpu_tensor(x: torch.Tensor) -> bool:
    return x.device.type == "tpu"


def tpu_group_norm_nd(
    x: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Layout-preserving N-D GroupNorm (ndim >= 3) with f32 statistics.

    Never reshapes the activation tensor ``x`` (keeps native 4-D NCHW / TPU
    ``{1,2,3,0}`` channel-minor layout intact). Works for both 4-D ResNet
    activations ``(N, C, H, W)`` and 3-D mid-block attention activations
    ``(N, C, L)``.
    """
    orig_dtype = x.dtype
    n, c = x.shape[0], x.shape[1]
    channels_per_group = c // num_groups
    spatial_dims = tuple(range(2, x.ndim))
    view_shape = (n, c) + (1,) * (x.ndim - 2)

    # Pass 1: spatial mean per channel -> tiny (N, C) vector, then group mean.
    # Call x.float() locally per pass so XLA fuses bf16->f32 into consumers
    # rather than materializing a full f32 activation buffer in HBM.
    ch_mean = x.float().mean(dim=spatial_dims)
    g_mean = ch_mean.reshape(n, num_groups, channels_per_group).mean(dim=2)
    mean_c = (
        g_mean.unsqueeze(-1).expand(n, num_groups, channels_per_group).reshape(n, c)
    )

    # Pass 2: centered variance per channel in native N-D layout -> group var.
    centered = x.float() - mean_c.view(view_shape)
    ch_var = (centered * centered).mean(dim=spatial_dims)
    g_var = ch_var.reshape(n, num_groups, channels_per_group).mean(dim=2)
    g_rstd = torch.rsqrt(g_var + float(eps))
    rstd_c = (
        g_rstd.unsqueeze(-1).expand(n, num_groups, channels_per_group).reshape(n, c)
    )

    # Pre-fuse affine weight/bias on tiny (N, C) vectors in f32.
    scale = rstd_c * weight.float() if weight is not None else rstd_c
    shift = -mean_c * scale
    if bias is not None:
        shift = shift + bias.float()

    # Single N-D FMA in native layout (fuses into subsequent SiLU on TPU).
    out = x.float() * scale.view(view_shape) + shift.view(view_shape)
    return out.to(orig_dtype)


def _make_tpu_group_norm_forward(
    orig_forward: Callable[[torch.Tensor], torch.Tensor],
    *,
    require_tpu: bool = True,
) -> Callable[[torch.nn.GroupNorm, torch.Tensor], torch.Tensor]:
    def _tpu_group_norm_forward(
        self: torch.nn.GroupNorm, input: torch.Tensor
    ) -> torch.Tensor:
        if (
            (require_tpu and not _is_tpu_tensor(input))
            or input.ndim < 3
            or input.numel() == 0
            or input.shape[1] != self.num_channels
            or self.num_groups <= 0
            or self.num_channels % self.num_groups != 0
            or input.dtype == torch.float64
            or (
                torch.is_grad_enabled()
                and (
                    input.requires_grad
                    or (self.weight is not None and self.weight.requires_grad)
                    or (self.bias is not None and self.bias.requires_grad)
                )
            )
        ):
            return orig_forward(input)
        return tpu_group_norm_nd(
            input,
            self.num_groups,
            self.weight,
            self.bias,
            float(self.eps),
        )

    return _tpu_group_norm_forward


def install_decoder_group_norm_patch(
    decoder: torch.nn.Module,
    *,
    require_tpu: bool = True,
) -> int:
    """Bind layout-preserving GroupNorm forwards onto decoder GroupNorms."""
    if getattr(decoder, _DECODER_GN_PATCHED, False):
        return 0
    patched_count = 0
    for module in decoder.modules():
        if not isinstance(module, torch.nn.GroupNorm):
            continue
        if getattr(module.forward, _GROUP_NORM_PATCHED, False):
            continue
        had_own = "forward" in module.__dict__
        orig_forward = module.__dict__["forward"] if had_own else module.forward
        fn = _make_tpu_group_norm_forward(orig_forward, require_tpu=require_tpu)
        setattr(fn, _GROUP_NORM_PATCHED, True)
        setattr(fn, _ORIG_FORWARD_ATTR, orig_forward)
        setattr(fn, _HAD_OWN_FORWARD_ATTR, had_own)
        module.forward = types.MethodType(fn, module)
        patched_count += 1
    setattr(decoder, _DECODER_GN_PATCHED, True)
    _PATCHED_DECODERS.add(decoder)
    return patched_count


def _wrap_decode(cls: type[Any], *, require_tpu: bool = True) -> bool:
    """Wrap ``cls.decode`` to lazily patch ``self.decoder`` GroupNorms."""
    cur_decode = cls.decode
    if getattr(cur_decode, _FLUX2_VAE_GN_PATCHED, False):
        return False
    had_own = "decode" in cls.__dict__
    orig_decode = cls.__dict__["decode"] if had_own else cur_decode

    @functools.wraps(orig_decode)
    def _patched_decode(self: Any, *args: Any, **kwargs: Any) -> Any:
        decoder = getattr(self, "decoder", None)
        if decoder is not None and not getattr(decoder, _DECODER_GN_PATCHED, False):
            install_decoder_group_norm_patch(decoder, require_tpu=require_tpu)
        return orig_decode(self, *args, **kwargs)

    setattr(_patched_decode, _FLUX2_VAE_GN_PATCHED, True)
    setattr(_patched_decode, _ORIG_DECODE_ATTR, orig_decode)
    setattr(_patched_decode, _HAD_OWN_DECODE_ATTR, had_own)
    cls.decode = _patched_decode
    if cls not in _PATCHED_CLASSES:
        _PATCHED_CLASSES.append(cls)
    return True


def patch_flux2_vae_group_norm(*, require_tpu: bool = True) -> bool:
    """Patch FLUX.2 VAE decode to run layout-preserving TPU GroupNorm."""
    try:
        from diffusers.models.autoencoders.autoencoder_kl_flux2 import (
            AutoencoderKLFlux2,
        )
    except ImportError:
        logger.debug(
            "Skipping FLUX.2 VAE GroupNorm patch: AutoencoderKLFlux2 is unavailable."
        )
        return False

    patched = _wrap_decode(AutoencoderKLFlux2, require_tpu=require_tpu)
    if patched:
        logger.info(
            "Applied TPU patch: layout-preserving GroupNorm for FLUX.2 VAE decoder."
        )
    return patched


def restore_flux2_vae_group_norm() -> None:
    """Restore FLUX.2 VAE ``decode`` and decoder GroupNorms patched here."""
    classes: list[type[Any]] = list(_PATCHED_CLASSES)
    _PATCHED_CLASSES.clear()

    try:
        from diffusers.models.autoencoders.autoencoder_kl_flux2 import (
            AutoencoderKLFlux2,
        )

        if AutoencoderKLFlux2 not in classes:
            classes.append(AutoencoderKLFlux2)
    except ImportError:
        logger.debug("AutoencoderKLFlux2 unavailable during GroupNorm restore.")

    for cls in classes:
        own_decode = cls.__dict__.get("decode")
        if own_decode is None or not getattr(own_decode, _FLUX2_VAE_GN_PATCHED, False):
            continue
        orig_decode = getattr(own_decode, _ORIG_DECODE_ATTR)
        had_own = getattr(own_decode, _HAD_OWN_DECODE_ATTR, True)
        if had_own:
            cls.decode = orig_decode
        else:
            delattr(cls, "decode")

    decoders = list(_PATCHED_DECODERS)
    _PATCHED_DECODERS.clear()
    for decoder in decoders:
        for module in decoder.modules():
            if not isinstance(module, torch.nn.GroupNorm):
                continue
            own_forward = module.__dict__.get("forward")
            if own_forward is None:
                continue
            func = getattr(own_forward, "__func__", own_forward)
            if not getattr(func, _GROUP_NORM_PATCHED, False):
                continue
            if getattr(func, _HAD_OWN_FORWARD_ATTR, False):
                module.__dict__["forward"] = getattr(func, _ORIG_FORWARD_ATTR)
            else:
                module.__dict__.pop("forward", None)
        decoder.__dict__.pop(_DECODER_GN_PATCHED, None)
