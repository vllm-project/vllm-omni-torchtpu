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
"""Layout-preserving GroupNorm for every diffusion VAE on TPU.

TODO: Remove this module and its call in
``OmniTpuPlatform.apply_diffusion_model_patches`` once torch_tpu implements a
native ``PrivateUse1`` forward kernel or layout-preserving decomposition for
``aten::native_group_norm``.

Problem: torch_tpu has no ``PrivateUse1`` forward kernel for
  ``aten::native_group_norm``, so PyTorch falls through to
  ``at::native::math_group_norm``, which reshapes ``(N, C, H, W)`` to
  ``(N, G, (C/G)*H*W)``. On TPU v7x every ``Conv2d`` output is in
  channel-minor ``{1, 2, 3, 0}`` layout, so flattening ``C/G`` into the
  spatial axes forces XLA to emit large 1-D reshapes, broadcast
  materializations and SparseCore layout copies for every GroupNorm, in any
  model.
Fix: compute per-channel spatial statistics over ``dims=(2, ..., ndim-1)``
  in native N-D layout, reshape only the tiny ``(N, C)`` summary vector to
  ``(N, G, C // G)`` for the group reduction, expand back without
  ``repeat_interleave``, compute centered variance in native N-D layout,
  and apply pre-fused f32 scale/shift in a single N-D FMA.
Scope: ``OmniTpuPlatform.apply_diffusion_model_patches`` calls
  ``install_vae_group_norm`` once per pipeline after vLLM-Omni builds it, the
  same place ROCm swaps in AITER GroupNorm. Every ``nn.GroupNorm`` under
  ``model.vae`` (encoder and decoder) gets the N-D forward, so FLUX.1, FLUX.2,
  Z-Image and tiled or distributed VAE decode all take it. Modules and
  state-dict keys are unchanged; only the instance ``forward`` is rebound.
  GroupNorm subclasses with their own ``forward`` are left alone.
"""

from __future__ import annotations

import types

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_GROUP_NORM_PATCHED = "_tpu_group_norm_patched"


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


def _tpu_group_norm_forward(
    self: torch.nn.GroupNorm, input: torch.Tensor
) -> torch.Tensor:
    if (
        not _is_tpu_tensor(input)
        or input.ndim < 3
        or input.numel() == 0
        or input.shape[1] != self.num_channels
        or self.num_groups <= 0
        or self.num_channels % self.num_groups != 0
        or input.dtype == torch.float64
        or torch.is_autocast_enabled(input.device.type)
        or (
            torch.is_grad_enabled()
            and (
                input.requires_grad
                or (self.weight is not None and self.weight.requires_grad)
                or (self.bias is not None and self.bias.requires_grad)
            )
        )
    ):
        return torch.nn.GroupNorm.forward(self, input)
    return tpu_group_norm_nd(
        input,
        self.num_groups,
        self.weight,
        self.bias,
        float(self.eps),
    )


setattr(_tpu_group_norm_forward, _GROUP_NORM_PATCHED, True)


def install_group_norm_forward(root: torch.nn.Module) -> int:
    """Rebind every plain ``nn.GroupNorm`` under ``root`` to the N-D forward.

    Returns the number of modules newly patched; already patched modules and
    GroupNorm subclasses that define their own ``forward`` are skipped.
    """
    patched = 0
    for module in root.modules():
        if not isinstance(module, torch.nn.GroupNorm):
            continue
        if "forward" in module.__dict__:
            continue
        if type(module).forward is not torch.nn.GroupNorm.forward:
            continue
        module.forward = types.MethodType(_tpu_group_norm_forward, module)
        patched += 1
    return patched


def install_vae_group_norm(model: torch.nn.Module) -> int:
    """Install the N-D GroupNorm forward on the pipeline's VAE, if it has one."""
    vae = getattr(model, "vae", None)
    if not isinstance(vae, torch.nn.Module):
        return 0
    patched = install_group_norm_forward(vae)
    if patched:
        logger.info(
            "Applied TPU patch: layout-preserving GroupNorm on %d VAE modules (%s).",
            patched,
            type(vae).__name__,
        )
    return patched
