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
"""Opt-in wiring for the Wan2.2 FFN megakernel (``VLLM_OMNI_TPU_WAN_MK_FFN=1``).

Off by default and math-exact (BF16 inputs/weights, FP32 accumulation, exact
FP32 tanh-GELU). Routes ``WanTransformerBlock``'s
``norm3 -> ffn -> * gate + hidden`` through one ``pallas.jax_op`` via deferring
``norm3``/``ffn`` stand-ins (composes with ``wan_block_boundary`` and existing
norm patches): M-outer Pallas fused ``LN3 + AdaLN3 -> W_up -> exact GELU``
(single ``x`` HBM read, no normalized activation round-trip) + N-outer Pallas
``wan_ffn_dn_v2``. Releases the original ``(N, K)`` HBM weight after one-time
packing so weights are not duplicated.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_MK_FFN_ENV = "VLLM_OMNI_TPU_WAN_MK_FFN"
_PATCHED = "_tpu_wan_mk_ffn_patched"
_INSTALLED = "_tpu_wan_mk_ffn_installed"


class _PendingFfn:
    """``ffn(norm3(x))`` not yet computed; resolved by ``x + pending * gate``."""

    def __init__(self, run: Any, x: torch.Tensor) -> None:
        self._run = run
        self._x = x
        self._gate: torch.Tensor | None = None

    def __mul__(self, gate: torch.Tensor) -> _PendingFfn:
        if self._gate is not None:
            raise RuntimeError(f"{WAN_MK_FFN_ENV}: FFN output was gated twice.")
        self._gate = gate
        return self

    def __radd__(self, x: torch.Tensor) -> torch.Tensor:
        if x is not self._x or self._gate is None:
            raise RuntimeError(
                f"{WAN_MK_FFN_ENV}: the block forward is not "
                "`hidden + ffn(norm3(hidden, scale, shift)) * gate`; unset "
                f"{WAN_MK_FFN_ENV} for this model."
            )
        return self._run(x, self._gate)


def _ffn_config() -> Any:
    """Kernel config the Wan2.2 pixels were verified with.

    The kernel defaults to the two-pass norm variance; the one-pass form rounds
    differently, so switching it changes the generated video.
    """
    from vllm_omni_torchtpu.kernels.megakernels.wan.ffn_nouter_v2 import (
        DEFAULT_NOUTER_V2_CONFIG,
    )

    return dataclasses.replace(DEFAULT_NOUTER_V2_CONFIG, one_pass_norm=True)


def _install_ffn(block: Any, *, cfg: Any) -> None:
    """Replaces ``block.norm3`` / ``block.ffn`` forwards with deferring ones."""
    from vllm_omni_torchtpu.kernels.megakernels.wan import wan_kn_tile_pack

    norm3, ffn = block.norm3, block.ffn
    up, dn = ffn.net_0.proj, ffn.net_2
    orig_norm3, orig_ffn = norm3.forward, ffn.forward
    eps = float(norm3.eps)
    pending: dict[str, Any] = {}
    req_bm = max(cfg.bm_up, cfg.bm_dn)

    def _supported(x: Any) -> bool:
        return (
            isinstance(x, torch.Tensor)
            and x.device.type == "tpu"
            and x.ndim == 3
            and x.dtype == torch.bfloat16
            and x.shape[1] % req_bm == 0
            and up.bias is not None
            and dn.bias is not None
            and getattr(up, "tp_size", 1) == 1
            and getattr(dn, "tp_size", 1) == 1
            and not torch.compiler.is_compiling()
        )

    def _run(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        scale, shift = pending.pop("mod")
        from vllm_omni_torchtpu.kernels.megakernels.wan.ffn_nouter_v2 import (
            wan_ffn_nouter_v2_op,
        )

        w_up = wan_kn_tile_pack.packed_weight(
            up, cfg.bn_up, chunk_axis="n", replace=True
        )
        w_dn = wan_kn_tile_pack.packed_weight_subchunks(
            dn, cfg.bn_dn, cfg.sub_n_dn, replace=True
        )
        op = wan_ffn_nouter_v2_op(cfg)
        return op(x, scale, shift, gate, w_up, up.bias, w_dn, dn.bias, eps)

    def _norm3_forward(
        x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> Any:
        if not _supported(x):
            pending.pop("mod", None)
            return orig_norm3(x, scale, shift)
        pending["mod"] = (scale, shift)
        pending["x"] = x
        return x

    def _ffn_forward(x: torch.Tensor) -> Any:
        if "mod" not in pending or x is not pending.pop("x", None):
            return orig_ffn(x)
        return _PendingFfn(_run, x)

    norm3.forward = _norm3_forward
    ffn.forward = _ffn_forward
    setattr(block, _INSTALLED, True)


def patch_wan_ffn_megakernel() -> None:
    """Applies the opt-in Wan2.2 FFN megakernel patch."""
    if not env_bool(WAN_MK_FFN_ENV, False)():
        return

    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformerBlock,
    )

    if getattr(WanTransformerBlock.forward, _PATCHED, False):
        return

    cfg = _ffn_config()
    orig_forward = WanTransformerBlock.forward

    def _mk_ffn_block_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not getattr(self, _INSTALLED, False):
            _install_ffn(self, cfg=cfg)
        return orig_forward(self, *args, **kwargs)

    setattr(_mk_ffn_block_forward, _PATCHED, True)
    WanTransformerBlock.forward = _mk_ffn_block_forward
    logger.info("Applied TPU patch: %s (%s).", WAN_MK_FFN_ENV, cfg)
