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
"""XLA compiler options for the Wan2.2 transformer only.

Off unless ``VLLM_OMNI_TPU_WAN_DIT_OPT_LEVEL`` or
``VLLM_OMNI_TPU_WAN_DIT_VMEM_KIB`` is set. A larger scoped VMEM limit and O2 let
XLA fuse and tile the wide DiT matmuls better, but they must not reach the VAE and
the scheduler. torch_tpu compiles deferred ops when they are flushed, so the
inputs are flushed before the options are set and the outputs before they are
reset.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
from torch.utils._pytree import tree_leaves
from vllm_torchtpu.envs import env_int, env_with_choices
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

OPT_LEVEL_ENV = "VLLM_OMNI_TPU_WAN_DIT_OPT_LEVEL"
VMEM_KIB_ENV = "VLLM_OMNI_TPU_WAN_DIT_VMEM_KIB"
_PATCHED = "_tpu_wan_dit_compiler_options_patched"


def _compiler_options() -> dict[str, str]:
    options = {}
    opt_level = env_with_choices(OPT_LEVEL_ENV, None, ["O1", "O2", "O3"])()
    if opt_level:
        options["xla_optimization_level"] = opt_level
    vmem_kib = env_int(VMEM_KIB_ENV, 0)()
    if vmem_kib < 0:
        raise ValueError(f"{VMEM_KIB_ENV} must be positive, got {vmem_kib}")
    if vmem_kib:
        options["xla_tpu_scoped_vmem_limit_kib"] = str(vmem_kib)
    return options


def _tpu_tensors(tree: Any) -> list[torch.Tensor]:
    return [
        x
        for x in tree_leaves(tree)
        if isinstance(x, torch.Tensor) and x.device.type == "tpu"
    ]


def patch_wan_dit_compiler_options() -> None:
    """Compile ``WanTransformer3DModel.forward`` with the options that are set."""
    options = _compiler_options()
    if not options:
        return
    from torch.tpu.compiler import custom_compiler_options
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )

    orig_forward = WanTransformer3DModel.forward
    if getattr(orig_forward, _PATCHED, False):
        return

    @functools.wraps(orig_forward)
    def _forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        inputs = _tpu_tensors((args, kwargs))
        if not inputs:
            return orig_forward(self, *args, **kwargs)
        synchronize_tensors(inputs, wait=False)
        with custom_compiler_options(options):
            out = orig_forward(self, *args, **kwargs)
            # IntermediateTensors, the output under pipeline parallelism, is not a
            # pytree.
            outputs = _tpu_tensors(getattr(out, "tensors", out))
            synchronize_tensors(outputs, wait=False)
        return out

    setattr(_forward, _PATCHED, True)
    WanTransformer3DModel.forward = _forward
    logger.info("Applied TPU patch: Wan DiT compiler options %s.", options)
