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
"""Zero-padding ``block_q`` search for the Wan2.2 Splash kernels.

Same VMEM and cost models as ``block_sizes``, with an opt-in search over
``block_q`` values that leave no padded query rows:

- ``VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD=1``: in ``fixedm`` mode, searches
  ``spec.num_lanes``-aligned (128) ``block_q`` up to physical VMEM (less
  reserve), selecting ``block_q=4736`` on 75,600 / 75,776 / 37,888 tokens.

Used only by ``wan_splash_kernel``; every other caller uses ``block_sizes``.
"""

import dataclasses
import logging
import math
import os

from vllm_omni_torchtpu.kernels.diffusion_attention.block_sizes import (
    _FIXED_M_KERNEL_MODES,
    _FIXED_M_VMEM_FRACTION,
    _VMEM_RESERVE_BYTES,
    TpuSpec,
    detect_spec,
    score_tile_bytes,
    tile_grid_cost,
    vmem_footprint_bytes,
)

_logger = logging.getLogger(__name__)


_FIXED_M_ZERO_PAD_VMEM_FRACTION: dict[int, float] = {6: 0.4, 7: 0.75}

ATTN_ZERO_Q_PAD_ENV = "VLLM_OMNI_TPU_ATTN_ZERO_Q_PAD"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _vmem_max_block_q(
    seq_len: int,
    block_kv_compute: int,
    block_kv: int,
    head_dim: int,
    bytes_per_element: int,
    spec: TpuSpec,
    *,
    step: int,
) -> int:
    """Largest block_q (multiple of ``step``, <= seq_len) that fits VMEM."""
    budget = int(spec.vmem_bytes * spec.usable_vmem_fraction)
    hard_limit = spec.vmem_bytes - _VMEM_RESERVE_BYTES
    best = step
    block_q = step
    while block_q <= seq_len:
        fits = (
            score_tile_bytes(
                block_q, block_kv_compute, head_dim, block_kv, bytes_per_element
            )
            <= budget
            and vmem_footprint_bytes(block_q, block_kv_compute, head_dim, block_kv)
            <= hard_limit
        )
        if not fits:
            break
        best = block_q
        block_q += step
    return best


def _search_block_q(
    seq_len: int,
    block_kv_compute: int,
    block_kv: int,
    head_dim: int,
    bytes_per_element: int,
    spec: TpuSpec,
    kv_seq_len: int | None = None,
    *,
    step: int | None = None,
) -> int:
    """Cost-model search for block_q over the VMEM-feasible range."""
    kv_seq = kv_seq_len if kv_seq_len is not None else seq_len
    stride = step if step is not None else spec.mxu_dim
    vmem_max = _vmem_max_block_q(
        seq_len,
        block_kv_compute,
        block_kv,
        head_dim,
        bytes_per_element,
        spec,
        step=stride,
    )
    candidates = [
        bq for bq in range(stride, vmem_max + 1, stride) if math.ceil(seq_len / bq) >= 2
    ]
    if not candidates:
        candidates = [seq_len]
    return min(
        candidates,
        key=lambda bq: (
            tile_grid_cost(seq_len, kv_seq, bq, block_kv, spec),
            math.ceil(seq_len / bq) * bq,
            -bq,
        ),
    )


def autotune_block_sizes(
    seq_len: int,
    head_dim: int = 128,
    bytes_per_element: int = 2,
    spec: TpuSpec | None = None,
    kv_seq_len: int | None = None,
    kernel_mode: str = "online",
    *,
    zero_q_pad: bool | None = None,
    block_q_override: int | None = None,
) -> dict[str, int]:
    """Derives custom-splash block sizes for a sequence length."""
    if spec is None:
        spec = detect_spec()
    kv_seq = kv_seq_len if kv_seq_len is not None else seq_len

    use_zero_q_pad = (
        _env_flag(ATTN_ZERO_Q_PAD_ENV) if zero_q_pad is None else bool(zero_q_pad)
    )
    bq_override = block_q_override

    block_kv = min(spec.safe_kv_block, kv_seq)
    block_kv_compute = block_kv

    if kernel_mode in _FIXED_M_KERNEL_MODES and bq_override is not None:
        if bq_override % spec.num_lanes != 0 and bq_override < seq_len:
            raise ValueError(
                f"block_q_override={bq_override} must be divisible by "
                f"num_lanes={spec.num_lanes}"
            )
        clamped_bq = min(bq_override, seq_len)
        hard_limit = spec.vmem_bytes - _VMEM_RESERVE_BYTES
        if (
            vmem_footprint_bytes(clamped_bq, block_kv_compute, head_dim, block_kv)
            <= hard_limit
        ):
            return {
                "block_q": clamped_bq,
                "block_kv": block_kv,
                "block_kv_compute": block_kv_compute,
            }
        _logger.warning(
            "block_q_override=%d exceeds VMEM (%d MiB limit); "
            "falling back to autotuner.",
            bq_override,
            hard_limit // 2**20,
        )

    if kernel_mode in _FIXED_M_KERNEL_MODES:
        fraction_map = (
            _FIXED_M_ZERO_PAD_VMEM_FRACTION
            if use_zero_q_pad
            else _FIXED_M_VMEM_FRACTION
        )
        fixed_m_fraction = fraction_map.get(spec.generation)
        if fixed_m_fraction is not None:
            spec = dataclasses.replace(
                spec,
                usable_vmem_fraction=min(spec.usable_vmem_fraction, fixed_m_fraction),
            )

    step = (
        spec.num_lanes
        if (kernel_mode in _FIXED_M_KERNEL_MODES and use_zero_q_pad)
        else spec.mxu_dim
    )
    block_q = _search_block_q(
        seq_len,
        block_kv_compute,
        block_kv,
        head_dim,
        bytes_per_element,
        spec,
        kv_seq_len=kv_seq,
        step=step,
    )

    return {
        "block_q": block_q,
        "block_kv": block_kv,
        "block_kv_compute": block_kv_compute,
    }
