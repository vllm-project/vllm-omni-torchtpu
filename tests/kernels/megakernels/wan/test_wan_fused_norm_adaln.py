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
"""Unit tests for single-pass D-minor Pallas LayerNorm."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm_omni_torchtpu.kernels.megakernels.wan.wan_norm_adaln import (
    wan_layer_norm_adaln,
)


def _cpu_arr(t: torch.Tensor) -> jax.Array:
    dev = jax.local_devices(backend="cpu")[0]
    if t.dtype == torch.bfloat16:
        arr = jnp.asarray(t.float().numpy(), dtype=jnp.bfloat16)
    else:
        arr = jnp.asarray(t.numpy(), dtype=jnp.float32)
    return jax.device_put(arr, dev)


def _to_torch(arr: jax.Array, dtype: torch.dtype) -> torch.Tensor:
    out = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))
    return out.to(dtype)


@pytest.mark.parametrize(
    ("batch", "seq_len", "dim"),
    [(1, 512, 512), (1, 100, 256)],
)
def test_wan_layernorm_kernel_cpu_interpret_parity(
    batch: int, seq_len: int, dim: int
) -> None:
    torch.manual_seed(1)
    x = torch.randn(batch, seq_len, dim, dtype=torch.bfloat16) * 2.0
    weight = torch.randn(dim, dtype=torch.float32) * 0.5 + 1.0
    bias = torch.randn(dim, dtype=torch.float32) * 0.2
    eps = 1e-6

    ref = F.layer_norm(x.float(), (dim,), weight.float(), bias.float(), eps).to(
        torch.bfloat16
    )
    out = _to_torch(
        wan_layer_norm_adaln(
            _cpu_arr(x),
            _cpu_arr(weight),
            _cpu_arr(bias),
            eps=eps,
            has_adaln=False,
            has_weight=True,
            has_bias=True,
            block_rows=64,
            sub_rows=16,
            chunk_c=128,
            interpret=True,
        ),
        torch.bfloat16,
    )
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=2e-2)


def test_wan_layernorm_lowering_layout_constraint_and_no_partition_id() -> None:
    x_spec = jax.ShapeDtypeStruct((1, 512, 512), jnp.bfloat16)
    w_spec = jax.ShapeDtypeStruct((512,), jnp.float32)
    b_spec = jax.ShapeDtypeStruct((512,), jnp.float32)

    exported = jax.export.export(
        jax.jit(
            lambda a, b, c: wan_layer_norm_adaln(
                a,
                b,
                c,
                eps=1e-6,
                has_adaln=False,
                has_weight=True,
                has_bias=True,
                interpret=False,
            )
        ),
        platforms=["tpu"],
        disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")],
    )(x_spec, w_spec, b_spec)
    mlir = str(exported.mlir_module())
    assert "LayoutConstraint" in mlir
    assert "[2, 1, 0]" in mlir
    assert "tpu_custom_call" in mlir
    assert "stablehlo.partition_id" not in mlir
