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
"""Tests of ``oproj_uly_split`` on the two TensorCores of a chip."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_omni_torchtpu.kernels.megakernels.wan import oproj_uly_split as oproj

DIM = 1024


@pytest.mark.tpu_test
@pytest.mark.skipif(len(jax.devices()) < 2, reason="needs at least 2 JAX devices")
@pytest.mark.parametrize(
    ("seq_len", "weights_kn"),
    [(3 * 512, True), (5 * 256, False), (9 * 256, True), (128, True)],
)
def test_matches_projection_and_residual(seq_len, weights_kn):
    rng = np.random.default_rng(seq_len)

    def _bf16(*shape, std):
        return jnp.asarray(rng.normal(0.0, std, shape), jnp.bfloat16)

    # Device u holds the heads of half u, for the rows of both devices.
    attn = _bf16(2, 2, DIM // 2, seq_len, std=1.0)
    x = _bf16(2, seq_len, DIM, std=1.0)
    w, b, gate = _bf16(DIM, DIM, std=0.03), _bf16(DIM, std=0.1), _bf16(DIM, std=0.5)

    mesh = Mesh(np.array(jax.devices()[:2]), ("uly",))
    got = jax.jit(
        jax.shard_map(
            lambda a, r: oproj.oproj_uly_split(
                a[0],
                w if weights_kn else w.T,
                b,
                r[0],
                gate,
                weights_kn=weights_kn,
            )[None],
            mesh=mesh,
            in_specs=P("uly"),
            out_specs=P("uly"),
            check_vma=False,
        )
    )(attn, x)

    for u in range(2):
        rows = jnp.concatenate([attn[0, u], attn[1, u]]).T.astype(jnp.float32)
        want = (rows @ w.astype(jnp.float32)).astype(jnp.bfloat16) + b
        want = np.asarray(x[u] + want * gate, np.float32)
        # Rounding of the f32 sum can differ by one bf16 step.
        np.testing.assert_allclose(np.asarray(got[u], np.float32), want, atol=2e-2)


@pytest.mark.parametrize(
    ("attn_shape", "res_shape", "w_shape", "axis_size", "match"),
    [
        ((2, DIM // 2, 512), (512, DIM), (DIM, DIM), 1, "Ulysses size must be 2"),
        ((1, DIM // 2, 512), (512, DIM), (DIM, DIM), 2, "expected"),
        ((2, 256, 512), (512, 512), (512, 512), 2, "multiple of 512"),
        ((2, DIM // 2, 512), (256, DIM), (DIM, DIM), 2, "residual shape"),
        ((2, DIM // 2, 512), (512, DIM), (DIM, DIM // 2), 2, "w_o shape"),
        ((2, DIM // 2, 200), (200, DIM), (DIM, DIM), 2, "multiple of 128"),
    ],
)
def test_unsupported_shapes_raise(attn_shape, res_shape, w_shape, axis_size, match):
    if len(jax.devices()) < axis_size:
        pytest.skip(f"needs at least {axis_size} JAX devices")
    dim = res_shape[-1]
    mesh = Mesh(np.array(jax.devices()[:axis_size]), ("uly",))
    zeros = jnp.zeros((dim,), jnp.bfloat16)
    attn = jnp.zeros((axis_size, *attn_shape), jnp.bfloat16)
    res = jnp.zeros((axis_size, *res_shape), jnp.bfloat16)
    w = jnp.zeros(w_shape, jnp.bfloat16)
    with pytest.raises(ValueError, match=match):
        jax.jit(
            jax.shard_map(
                lambda a, r: oproj.oproj_uly_split(
                    a[0], w, zeros, r[0], zeros, weights_kn=True
                )[None],
                mesh=mesh,
                in_specs=P("uly"),
                out_specs=P("uly"),
                check_vma=False,
            )
        )(attn, res)
