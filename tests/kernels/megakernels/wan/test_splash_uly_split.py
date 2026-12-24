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
"""CPU tests of ``splash_uly_split``: block plan and kernel in interpret mode."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes as bs
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E, BlockSizes
from vllm_omni_torchtpu.kernels.megakernels.wan import splash_uly_split as splash

U, H, D = 2, 2, 16


def _attention_f64(q, k, v):
    """``(H, S_q, D)`` float64 attention with log2 scores."""
    scores = np.einsum("hqd,hkd->hqk", q, k, dtype=np.float64)
    w = np.exp2(scores - scores.max(-1, keepdims=True))
    return np.einsum("hqk,hkd->hqd", w / w.sum(-1, keepdims=True), v)


def _bf16(x):
    return np.asarray(jnp.asarray(x, jnp.bfloat16), np.float32)


@pytest.mark.parametrize(
    ("s_local", "kv_seq_len", "expected"),
    [
        # Wan2.2 720p, 81 frames: 37800 tokens per ring shard, padded to 37888.
        (18944, 37800, (4736, 2048, 9, (512, 424))),
        # 720p, 65 frames: 5120 would exceed VMEM, so search picks 3840 (4 * 3840).
        (15360, 30600, (3840, 2048, 7, (1024, 904))),
        # 18816 = 7 * 2688: filtered search finds the feasible divisor.
        (18816, None, (2688, 2048, 9, (384, 384))),
        # 1024x1024, 85 frames: 22528 = 8 * 2816.
        (22528, None, (2816, 2048, 11, (0, 0))),
        # 128 * 149 (prime): no MXU-wide Q tile divides the shard.
        (19072, None, None),
        # Not a multiple of the lane count.
        (18900, None, None),
        # A Ulysses shard without a single full KV block.
        (1024, None, None),
        # Padding reaches into the last full KV block.
        (18944, 36000, None),
    ],
)
def test_uly_split_plan(monkeypatch, s_local, kv_seq_len, expected):
    monkeypatch.setattr(splash, "detect_spec", lambda: bs.V7_SPEC)
    plan = splash.uly_split_plan(s_local, kv_seq_len, 2, 128)
    if expected is None:
        assert plan is None
        return
    assert plan is not None
    bsizes, full_tiles, tail_lens = plan
    assert (bsizes.block_q, bsizes.block_kv, full_tiles, tail_lens) == expected


@pytest.mark.parametrize("tail_lens", [(0, 0), (8, 8), (8, 4)])
def test_two_hops_match_full_attention(monkeypatch, tail_lens):
    """Head 0 uses fixed-m, head 1 fails the bound and runs online."""
    full_tiles, block_kv = 2, 16
    s_main = full_tiles * block_kv
    s_local = s_main + max(tail_lens)
    plan = (BlockSizes(8, block_kv, 8), full_tiles, tail_lens)
    monkeypatch.setattr(splash, "uly_split_plan", lambda *_: plan)

    rng = np.random.default_rng(sum(tail_lens))
    q = rng.normal(0.0, 0.5, (U, H, s_local, D)) * LOG2_E / np.sqrt(D)
    k, v = rng.normal(0.0, 0.5, (2, 2, U, H, s_local, D))
    q[:, 1] *= 15.0
    k[:, :, 1] *= 10.0
    q, k, v = _bf16(q), _bf16(k), _bf16(v)

    def _valid(x):
        rows = [x[u, :, : s_main + n] for u, n in enumerate(tail_lens)]
        return np.concatenate(rows, axis=1)

    want = _attention_f64(
        q.transpose(1, 0, 2, 3).reshape(H, -1, D),
        np.concatenate([_valid(k[0]), _valid(k[1])], axis=1),
        np.concatenate([_valid(v[0]), _valid(v[1])], axis=1),
    )

    # The padding must not be read.
    for u, n in enumerate(tail_lens):
        k[:, u, :, s_main + n :] = np.nan
        v[:, u, :, s_main + n :] = np.nan

    def _flat(x):
        return jnp.asarray(x.reshape(U * H, s_local, D), jnp.bfloat16)

    mk = jnp.array([[20.0, 500.0], [1.0, 0.0]], jnp.float32)
    partials = [
        splash.partial_to_lse(
            *splash.residual_attention_uly_split(
                _flat(q), _flat(k[hop]), _flat(v[hop]), mk, uly_size=U, interpret=True
            )
        )
        for hop in range(2)
    ]
    out, _ = splash.merge_partials(*partials[0], *partials[1])
    assert out.shape == (U * H, D, s_local)
    got = np.asarray(out).reshape(U, H, D, s_local).transpose(1, 0, 3, 2)
    np.testing.assert_allclose(got.reshape(H, -1, D), want, rtol=2e-2, atol=2e-2)


def test_partials_of_rows_near_the_gate_are_exact():
    """A normalizer of 2^-112, the smallest the gate allows, is not floored."""
    tiny = jnp.full((1, 1, 1), 2.0**-112, jnp.float32)
    o, lse = splash.partial_to_lse(3.0 * tiny, jnp.zeros_like(tiny), tiny)
    assert float(o[0, 0, 0]) == 3.0
    assert float(lse[0, 0, 0]) == -112.0


def test_uly_split_plan_scales_vmem_for_smaller_chips(monkeypatch):
    """A 32 MiB chip scales the score-tile cap instead of using the 64 MiB v7x cap."""
    v5p = bs.TpuSpec(
        name="v5p",
        generation=5,
        vmem_bytes=32 * 2**20,
        mxu_dim=128,
        safe_kv_block=1024,
    )
    monkeypatch.setattr(splash, "detect_spec", lambda: v5p)
    plan = splash.uly_split_plan(18944, 37800, 2, 128)
    assert plan is not None
    bsizes, full_tiles, tail_lens = plan
    # bq=4736 would need 4736 * (1024 + 936) * 4 = 37.1 MiB > 32 MiB.
    assert (bsizes.block_q, bsizes.block_kv, full_tiles, tail_lens) == (
        512,
        1024,
        18,
        (512, 424),
    )
    assert bsizes.block_q * (bsizes.block_kv + sum(tail_lens)) * 4 < v5p.vmem_bytes


def test_unsupported_shape_raises(monkeypatch):
    monkeypatch.setattr(splash, "uly_split_plan", lambda *_: None)
    x = jnp.zeros((U * H, 8, D), jnp.bfloat16)
    with pytest.raises(ValueError, match="unsupported shape"):
        splash.residual_attention_uly_split(x, x, x, jnp.zeros((2, H)), uly_size=U)


@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "mk_shape", "match"),
    [
        (3, 2, (2, 1), "total_q_heads"),
        (4, 3, (2, 2), "total_kv_heads"),
        (6, 4, (2, 3), "num_q_heads"),
        (4, 4, (2, 3), "mk shape"),
    ],
)
def test_invalid_head_or_mk_shape_raises(
    monkeypatch, q_heads, kv_heads, mk_shape, match
):
    plan = (BlockSizes(8, 16, 8), 2, (0, 0))
    monkeypatch.setattr(splash, "uly_split_plan", lambda *_: plan)
    q = jnp.zeros((q_heads, 32, D), jnp.bfloat16)
    k = jnp.zeros((kv_heads, 32, D), jnp.bfloat16)
    v = jnp.zeros((kv_heads, 32, D), jnp.bfloat16)
    mk = jnp.zeros(mk_shape, jnp.float32)
    with pytest.raises(ValueError, match=match):
        splash.residual_attention_uly_split(q, k, v, mk, uly_size=U)
