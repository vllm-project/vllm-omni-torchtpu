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
"""Key-padded (``kv_len``) path of the diffusion flash-attention Pallas kernel.

The fixed-m operand checks run on any JAX backend (CPU included). The kernel
checks need a TPU backend and are skipped elsewhere.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_omni_torchtpu.kernels.diffusion_attention import kernel as kmod
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import (
    FIXED_M_SAFE_BOUND,
    LOG2_E,
    fixed_m_operands,
    flash_attention_bshd,
)


@pytest.fixture
def requires_tpu():
    # Resolved at run time, not collection: initializing a JAX backend during
    # collection claims the TPU for the pytest process (see conftest).
    if jax.default_backend() != "tpu":
        pytest.skip("the Pallas kernel needs a TPU backend")


def _masked_reference(q, k, v, scale, kv_len):
    """f32 softmax attention with a (B, S_kv) prefix key mask (SDPA semantics)."""
    heads_per_kv = q.shape[2] // k.shape[2]
    k = jnp.repeat(k, heads_per_kv, axis=2).astype(jnp.float32)
    v = jnp.repeat(v, heads_per_kv, axis=2).astype(jnp.float32)
    hi = jax.lax.Precision.HIGHEST
    s = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k, precision=hi)
    valid = jnp.arange(k.shape[1])[None, :] < jnp.asarray(kv_len)[:, None]
    s = jnp.where(valid[:, None, None, :], s * scale, -jnp.inf)
    p = jax.nn.softmax(s, axis=-1)
    return jnp.einsum("bhqk,bkhd->bqhd", p, v, precision=hi)


def _inputs(batch, seq, heads, kv_heads, head_dim, seed=0):
    kq, kk, kv = jax.random.split(jax.random.PRNGKey(seed), 3)
    q = jax.random.normal(kq, (batch, seq, heads, head_dim), jnp.float32)
    k = jax.random.normal(kk, (batch, seq, kv_heads, head_dim), jnp.float32)
    v = jax.random.normal(kv, (batch, seq, kv_heads, head_dim), jnp.float32)
    return q.astype(jnp.bfloat16), k.astype(jnp.bfloat16), v.astype(jnp.bfloat16)


def _errors(out, ref):
    out = np.asarray(out, np.float32)
    ref = np.asarray(ref, np.float32)
    assert out.shape == ref.shape
    assert np.all(np.isfinite(out))
    err = np.abs(out - ref)
    return err.max() / np.abs(ref).max(), err.mean() / np.abs(ref).mean()


# -----------------------------------------------------------------------------
# Fixed-m operands over the real keys (any backend).
# -----------------------------------------------------------------------------


def _bound_inputs(seq, used, heads, offset):
    rng = np.random.default_rng(0)
    scale = 1.0 / math.sqrt(128)
    q = rng.normal(size=(1, seq, heads, 128)).astype(np.float32)
    k = rng.normal(size=(1, seq, heads, 128)).astype(np.float32)
    k[:, used:] += offset  # padding rows far from the real keys
    q_scaled = jnp.asarray(q, jnp.bfloat16).astype(jnp.float32) * (scale * LOG2_E)
    return q_scaled, jnp.asarray(k, jnp.bfloat16)


def test_fixed_m_operands_key_valid_uses_real_keys_only():
    seq, used = 640, 601
    q_scaled, k = _bound_inputs(seq, used, heads=4, offset=40.0)
    valid = (jnp.arange(seq) < used)[None, :, None, None]
    masked = np.asarray(
        fixed_m_operands(
            q_scaled, k, gate=FIXED_M_SAFE_BOUND, seq_axis=1, key_valid=valid
        )
    )
    real = np.asarray(
        fixed_m_operands(q_scaled, k[:, :used], gate=FIXED_M_SAFE_BOUND, seq_axis=1)
    )
    unmasked = np.asarray(
        fixed_m_operands(q_scaled, k, gate=FIXED_M_SAFE_BOUND, seq_axis=1)
    )
    # Row 0 is ceil() of the bound: equal bounds up to f32 summation order.
    np.testing.assert_allclose(masked[0], real[0], atol=1.0)
    np.testing.assert_array_equal(masked[1], real[1])
    # Padding keys would loosen the bound (and may fail the gate) otherwise.
    assert np.all(unmasked[0] > real[0] + 1.0)


def test_fixed_m_operands_all_valid_matches_unmasked():
    q_scaled, k = _bound_inputs(512, 512, heads=3, offset=0.0)
    valid = jnp.ones((1, 512, 1, 1), bool)
    masked = np.asarray(
        fixed_m_operands(
            q_scaled, k, gate=FIXED_M_SAFE_BOUND, seq_axis=1, key_valid=valid
        )
    )
    unmasked = np.asarray(
        fixed_m_operands(q_scaled, k, gate=FIXED_M_SAFE_BOUND, seq_axis=1)
    )
    np.testing.assert_allclose(masked[0], unmasked[0], atol=1.0)
    np.testing.assert_array_equal(masked[1], unmasked[1])


class _NoPallasProxy:
    def __init__(self, real_pl):
        self._pl = real_pl

    def pallas_call(self, *args, **kwargs):
        raise RuntimeError("pallas_call must not be invoked")

    def __getattr__(self, name):
        return getattr(self._pl, name)


def test_splash_attention_forward_rejects_non_scalar_kv_len(monkeypatch):
    monkeypatch.setattr(kmod, "pl", _NoPallasProxy(kmod.pl))
    mk = jnp.zeros((2, 1), jnp.float32)
    bad_kv_len = jnp.asarray([16, 16], jnp.int32)
    for seq in (16, 32):
        q = jnp.zeros((1, seq, 128), jnp.bfloat16)
        k = jnp.zeros((1, seq, 128), jnp.bfloat16)
        v = jnp.zeros((1, seq, 128), jnp.bfloat16)
        with pytest.raises(AssertionError, match=r"\(2,\)"):
            kmod._splash_attention_forward(
                q,
                k,
                v,
                mk,
                kmod.BlockSizes(16, 16),
                score_scale=LOG2_E / math.sqrt(128),
                kv_len=bad_kv_len,
            )


# -----------------------------------------------------------------------------
# Kernel numerics (TPU).
# -----------------------------------------------------------------------------


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "batch,seq,kv_len,heads,kv_heads,fixed_m",
    [
        # MiniMax-H3 256x256 T2VA scale at TP8 (7 heads per TensorCore):
        # used % 64 != 0, so the packed row ends in padding.
        (1, 2240, (2201,), 7, 7, True),
        (1, 2240, (2201,), 7, 7, False),
        # 832x480-class and long sequences.
        (1, 12288, (12230,), 7, 7, True),
        # Ragged tail, padding inside the last K/V block.
        (1, 4133, (4100,), 4, 4, True),
        (1, 4133, (4100,), 4, 4, False),
        # Real keys end inside the first K/V block: later blocks are all
        # padding and must contribute nothing.
        (1, 2240, (100,), 7, 7, True),
        (1, 2240, (100,), 7, 7, False),
        # Multi-block K/V edge cases (bkv = min(8 * mxu_dim, kv_seq) = 2048 on
        # v6e/v7, 1024 on v5e): full length, seq-1, inside last block, exact
        # block boundary, boundary-1, padding spanning >1 block, and kv_len=1,
        # with fixed-m both on and off.
        (1, 4096, (4096,), 4, 4, True),
        (1, 4096, (4096,), 4, 4, False),
        (1, 4096, (4095,), 4, 4, True),
        (1, 4096, (4095,), 4, 4, False),
        (1, 4096, (3000,), 4, 4, True),
        (1, 4096, (3000,), 4, 4, False),
        (1, 4096, (2048,), 4, 4, True),
        (1, 4096, (2048,), 4, 4, False),
        (1, 4096, (2047,), 4, 4, True),
        (1, 4096, (2047,), 4, 4, False),
        (1, 4600, (1500,), 4, 4, True),
        (1, 4600, (1500,), 4, 4, False),
        (1, 4096, (1,), 4, 4, True),
        (1, 4096, (1,), 4, 4, False),
        # Batch rows with different lengths, GQA.
        (2, 2600, (2500, 1999), 4, 2, True),
        (2, 2600, (2600, 2600), 4, 2, True),
        (2, 4133, (4133, 4100), 4, 4, True),
    ],
)
def test_kv_len_matches_masked_reference(
    requires_tpu, batch, seq, kv_len, heads, kv_heads, fixed_m
):
    q, k, v = _inputs(batch, seq, heads, kv_heads, 128)
    scale = 1.0 / math.sqrt(128)
    lengths = jnp.asarray(kv_len, jnp.int32)
    out = jax.jit(
        lambda q, k, v, n: flash_attention_bshd(
            q, k, v, scale=scale, use_fixed_m=fixed_m, kv_len=n
        )
    )(q, k, v, lengths)
    assert out.dtype == jnp.bfloat16
    ref = _masked_reference(q, k, v, scale, lengths)
    max_rel, mean_rel = _errors(out, ref)
    assert max_rel < 3e-2, max_rel
    assert mean_rel < 1e-2, mean_rel
    # Valid-row error stays at the unmasked kernel's level: the same kernel on
    # K/V truncated to the real keys (one batch row at a time).
    for b, n in enumerate(kv_len):
        trunc = flash_attention_bshd(
            q[b : b + 1],
            k[b : b + 1, :n],
            v[b : b + 1, :n],
            scale=scale,
            use_fixed_m=fixed_m,
        )
        trunc_max, _ = _errors(trunc, ref[b : b + 1])
        row_max, _ = _errors(out[b : b + 1], ref[b : b + 1])
        # fixed-m feeds bf16 s into the PV matmul but sums l from f32 s, so a
        # single-key row can be off by up to 2^-8 relative plus 2^-8 output
        # rounding (= bf16 eps), while the truncated 1-key reference run is
        # exact.
        tol = float(jnp.finfo(jnp.bfloat16).eps) if (n == 1 and fixed_m) else 2e-3
        assert row_max <= 2.0 * trunc_max + tol, (b, row_max, trunc_max)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "batch,seq,kv_len,heads,kv_heads,fixed_m",
    [
        # Tail-only masking (kv_len >= (grid_width - 1) * bkv on v5e/v6e/v7).
        (1, 4600, (4500,), 4, 4, True),
        (1, 4600, (4500,), 4, 4, False),
        # All-blocks masking (padding spans multiple K/V blocks).
        (1, 4600, (1500,), 4, 4, True),
        (1, 4600, (1500,), 4, 4, False),
    ],
)
def test_kv_len_prescaled_matches_masked_reference(
    requires_tpu, batch, seq, kv_len, heads, kv_heads, fixed_m
):
    q, k, v = _inputs(batch, seq, heads, kv_heads, 128)
    scale = 1.0 / math.sqrt(128)
    q_prescaled = (q.astype(jnp.float32) * (scale * LOG2_E)).astype(jnp.bfloat16)
    lengths = jnp.asarray(kv_len, jnp.int32)
    if fixed_m:
        valid = (jnp.arange(seq, dtype=jnp.int32)[None, :] < lengths[:, None])[
            :, :, None, None
        ]
        flags = np.asarray(
            fixed_m_operands(
                q_prescaled.astype(jnp.float32),
                k,
                gate=FIXED_M_SAFE_BOUND,
                seq_axis=1,
                key_valid=valid,
            )
        )[1]
        assert np.array_equal(flags, np.ones(heads, dtype=np.float32))
    out = jax.jit(
        lambda q_, k_, v_, n_: flash_attention_bshd(
            q_, k_, v_, scale=1.0 / LOG2_E, use_fixed_m=fixed_m, kv_len=n_
        )
    )(q_prescaled, k, v, lengths)
    assert out.dtype == jnp.bfloat16
    ref = _masked_reference(q, k, v, scale, lengths)
    max_rel, mean_rel = _errors(out, ref)
    assert max_rel < 3e-2, max_rel
    assert mean_rel < 1e-2, mean_rel
    for b, n in enumerate(kv_len):
        trunc = flash_attention_bshd(
            q_prescaled[b : b + 1],
            k[b : b + 1, :n],
            v[b : b + 1, :n],
            scale=1.0 / LOG2_E,
            use_fixed_m=fixed_m,
        )
        trunc_max, _ = _errors(trunc, ref[b : b + 1])
        row_max, _ = _errors(out[b : b + 1], ref[b : b + 1])
        tol = float(jnp.finfo(jnp.bfloat16).eps) if (n == 1 and fixed_m) else 2e-3
        assert row_max <= 2.0 * trunc_max + tol, (b, row_max, trunc_max)


@pytest.mark.tpu_test
def test_kv_len_full_length_matches_unmasked_kernel(requires_tpu):
    q, k, v = _inputs(1, 2240, 7, 7, 128, seed=3)
    scale = 1.0 / math.sqrt(128)
    full = flash_attention_bshd(
        q, k, v, scale=scale, kv_len=jnp.asarray([2240], jnp.int32)
    )
    plain = flash_attention_bshd(q, k, v, scale=scale)
    np.testing.assert_allclose(
        np.asarray(full, np.float32), np.asarray(plain, np.float32), atol=2e-2
    )
    max_rel, _ = _errors(full, _masked_reference(q, k, v, scale, [2240]))
    assert max_rel < 3e-2


class _ForceCondLaxProxy:
    """Proxy for ``kernel.lax`` that unconditionally takes one ``cond`` branch."""

    def __init__(self, real_lax, *, take_true: bool):
        self._lax = real_lax
        self._take_true = take_true
        self.cond_calls = 0

    def cond(self, pred, true_fun, false_fun, *operands):
        del pred
        self.cond_calls += 1
        return (true_fun if self._take_true else false_fun)(*operands)

    def __getattr__(self, name):
        return getattr(self._lax, name)


@pytest.mark.tpu_test
@pytest.mark.parametrize("fixed_m", [True, False])
def test_kv_len_tail_only_bitwise_matches_all_masked(
    requires_tpu, monkeypatch, fixed_m
):
    spec = kmod.detect_spec()
    seq = max(4096, 2 * spec.safe_kv_block)
    head_dim = 128
    fixed_tiles = fixed_m and seq > spec.safe_kv_block
    bsizes = kmod._local_blocks(
        seq,
        seq,
        **kmod.autotune_block_sizes(
            seq,
            head_dim,
            2,
            spec,
            seq,
            "fixedm" if fixed_tiles else "online",
        ),
    )
    bkv = bsizes.block_kv
    grid_width = (seq + bkv - 1) // bkv
    assert grid_width > 1
    thr = (grid_width - 1) * bkv
    kv_lens = sorted({n for n in (seq, seq - 1, thr, thr + 1) if thr <= n <= seq})
    assert kv_lens and all(thr <= n <= seq for n in kv_lens)

    q, k, v = _inputs(1, seq, 4, 4, head_dim, seed=7)
    scale = 1.0 / math.sqrt(head_dim)
    real_lax = kmod.lax

    def _run_branch(*, take_true: bool) -> list[np.ndarray]:
        proxy = _ForceCondLaxProxy(real_lax, take_true=take_true)
        # Build a fresh callable per branch so jax.jit cannot reuse the first trace.
        fn = jax.jit(
            lambda q_, k_, v_, n_: flash_attention_bshd(
                q_, k_, v_, scale=scale, use_fixed_m=fixed_m, kv_len=n_
            )
        )
        with monkeypatch.context() as mp:
            mp.setattr(kmod, "lax", proxy)
            outs = [
                np.asarray(fn(q, k, v, jnp.asarray([n], jnp.int32)), np.float32)
                for n in kv_lens
            ]
        assert proxy.cond_calls == 1
        return outs

    tail_outs = _run_branch(take_true=True)
    all_outs = _run_branch(take_true=False)
    for n, tail_out, all_out in zip(kv_lens, tail_outs, all_outs):
        np.testing.assert_array_equal(
            tail_out,
            all_out,
            err_msg=f"tail_only != all_masked for kv_len={n} (fixed_m={fixed_m})",
        )
