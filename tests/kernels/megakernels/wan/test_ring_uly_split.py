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
"""Tests of ``ring_uly_split`` on a 2x2x2 mesh of virtual CPU or TPU devices."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes as bs
from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E, BlockSizes
from vllm_omni_torchtpu.kernels.megakernels.wan import (
    ring_uly_split as ring,
)
from vllm_omni_torchtpu.kernels.megakernels.wan import (
    splash_uly_split as splash,
)

OUTER, RING, U, H, D = 2, 2, 2, 2, 128
S_LOCAL = 2560
# One full block of 2048 and tails of (512, 424), the tails of Wan2.2 720p.
KV_SEQ_LEN = S_LOCAL * U - 88


def _num_cpu_devices() -> int:
    try:
        return len(jax.devices("cpu"))
    except RuntimeError:  # CPU backend disabled, e.g. JAX_PLATFORMS=tpu.
        return 0


def _require_8_cpu_devices() -> None:
    # Interpret mode inside shard_map needs CPU as the default backend.
    # Evaluated at test runtime (not collection time) so importing this module
    # does not initialize JAX's TPU backend in the pytest parent process.
    if jax.default_backend() != "cpu" or _num_cpu_devices() < 8:
        pytest.skip(
            "needs JAX_PLATFORMS=cpu and --xla_force_host_platform_device_count=8"
        )


@functools.cache
def _mesh() -> Mesh:
    devices = np.array(jax.devices()[:8]).reshape(OUTER, RING, U)
    return Mesh(devices, ("batch", "ring", "uly"))


def _sharded(fn, *args):
    """Run ``fn`` per device; every array has the three mesh axes first."""

    def _body(*xs):
        out = fn(*(x[0, 0, 0] for x in xs))
        return jax.tree.map(lambda x: x[None, None, None], out)

    spec = P("batch", "ring", "uly")
    return jax.jit(
        jax.shard_map(
            _body,
            mesh=_mesh(),
            in_specs=(spec,) * len(args),
            out_specs=spec,
            check_vma=False,
        )
    )(*args)


def _qkv(*, outlier: bool = False, seed: int = 0):
    """Q (scaled), K, V after the all-to-all: ``(mesh..., U * H, S_LOCAL, D)``."""
    shape = (3, OUTER, RING, U, U * H, S_LOCAL, D)
    q, k, v = np.random.default_rng(seed).normal(0.0, 0.02, shape).astype(np.float32)
    if outlier:
        # Spikes in orthogonal halves of Q and K push head 1 over the gate while
        # the scores stay small.
        q = q.reshape(OUTER, RING, U, U, H, S_LOCAL, D)
        k = k.reshape(OUTER, RING, U, U, H, S_LOCAL, D)
        q[..., 1, :512, : D // 2] = 25.0
        k[..., 1, :16, D // 2 :] = 2.0
        q = q.reshape(shape[1:])
        k = k.reshape(shape[1:])
    q = q * (LOG2_E / np.sqrt(D))
    return tuple(jnp.asarray(x, jnp.bfloat16) for x in (q, k, v))


def _shard_rows(x):
    """``(mesh..., H, U * S_LOCAL, D)``: the rows of one ring shard, in order."""
    x = np.asarray(x, np.float32).reshape(OUTER, RING, U, U, H, S_LOCAL, D)
    return x.swapaxes(3, 4).reshape(OUTER, RING, U, H, U * S_LOCAL, D)


def _stats(q, k, v, kv_seq_len: int):
    """The statistics the QKV kernel emits, after the all-to-all."""
    out = np.zeros((OUTER, RING, U, U * H, 2 * D), np.float32)
    for u in range(U):
        rows = slice(0, max(0, min(S_LOCAL, kv_seq_len - u * S_LOCAL)))
        qs, ks, vs = (
            np.asarray(x, np.float32)[..., u * H : (u + 1) * H, rows, :]
            for x in (q, k, v)
        )
        part = out[..., u * H : (u + 1) * H, :]
        part[..., :D] = ks.sum(-2)
        part[..., D] = (qs**2).sum(-1).max(-1)
        part[..., D + 1] = (ks**2).sum(-1).max(-1)
        part[..., D + 2] = np.abs(vs).max((-1, -2))
    return jnp.asarray(out)


def _reference(q, k, v, kv_seq_len: int):
    """float64 attention over the valid rows of both ring shards."""
    q, k, v = _shard_rows(q), _shard_rows(k), _shard_rows(v)
    k, v = (np.concatenate(x[..., :kv_seq_len, :].swapaxes(0, 1), -2) for x in (k, v))
    out = np.empty(q.shape, np.float32)
    for r in range(RING):
        for b, u, h in np.ndindex(OUTER, U, H):
            scores = q[b, r, u, h].astype(np.float64) @ k[b, u, h].T
            w = np.exp2(scores - scores.max(-1, keepdims=True))
            out[b, r, u, h] = w @ v[b, u, h] / w.sum(-1, keepdims=True)
    out = out.reshape(OUTER, RING, U, H, U, S_LOCAL, D).swapaxes(3, 4)
    return out.reshape(OUTER, RING, U, U * H, S_LOCAL, D).swapaxes(-1, -2)


def test_ring_plan_of_wan_720p(monkeypatch):
    base = (BlockSizes(4736, 2048), 9, (512, 424))
    monkeypatch.setattr(ring, "uly_split_plan", lambda *_: base)
    plan = ring.ring_plan(18944, 37800, 2, D)
    assert plan is not None
    bsizes, full_tiles, tail_lens = plan
    assert (bsizes.block_q, bsizes.block_kv, full_tiles) == (4736, 2304, 8)
    assert tail_lens == (512, 424)
    # Both shards copy the lane-aligned 512 rows; only the last one has padding.
    assert ring._plan_inline_tail(
        s_local=18944, s_main=18432, bkv=2304, tail_lens=tail_lens
    ) == (True, (512, 512), 18944)


@pytest.mark.parametrize(
    "base",
    [
        (BlockSizes(9472, 2048), 9, (512, 424)),  # would not fit VMEM
        (BlockSizes(256, 128), 3, (64, 0)),  # shard shorter than one block
    ],
)
def test_block_kv_is_kept_when_the_larger_one_does_not_fit(base):
    s_local = base[1] * base[0].block_kv + base[2][0]
    assert (
        ring._maybe_override_block_kv(*base, s_local=s_local, spec=bs.V7_SPEC) == base
    )


def test_block_kv_override_respects_smaller_vmem():
    v5p = bs.TpuSpec(
        name="v5p",
        generation=5,
        vmem_bytes=32 * 2**20,
        mxu_dim=128,
        safe_kv_block=1024,
    )
    # bq=3072 with bkv=2304 fits 64 MiB v7x (35.6 MiB) but exceeds 32 MiB v5p.
    base = (BlockSizes(3072, 1024), 18, (512, 424))
    overridden = ring._maybe_override_block_kv(
        *base, s_local=18944, head_dim=128, spec=bs.V7_SPEC
    )
    assert (overridden[0].block_kv, overridden[1]) == (2304, 8)
    assert (
        ring._maybe_override_block_kv(*base, s_local=18944, head_dim=128, spec=v5p)
        == base
    )


def test_ring_plan_rejects_unaligned_tails(monkeypatch):
    base = (BlockSizes(4736, 2048), 9, (512, 420))
    monkeypatch.setattr(ring, "uly_split_plan", lambda *_: base)
    assert ring.ring_plan(18944, 37796, 2, D) is None


@pytest.mark.parametrize("case", ["clean", "outlier", "large_v"])
def test_fixed_m_operands(case):
    _require_8_cpu_devices()
    q, k, v = _qkv(outlier=case == "outlier", seed=3)
    if case == "large_v":
        # One value, on ring rank 1 and the last valid row.
        v = v.at[0, 1, 0, 1 * H + 1, KV_SEQ_LEN - S_LOCAL - 1, 0].set(300.0)
    m_bound, head_ok, all_ok = _sharded(
        lambda st: ring.fixed_m_operands(
            st, head_dim=D, uly_size=U, kv_seq_len=KV_SEQ_LEN, ring_axis="ring"
        ),
        _stats(q, k, v, KV_SEQ_LEN),
    )
    q_rows, k_rows = _shard_rows(q), _shard_rows(k)[..., :KV_SEQ_LEN, :]
    for b, r, u, h in np.ndindex(OUTER, RING, U, H):
        # A few thousand rows are enough to catch a wrong norm.
        scores = q_rows[b, r, u, h, ::7] @ np.concatenate(k_rows[b, :, u, h]).T
        assert scores.max() <= float(m_bound[b, r, u, h])
    want = np.ones((OUTER, RING, U, H), bool)
    if case == "outlier":
        want[..., 1] = False
    if case == "large_v":
        want[0, :, 0, 1] = False
    np.testing.assert_array_equal(np.asarray(head_ok), want)
    # Both ring ranks take the same branch.
    both = np.broadcast_to(want.all((1, 3))[:, None], (OUTER, RING, U))
    np.testing.assert_array_equal(np.asarray(all_ok), both)


def _check_ring_attention(monkeypatch, outlier: bool, interpret) -> None:
    monkeypatch.setattr(splash, "_search_block_q", lambda *_: 512)
    q, k, v = _qkv(outlier=outlier, seed=11)
    stats = _stats(q, k, v, KV_SEQ_LEN)
    want = _reference(q, k, v, KV_SEQ_LEN)
    # The padding must not be read.
    k, v = (x.at[..., H:, KV_SEQ_LEN - S_LOCAL :, :].set(jnp.nan) for x in (k, v))
    got = _sharded(
        lambda *xs: ring.ring_attention_uly_split(
            *xs, uly_size=U, kv_seq_len=KV_SEQ_LEN, interpret=interpret
        ),
        q,
        k,
        v,
        stats,
    )
    # Output rows past KV_SEQ_LEN are undefined (m_bound only covers valid Q rows);
    # compare over the valid rows [0:KV_SEQ_LEN] of each ring shard.
    got_rows = _shard_rows(np.asarray(got, np.float32).swapaxes(-1, -2))[
        ..., :KV_SEQ_LEN, :
    ]
    want_rows = _shard_rows(want.swapaxes(-1, -2))[..., :KV_SEQ_LEN, :]
    diff = np.abs(got_rows - want_rows)
    assert diff.mean() < 5e-4
    assert diff.max() < 2e-2


_BRANCHES = pytest.mark.parametrize(
    "outlier", [False, True], ids=["one_kernel", "per_hop"]
)


@_BRANCHES
def test_ring_attention_matches_reference(monkeypatch, outlier):
    _require_8_cpu_devices()
    interpret = pltpu.InterpretParams(detect_races=True)
    _check_ring_attention(monkeypatch, outlier, interpret)


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.nightly
@_BRANCHES
def test_ring_attention_matches_reference_on_tpu(monkeypatch, outlier):
    if jax.default_backend() != "tpu" or jax.device_count() < 8:
        pytest.skip("needs the 8 devices of a v7x 2x2x1 slice")
    _check_ring_attention(monkeypatch, outlier, interpret=False)


def test_gqa_mismatched_heads_raises():
    _require_8_cpu_devices()
    q = jnp.zeros((OUTER, RING, U, U * 4, S_LOCAL, D), jnp.bfloat16)
    kv = jnp.zeros((OUTER, RING, U, U * 2, S_LOCAL, D), jnp.bfloat16)
    st = jnp.zeros((OUTER, RING, U, U * 4, 2 * D), jnp.float32)
    with pytest.raises(ValueError, match="requires MHA shapes"):
        _sharded(
            lambda qx, kx, vx, sx: ring.ring_attention_uly_split(
                qx, kx, vx, sx, uly_size=U, kv_seq_len=KV_SEQ_LEN
            ),
            q,
            kv,
            kv,
            st,
        )


def test_ring_size_must_be_two():
    _require_8_cpu_devices()
    x = jnp.zeros((OUTER, RING, U, U * H, 8, D), jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices("cpu")[:8]).reshape(2, 4), ("batch", "ring"))
    with pytest.raises(ValueError, match="ring size must be 2"):
        jax.shard_map(
            lambda y: ring.ring_attention_uly_split(y, y, y, y, uly_size=U),
            mesh=mesh,
            in_specs=P(),
            out_specs=P(),
        )(x[0, 0, 0])
