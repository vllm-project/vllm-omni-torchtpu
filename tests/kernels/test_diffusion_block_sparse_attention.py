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
"""Tests for the Pallas diffusion block-sparse attention kernel.

Routing and Pallas interpret-mode parity tests run on CPU. Live TPU kernel
execution tests (``interpret=False``) are marked ``tpu_test`` and skipped
without a TPU backend.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_omni_torchtpu.kernels.diffusion_attention.block_sparse import (
    LANES,
    _route_core,
    block_sparse_attention_bshd,
    mandatory_k_cap,
    sol_k_cap,
    sol_routing_stats,
)


@pytest.fixture
def requires_tpu():
    if jax.default_backend() != "tpu":
        pytest.skip("the Pallas kernel needs a TPU backend")


def _exact_masked_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    valid_len: int,
) -> torch.Tensor:
    """Exact fp32 masked softmax attention over leading ``valid_len`` keys."""
    rep = q.shape[2] // k.shape[2]
    kf = k.repeat_interleave(rep, dim=2).float().permute(0, 2, 1, 3)
    vf = v.repeat_interleave(rep, dim=2).float().permute(0, 2, 1, 3)
    qf = q.float().permute(0, 2, 1, 3)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    valid_k = torch.arange(k.shape[1]) < valid_len
    scores = scores.masked_fill(~valid_k[None, None, None, :], -1e30)
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).permute(0, 2, 1, 3).to(torch.bfloat16)


def _routed_block_sparse_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    valid_len: int,
    prefix_tokens: int,
    block: int,
    max_density: float,
    tau: float = 1.0,
    sink_stride: int = 8,
) -> tuple[torch.Tensor, int, int]:
    """Exact fp64 softmax over the routed block mask (+ dense prefix query blocks)."""
    bsz, s0, heads, _ = q.shape
    rep = heads // k.shape[2]
    k_rep = k.repeat_interleave(rep, dim=2)
    v_rep = v.repeat_interleave(rep, dim=2)

    s128 = -(-s0 // LANES) * LANES
    b = min(block, s128)
    s_pad = -(-s0 // b) * b
    n_q = s_pad // b

    outs = []
    last_k_cap = 0
    last_n_b = n_q
    for bi in range(bsz):
        q_hsd = jnp.asarray(q[bi].float().numpy(), dtype=jnp.bfloat16).swapaxes(0, 1)
        k_hsd = jnp.asarray(k_rep[bi].float().numpy(), dtype=jnp.bfloat16).swapaxes(
            0, 1
        )
        seg = (jnp.arange(s0, dtype=jnp.int32) >= valid_len).astype(jnp.int32)
        if s_pad != s0:
            q_hsd = jnp.pad(q_hsd, ((0, 0), (0, s_pad - s0), (0, 0)))
            k_hsd = jnp.pad(k_hsd, ((0, 0), (0, s_pad - s0), (0, 0)))
            seg = jnp.concatenate([seg, jnp.broadcast_to(seg[-1] + 1, (s_pad - s0,))])
        routed = _route_core(
            q_hsd,
            k_hsd,
            seg,
            scale=scale,
            block=b,
            tau=tau,
            thresh_type="diag",
            prefix_tokens=prefix_tokens,
            max_density=max_density,
            sink_stride=sink_stride,
        )
        last_k_cap = int(routed["k_cap"])
        last_n_b = int(routed["n_b"])
        idx = np.asarray(routed["active_k_indices"])  # [H, n_q, k_cap]
        cnt = np.asarray(routed["active_k_count"])  # [H, n_q]
        is_sparse_prefix = prefix_tokens > 0 and not routed["is_dense"]
        n_pre_q = min(n_q, (prefix_tokens + b - 1) // b) if is_sparse_prefix else 0

        # Build [H, s0, s0] boolean mask matching sol_block_sparse_attention_hsd.
        mask = np.zeros((heads, s0, s0), dtype=bool)
        for h in range(heads):
            for qi in range(n_q):
                q_lo = qi * b
                q_hi = min(s0, (qi + 1) * b)
                if q_lo >= s0:
                    continue
                if qi < n_pre_q:
                    mask[h, q_lo:q_hi, :valid_len] = True
                else:
                    for slot in range(int(cnt[h, qi])):
                        kj = int(idx[h, qi, slot])
                        k_lo = kj * b
                        k_hi = min(valid_len, (kj + 1) * b)
                        if k_lo < k_hi:
                            mask[h, q_lo:q_hi, k_lo:k_hi] = True

        qf = q[bi].double().permute(1, 0, 2)  # [H, s0, D]
        kf = k_rep[bi].double().permute(1, 0, 2)
        vf = v_rep[bi].double().permute(1, 0, 2)
        scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~torch.from_numpy(mask), -1e30)
        probs = torch.softmax(scores, dim=-1)
        out_hsd = torch.matmul(probs, vf)  # [H, s0, D]
        outs.append(out_hsd.permute(1, 0, 2).to(torch.bfloat16))
    return torch.stack(outs, dim=0), last_k_cap, last_n_b


def test_mandatory_k_cap_and_sol_k_cap():
    assert mandatory_k_cap(n_b=8, n_prefix=0, sink_stride=0) == 3
    assert mandatory_k_cap(n_b=8, n_prefix=2, sink_stride=0) == 5
    assert mandatory_k_cap(n_b=37, n_prefix=1, sink_stride=8) == 8
    assert sol_k_cap(37, 1, 8, max_density=0.25, dense=True) == 37
    assert sol_k_cap(37, 1, 8, max_density=0.25, dense=False) == 10
    # Never truncates mandatory blocks even when max_density is tiny.
    assert sol_k_cap(37, 1, 8, max_density=0.05, dense=False) == 8


def test_sol_routing_stats_minimax_h3_scale():
    seg = (jnp.arange(37760, dtype=jnp.int32) >= 37719).astype(jnp.int32)
    q = jnp.ones((1, 37760, 128), dtype=jnp.bfloat16) * 0.1
    stats = sol_routing_stats(
        q,
        q,
        seg,
        block=1024,
        prefix_tokens=412,
        max_density=0.25,
        sink_stride=8,
    )
    assert stats["n_b"] == 37
    assert stats["k_cap"] == 10
    assert 0.20 <= float(stats["density"]) <= 0.30


def test_block_sparse_attention_validates_geometry():
    q_bad_d = jnp.zeros((1, 256, 2, 64), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="head_dim must be a multiple of 128"):
        block_sparse_attention_bshd(
            q_bad_d, q_bad_d, q_bad_d, scale=64**-0.5, valid_len=256, interpret=True
        )

    q = jnp.zeros((1, 256, 6, 128), dtype=jnp.bfloat16)
    k = jnp.zeros((1, 256, 4, 128), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="divisible by"):
        block_sparse_attention_bshd(
            q, k, k, scale=128**-0.5, valid_len=256, interpret=True
        )


def test_block_sparse_attention_pallas_interpret_dense_and_prefix_parity():
    rng = np.random.default_rng(7)
    bsz, seq_len, heads, dim = 1, 512, 2, 128
    valid_len = 480
    prefix_tokens = 140
    block = 128
    scale = dim**-0.5

    q_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    k_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    v_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    # Poison padded tail keys/values to verify valid_len masks them out.
    k_t[:, valid_len:] = 50.0
    v_t[:, valid_len:] = 50.0

    ref_out = _exact_masked_reference(q_t, k_t, v_t, scale=scale, valid_len=valid_len)

    q_j = jnp.asarray(q_t.float().numpy(), dtype=jnp.bfloat16)
    k_j = jnp.asarray(k_t.float().numpy(), dtype=jnp.bfloat16)
    v_j = jnp.asarray(v_t.float().numpy(), dtype=jnp.bfloat16)

    # 1. Dense parity (max_density=1.0) matches exact masked softmax over valid_len.
    got_dense_j = block_sparse_attention_bshd(
        q_j,
        k_j,
        v_j,
        scale=scale,
        valid_len=valid_len,
        prefix_tokens=prefix_tokens,
        block=block,
        max_density=1.0,
        sink_stride=4,
        interpret=True,
    )
    got_dense = torch.from_numpy(np.asarray(got_dense_j, dtype=np.float32)).to(
        torch.bfloat16
    )
    torch.testing.assert_close(
        got_dense[:, :valid_len],
        ref_out[:, :valid_len],
        rtol=1.6e-2,
        atol=1.6e-2,
    )

    # 2. Sparse routing with genuinely dropped blocks (k_cap < n_b): verify ALL
    #    valid rows (both dense prefix rows and sparse non-prefix rows) match
    #    the fp64 routed-block-mask reference.
    got_sparse_j = block_sparse_attention_bshd(
        q_j,
        k_j,
        v_j,
        scale=scale,
        valid_len=valid_len,
        prefix_tokens=prefix_tokens,
        block=block,
        max_density=0.5,
        sink_stride=4,
        interpret=True,
    )
    got_sparse = torch.from_numpy(np.asarray(got_sparse_j, dtype=np.float32)).to(
        torch.bfloat16
    )
    ref_sparse, _, _ = _routed_block_sparse_reference(
        q_t,
        k_t,
        v_t,
        scale=scale,
        valid_len=valid_len,
        prefix_tokens=prefix_tokens,
        block=block,
        max_density=0.5,
        sink_stride=4,
    )
    assert torch.isfinite(got_sparse.float()).all()
    torch.testing.assert_close(
        got_sparse[:, :256],
        ref_out[:, :256],
        rtol=1.6e-2,
        atol=1.6e-2,
    )
    torch.testing.assert_close(
        got_sparse[:, :valid_len],
        ref_sparse[:, :valid_len],
        rtol=1.6e-2,
        atol=1.6e-2,
    )


@pytest.mark.parametrize(
    ("seq_len", "valid_len", "prefix_tokens"),
    [
        (1024, 960, 0),
        (1024, 960, 140),
        (900, 840, 140),
    ],
    ids=["sparse_no_prefix", "sparse_with_prefix", "sparse_unaligned"],
)
def test_block_sparse_attention_pallas_interpret_sparse_rows_parity(
    seq_len: int, valid_len: int, prefix_tokens: int
):
    """Sparse non-prefix rows match fp64 routed-block-mask ref (k_cap < n_b)."""
    rng = np.random.default_rng(29)
    bsz, heads, dim = 1, 2, 128
    block = 128
    scale = dim**-0.5

    q_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    k_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    v_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    k_t[:, valid_len:] = 50.0
    v_t[:, valid_len:] = 50.0

    ref_sparse, k_cap, n_b = _routed_block_sparse_reference(
        q_t,
        k_t,
        v_t,
        scale=scale,
        valid_len=valid_len,
        prefix_tokens=prefix_tokens,
        block=block,
        max_density=0.5,
        sink_stride=8,
    )
    assert k_cap < n_b, f"expected genuine sparsity (k_cap={k_cap} < n_b={n_b})"

    got_j = block_sparse_attention_bshd(
        jnp.asarray(q_t.float().numpy(), dtype=jnp.bfloat16),
        jnp.asarray(k_t.float().numpy(), dtype=jnp.bfloat16),
        jnp.asarray(v_t.float().numpy(), dtype=jnp.bfloat16),
        scale=scale,
        valid_len=jnp.array([valid_len], dtype=jnp.int32),
        prefix_tokens=prefix_tokens,
        block=block,
        max_density=0.5,
        sink_stride=8,
        interpret=True,
    )
    got = torch.from_numpy(np.asarray(got_j, dtype=np.float32)).to(torch.bfloat16)
    assert torch.isfinite(got[:, :valid_len].float()).all()
    torch.testing.assert_close(
        got[:, :valid_len],
        ref_sparse[:, :valid_len],
        rtol=1.6e-2,
        atol=1.6e-2,
    )


def test_block_sparse_attention_kv_len_tensor_reuses_single_jax_trace():
    """Passing valid_len as an int32 array reuses one JAX trace across lengths."""
    rng = np.random.default_rng(31)
    bsz, seq_len, heads, dim = 1, 1024, 2, 128
    block = 128
    scale = dim**-0.5

    q_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    k_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    v_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)

    q_j = jnp.asarray(q_t.float().numpy(), dtype=jnp.bfloat16)

    trace_count = 0

    @jax.jit
    def _traced(q, k, v, kv_len):
        nonlocal trace_count
        trace_count += 1
        return block_sparse_attention_bshd(
            q,
            k,
            v,
            scale=scale,
            valid_len=kv_len,
            prefix_tokens=2 * block,
            block=block,
            max_density=0.5,
            sink_stride=8,
            interpret=True,
        )

    for valid_len in (960, 720):
        k_case = k_t.clone()
        v_case = v_t.clone()
        k_case[:, valid_len:] = 50.0
        v_case[:, valid_len:] = 50.0
        ref, k_cap, n_b = _routed_block_sparse_reference(
            q_t,
            k_case,
            v_case,
            scale=scale,
            valid_len=valid_len,
            prefix_tokens=2 * block,
            block=block,
            max_density=0.5,
            sink_stride=8,
        )
        assert k_cap < n_b
        got_j = _traced(
            q_j,
            jnp.asarray(k_case.float().numpy(), dtype=jnp.bfloat16),
            jnp.asarray(v_case.float().numpy(), dtype=jnp.bfloat16),
            jnp.array([valid_len], dtype=jnp.int32),
        )
        got = torch.from_numpy(np.asarray(got_j, dtype=np.float32)).to(torch.bfloat16)
        torch.testing.assert_close(
            got[:, :valid_len], ref[:, :valid_len], rtol=1.6e-2, atol=1.6e-2
        )
    assert trace_count == 1


@pytest.mark.parametrize(
    ("bsz", "seq_len", "valid_len", "heads", "kv_heads", "prefix_tokens"),
    [
        # Multi-batch vmap + GQA + non-block-aligned sequence length.
        (2, 300, 280, 4, 2, 0),
        # Unpadded full sequence (valid_len == seq_len).
        (1, 512, 512, 2, 2, 0),
        # Prefix covering all query blocks takes the all-prefix dense branch.
        (1, 256, 240, 2, 2, 240),
    ],
    ids=["vmap_gqa_unaligned", "full_unpadded", "all_prefix_dense"],
)
def test_block_sparse_attention_pallas_interpret_edge_cases(
    bsz, seq_len, valid_len, heads, kv_heads, prefix_tokens
):
    rng = np.random.default_rng(13)
    dim = 128
    scale = 1.0 / math.sqrt(dim)
    q_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    k_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, kv_heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    v_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, kv_heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)

    ref_out = _exact_masked_reference(q_t, k_t, v_t, scale=scale, valid_len=valid_len)
    got_j = block_sparse_attention_bshd(
        jnp.asarray(q_t.float().numpy(), dtype=jnp.bfloat16),
        jnp.asarray(k_t.float().numpy(), dtype=jnp.bfloat16),
        jnp.asarray(v_t.float().numpy(), dtype=jnp.bfloat16),
        scale=scale,
        valid_len=valid_len,
        prefix_tokens=prefix_tokens,
        block=128,
        max_density=0.5 if prefix_tokens >= valid_len else 1.0,
        sink_stride=4,
        interpret=True,
    )
    got = torch.from_numpy(np.asarray(got_j, dtype=np.float32)).to(torch.bfloat16)
    assert tuple(got.shape) == (bsz, seq_len, heads, dim)
    assert torch.isfinite(got[:, :valid_len].float()).all()
    torch.testing.assert_close(
        got[:, :valid_len],
        ref_out[:, :valid_len],
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.tpu_test
def test_block_sparse_attention_tpu_parity(requires_tpu):
    rng = np.random.default_rng(17)
    bsz, seq_len, heads, dim = 1, 1024, 2, 128
    valid_len = 960
    prefix_tokens = 140
    scale = dim**-0.5

    q_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    k_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    v_t = torch.from_numpy(
        rng.standard_normal((bsz, seq_len, heads, dim)).astype(np.float32) * 0.5
    ).to(torch.bfloat16)
    ref_out = _exact_masked_reference(q_t, k_t, v_t, scale=scale, valid_len=valid_len)
    ref_sparse, k_cap, n_b = _routed_block_sparse_reference(
        q_t,
        k_t,
        v_t,
        scale=scale,
        valid_len=valid_len,
        prefix_tokens=prefix_tokens,
        block=128,
        max_density=0.5,
        sink_stride=8,
    )
    assert k_cap < n_b

    q_j = jnp.asarray(q_t.float().numpy(), dtype=jnp.bfloat16)
    k_j = jnp.asarray(k_t.float().numpy(), dtype=jnp.bfloat16)
    v_j = jnp.asarray(v_t.float().numpy(), dtype=jnp.bfloat16)

    got_j = jax.jit(
        lambda q, k, v, kv_len: block_sparse_attention_bshd(
            q,
            k,
            v,
            scale=scale,
            valid_len=kv_len,
            prefix_tokens=prefix_tokens,
            block=128,
            max_density=0.5,
            sink_stride=8,
            interpret=False,
        )
    )(q_j, k_j, v_j, jnp.array([valid_len], dtype=jnp.int32))
    got = torch.from_numpy(np.asarray(got_j, dtype=np.float32)).to(torch.bfloat16)
    assert torch.isfinite(got[:, :valid_len].float()).all()
    torch.testing.assert_close(
        got[:, :256],
        ref_out[:, :256],
        rtol=2e-2,
        atol=2e-2,
    )
    torch.testing.assert_close(
        got[:, :valid_len],
        ref_sparse[:, :valid_len],
        rtol=2e-2,
        atol=2e-2,
    )
