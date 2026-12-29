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
"""Tests of ``qkv_uly_split`` on the two TensorCores of a chip."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E
from vllm_omni_torchtpu.kernels.megakernels.wan import qkv_uly_split as qkv

H, D = 8, 128
DIM = H * D
Q_SCALE = LOG2_E / D**0.5
EPS = 1e-6


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16)


def _jax(x: torch.Tensor) -> jax.Array:
    return jnp.asarray(x.float().numpy(), jnp.bfloat16)


def _reference(x, scale, shift, w, b, wq, wk, cos, sin, valid_len):
    """The unfused modules on one shard: ``(H, S, D)`` q, k, v and the stats."""
    norm = _bf16(F.layer_norm(x.float(), (DIM,), eps=EPS))
    norm = norm * _bf16(1.0 + scale.float()) + shift
    proj = F.linear(norm, w) + b
    q, k, v = (t.view(-1, H, D).transpose(0, 1) for t in proj.split(DIM, dim=-1))

    def _norm_rope(t, weight, factor):
        full = t.transpose(0, 1).reshape(-1, DIM).float()
        inv = torch.rsqrt((full * full).mean(-1, keepdim=True) + EPS)
        t = _bf16(full * inv * weight.float()).view(-1, H, D).transpose(0, 1).float()
        rotated = torch.stack((-t[..., 1::2], t[..., 0::2]), -1).flatten(-2)
        return _bf16((t * cos.float() + rotated * sin.float()) * factor)

    q, k = _norm_rope(q, wq, Q_SCALE), _norm_rope(k, wk, 1.0)
    qf, kf, vf = (t[:, :valid_len].float() for t in (q, k, v))
    stats = torch.zeros(H, 2 * D)
    stats[:, :D] = kf.sum(1)
    stats[:, D] = (qf**2).sum(-1).amax(-1)
    stats[:, D + 1] = (kf**2).sum(-1).amax(-1)
    stats[:, D + 2] = vf.abs().amax((-1, -2))
    return q, k, v, stats


def _inputs(seq_local, *, dim: int = DIM, norm_dtype: torch.dtype = torch.bfloat16):
    """Tokens and RoPE tables of two shards, and the shared parameters."""
    g = torch.Generator().manual_seed(seq_local + dim)

    def _randn(*shape, std):
        return _bf16(torch.randn(*shape, generator=g) * std)

    x = _randn(2, seq_local, dim, std=0.5)
    params = (
        _randn(dim, std=0.2),
        _randn(dim, std=0.3),
        _randn(3 * dim, dim, std=0.05),
        _randn(3 * dim, std=0.05),
        (1.0 + _randn(dim, std=0.2).float()).to(norm_dtype),
        (1.0 + _randn(dim, std=0.2).float()).to(norm_dtype),
    )
    freqs = 10000.0 ** (-torch.arange(0, D, 2) / D)
    angles = torch.arange(2 * seq_local)[:, None] * freqs
    cos, sin = (
        _bf16(f(angles).repeat_interleave(2, -1)).view(2, seq_local, D)
        for f in (torch.cos, torch.sin)
    )
    return x, params, cos, sin


def _run(x, params, cos, sin, kv_seq_len, *, weights_kn, axis_size=2, **kwargs):
    mesh = Mesh(np.array(jax.devices()[:axis_size]), ("uly",))
    scale, shift, w, b = (_jax(p) for p in params[:4])
    wq, wk = (
        jnp.asarray(
            p.float().numpy(),
            jnp.float32 if p.dtype == torch.float32 else jnp.bfloat16,
        )
        for p in params[4:]
    )

    def _body(xs, cs, ss):
        out = qkv.qkv_norm_rope_uly_split(
            xs[0],
            scale,
            shift,
            w.T if weights_kn else w,
            b,
            wq,
            wk,
            cs[0],
            ss[0],
            kv_seq_len=kv_seq_len,
            eps_norm1=EPS,
            eps_qk=EPS,
            q_scale=Q_SCALE,
            weights_kn=weights_kn,
            **kwargs,
        )
        return jax.tree.map(lambda t: t[None], out)

    return jax.jit(
        jax.shard_map(
            _body, mesh=mesh, in_specs=P("uly"), out_specs=P("uly"), check_vma=False
        )
    )(_jax(x), _jax(cos), _jax(sin))


@pytest.mark.tpu_test
@pytest.mark.skipif(len(jax.devices()) < 2, reason="needs at least 2 JAX devices")
@pytest.mark.parametrize(
    ("seq_local", "kv_seq_len", "weights_kn", "norm_dtype"),
    [
        (512, None, False, torch.bfloat16),
        (768, 768 + 600, True, torch.bfloat16),
        (512, None, True, torch.float32),
    ],
    ids=["no_padding", "padding", "fp32_norm_weights"],
)
def test_matches_the_unfused_modules(seq_local, kv_seq_len, weights_kn, norm_dtype):
    x, params, cos, sin = _inputs(seq_local, norm_dtype=norm_dtype)
    valid = (seq_local, (kv_seq_len or 2 * seq_local) - seq_local)
    ref = [_reference(x[u], *params, cos[u], sin[u], valid[u]) for u in range(2)]
    out = _run(x, params, cos, sin, kv_seq_len, weights_kn=weights_kn)
    for name, i in (("q", 0), ("k", 1), ("v", 2), ("stats", 3)):
        # The all-to-all gives device u the heads of half u from both shards.
        want = torch.stack([r[i] for r in ref]).float().numpy()
        want = want.reshape(2, 2, H // 2, *want.shape[2:]).swapaxes(0, 1)
        want = want.reshape(2, H, *want.shape[3:])
        got = np.asarray(out[i], np.float32)
        assert got.shape == want.shape, name
        rel = np.linalg.norm(got - want) / np.linalg.norm(want)
        assert rel < (1e-4 if name == "stats" else 5e-3), (name, rel)


@pytest.mark.parametrize(
    ("seq_local", "dim", "axis_size", "match"),
    [
        (384, DIM, 2, "not a multiple"),
        (512, 768, 2, "unsupported head_dim"),
        (512, DIM, 1, "Ulysses size must be 2"),
    ],
)
def test_unsupported_shapes_raise(seq_local, dim, axis_size, match):
    if len(jax.devices()) < axis_size:
        pytest.skip(f"needs at least {axis_size} JAX devices")
    x, params, cos, sin = _inputs(seq_local, dim=dim)
    x, cos, sin = x[:axis_size], cos[:axis_size], sin[:axis_size]
    with pytest.raises(ValueError, match=match):
        _run(x, params, cos, sin, None, weights_kn=False, axis_size=axis_size)
