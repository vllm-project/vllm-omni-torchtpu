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
"""CPU tests for the MiniMax-H3 fused q/k RMSNorm + RoPE TPU patch.

The vLLM-Omni transformer module is a stand-in exposing a
``MiniMaxH3Attention`` whose forward follows upstream's
(minimax_h3_transformer.py:655-748 at vllm-omni 0.32.0rc1) without the VDN and
VSA branches, registered in ``sys.modules`` under the upstream name. TPU
dispatch is exercised by forcing ``qk_rope._is_tpu``, and the Pallas kernel is
replaced by a PyTorch transcription of its math; everything runs on CPU.
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_omni_torchtpu import rope as omni_rope
from vllm_omni_torchtpu.patches import minimax_h3
from vllm_omni_torchtpu.patches.minimax_h3 import compat, denoise, qk_rope

HEAD_DIM, ROT_DIM, HEADS, HIDDEN, EPS = 128, 96, 2, 64, 1e-6


def _install(monkeypatch, module: types.ModuleType) -> types.ModuleType:
    monkeypatch.setitem(sys.modules, module.__name__, module)
    if module.__name__ == qk_rope.TRANSFORMER_MODULE:
        monkeypatch.setitem(sys.modules, qk_rope.BLOCKS_MODULE, None)
    return module


def _force_tpu(monkeypatch) -> None:
    """Dispatch every tensor as a torch_tpu tensor (the math stays on CPU)."""
    monkeypatch.setattr(qk_rope, "_is_tpu", lambda value: True)


def _capture_logs(monkeypatch) -> tuple[list[str], list[str]]:
    infos: list[str] = []
    warnings: list[str] = []

    def _fmt(msg, *args):
        return msg % args if args else str(msg)

    monkeypatch.setattr(
        qk_rope.logger, "info", lambda msg, *a: infos.append(_fmt(msg, *a))
    )
    monkeypatch.setattr(
        qk_rope.logger, "warning", lambda msg, *a: warnings.append(_fmt(msg, *a))
    )
    monkeypatch.setattr(
        qk_rope.logger, "warning_once", lambda msg, *a: warnings.append(_fmt(msg, *a))
    )
    return infos, warnings


def _apply_rope_table(x, rope_table, rotary_dim):
    """fused_qk_norm_rope.py:50-103, half-split mode, x-dtype arithmetic."""
    half = rotary_dim // 2
    cos = rope_table[..., :half].to(x.dtype).unsqueeze(1)
    sin = rope_table[..., half:].to(x.dtype).unsqueeze(1)
    first, second = x[..., :half], x[..., half:rotary_dim]
    return torch.cat(
        (first * cos - second * sin, second * cos + first * sin, x[..., rotary_dim:]),
        dim=-1,
    )


def _upstream_qk_norm_rope(q, k, wq, wk, rope_table, eps):
    """_eager_qk_norm_rope (fused_qk_norm_rope.py:301-320), the TPU path."""
    return tuple(
        _apply_rope_table(F.rms_norm(x, (HEAD_DIM,), w, eps), rope_table, ROT_DIM)
        for x, w in ((q, wq), (k, wk))
    )


def _half_split_rotate(head_dim, rotary_dim, dtype):
    """Same matrix as qk_norm_rope._half_split_rotate."""
    p = torch.zeros(head_dim, head_dim, dtype=dtype)
    first = torch.arange(rotary_dim // 2)
    p[first + rotary_dim // 2, first] = -1.0
    p[first, first + rotary_dim // 2] = 1.0
    return p


def _kernel_math(qkv, wq, wk, cos, sin, eps, head_dim, rotary_dim):
    """PyTorch transcription of qk_norm_rope._per_head_kernel."""
    rows, width = qkv.shape
    dim = width // 3
    p = _half_split_rotate(head_dim, rotary_dim, torch.float32)
    outs = []
    for j, w in ((0, wq), (1, wk)):
        x = qkv[:, j * dim : (j + 1) * dim].float().reshape(rows, -1, head_dim)
        inv_rms = torch.rsqrt(x.square().sum(-1, keepdim=True) / head_dim + eps)
        y = (x * inv_rms * w.float()).to(torch.bfloat16).float()
        out = y * cos.float()[:, None] + (y @ p) * sin.float()[:, None]
        outs.append(out.to(qkv.dtype).reshape(rows, dim))
    return tuple(outs)


def _rope_table(rows, seed=1):
    gen = torch.Generator().manual_seed(seed)
    theta = torch.randint(0, 64, (rows, 1), generator=gen).float() * (
        1.0 / 10000 ** (torch.arange(ROT_DIM // 2) / (ROT_DIM // 2))
    )
    return torch.cat((theta.cos(), theta.sin()), -1).to(torch.bfloat16)


class _Norm:
    def __init__(self, weight):
        self.weight = weight.to(torch.bfloat16)
        self.variance_epsilon = EPS


def _fake_transformer_module(monkeypatch) -> types.ModuleType:
    module = types.ModuleType(qk_rope.TRANSFORMER_MODULE)

    class MiniMaxH3Attention:
        def __init__(self):
            gen = torch.Generator().manual_seed(0)
            inner = HEADS * HEAD_DIM
            self.num_heads = self.num_kv_heads = HEADS
            self.head_dim, self.rot_dim = HEAD_DIM, ROT_DIM
            self.w_qkv = (torch.randn(HIDDEN, 3 * inner, generator=gen) / 4).to(
                torch.bfloat16
            )
            self.w_out = (torch.randn(inner, HIDDEN, generator=gen) / 16).to(
                torch.bfloat16
            )
            self.q_norm = _Norm(1 + 0.1 * torch.randn(HEAD_DIM, generator=gen))
            self.k_norm = _Norm(1 + 0.1 * torch.randn(HEAD_DIM, generator=gen))
            self.rope = SimpleNamespace(is_neox_style=True)
            self.vdn = None
            self.to_gate_compress = None
            self.attention_calls = []

        def qkv_proj(self, x):
            return x @ self.w_qkv, None

        def out_proj(self, x):
            return x @ self.w_out, None

        def _run_packed_attention(self, q, k, v, **kwargs):
            self.attention_calls.append((q, k, v, kwargs))
            return q + k + v

        def forward(
            self,
            x,
            *,
            rope_table,
            cu_seqlens,
            max_seqlen,
            packed_total=None,
            num_requests=1,
            sp_seq_lens=None,
            video_layout=None,
            vsa_prefix_segments=(),
            vdn_window=None,
        ):
            total = x.shape[0]
            qkv, _ = self.qkv_proj(x)
            size = self.num_heads * self.head_dim
            q, k, v = qkv.split([size, size, size], dim=-1)
            q = q.view(total, self.num_heads, self.head_dim)
            k = k.view(total, self.num_kv_heads, self.head_dim)
            v = v.view(total, self.num_kv_heads, self.head_dim)
            if rope_table is None:
                q = F.rms_norm(q, (HEAD_DIM,), self.q_norm.weight, EPS)
                k = F.rms_norm(k, (HEAD_DIM,), self.k_norm.weight, EPS)
            else:
                q, k = _upstream_qk_norm_rope(
                    q,
                    k,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    rope_table,
                    self.q_norm.variance_epsilon,
                )
            out = self._run_packed_attention(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                packed_total=packed_total if packed_total is not None else q.shape[0],
                num_requests=num_requests,
                video_layout=video_layout,
                vsa_prefix_segments=vsa_prefix_segments,
                gate_compress=None,
                vdn_window=vdn_window,
            )
            out = out.reshape(total, self.num_heads * self.head_dim)
            out, _ = self.out_proj(out)
            return out

    module.MiniMaxH3Attention = MiniMaxH3Attention
    return _install(monkeypatch, module)


def _inputs(rows=40):
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
    kwargs = dict(cu_seqlens=torch.tensor([0, rows - 3, rows]), max_seqlen=rows - 3)
    return x, _rope_table(rows), kwargs


@pytest.fixture
def fused_calls(monkeypatch):
    calls = []

    def fused(*args):
        calls.append(args)
        return _kernel_math(*args)

    monkeypatch.setattr(qk_rope, "_fused_h3_qk_norm_rope", fused)
    return calls


def test_rope_tables_rotate_like_upstream_half_split():
    rows = 33
    gen = torch.Generator().manual_seed(3)
    y = torch.randn(rows, HEADS, HEAD_DIM, generator=gen, dtype=torch.float64)
    table = _rope_table(rows).double()
    cos, sin = qk_rope.h3_rope_tables(table, HEAD_DIM)
    assert cos.shape == sin.shape == (rows, HEAD_DIM)
    assert torch.equal(cos[:, ROT_DIM:], torch.ones(rows, HEAD_DIM - ROT_DIM).double())
    assert torch.equal(sin[:, ROT_DIM:], torch.zeros(rows, HEAD_DIM - ROT_DIM).double())
    p = _half_split_rotate(HEAD_DIM, ROT_DIM, torch.float64)
    rotated = y * cos[:, None] + (y @ p) * sin[:, None]
    # One +-1 term per permuted lane: the same products and sums as upstream.
    assert torch.equal(rotated, _apply_rope_table(y, table, ROT_DIM))


def test_rope_tables_cached_per_table_object():
    first = _rope_table(8)
    tables = qk_rope.h3_rope_tables(first, HEAD_DIM)
    assert qk_rope.h3_rope_tables(first, HEAD_DIM) is tables
    second = first.clone()
    rebuilt = qk_rope.h3_rope_tables(second, HEAD_DIM)
    assert rebuilt is not tables
    assert torch.equal(rebuilt[0], tables[0]) and torch.equal(rebuilt[1], tables[1])
    del second, rebuilt
    # A dead entry never matches a new table that reuses its id.
    assert qk_rope.h3_rope_tables(first, HEAD_DIM) is not tables

    del first
    assert qk_rope._H3_ROPE_TABLES == [None, None]


def test_supported_gate(monkeypatch):
    module = _fake_transformer_module(monkeypatch)
    attn = module.MiniMaxH3Attention()
    x, table, kwargs = _inputs()
    supported = qk_rope.h3_fused_qk_norm_rope_supported
    # CPU tensors keep the upstream forward.
    assert not supported(attn, x, table, kwargs)
    _force_tpu(monkeypatch)
    assert supported(attn, x, table, kwargs)
    assert supported(attn, x, table, {**kwargs, "packed_total": 64, "num_requests": 1})
    assert not supported(attn, x, None, kwargs)  # token refiner
    assert not supported(attn, x, table, {**kwargs, "vdn_window": object()})
    assert not supported(attn, x, table, {**kwargs, "new_upstream_arg": 1})
    assert not supported(attn, x, table, {"cu_seqlens": kwargs["cu_seqlens"]})
    assert not supported(attn, x.float(), table, kwargs)
    assert not supported(attn, x, table.float(), kwargs)
    assert not supported(attn, x, table[:-1], kwargs)
    assert not supported(attn, x, _rope_table(40)[:, :64], kwargs)
    assert not supported(attn, x[:0], table[:0], kwargs)
    for name, value in (
        ("vdn", object()),
        ("to_gate_compress", object()),
        ("head_dim", 64),
        ("rot_dim", 128),
        ("num_kv_heads", 1),
        ("rope", SimpleNamespace(is_neox_style=False)),
        ("q_norm", _Norm(torch.ones(HEADS * HEAD_DIM))),
        ("q_norm", SimpleNamespace(weight=torch.ones(HEAD_DIM), variance_epsilon=EPS)),
        ("k_norm", SimpleNamespace(weight=None)),
    ):
        changed = module.MiniMaxH3Attention()
        setattr(changed, name, value)
        assert not supported(changed, x, table, kwargs), name


def test_patch_installs_idempotent_and_logs(monkeypatch):
    infos, warnings = _capture_logs(monkeypatch)
    module = _fake_transformer_module(monkeypatch)
    cls = module.MiniMaxH3Attention
    original = cls.forward
    assert qk_rope.patch_attention_fused_qk_norm_rope()
    assert "minimax_h3 patch installed: patch_attention_fused_qk_norm_rope" in infos
    assert cls._tpu_orig_forward is original
    assert cls.forward is not original and cls.forward.__wrapped__ is original
    patched = cls.forward
    assert not qk_rope.patch_attention_fused_qk_norm_rope()
    assert cls.forward is patched
    assert not warnings

    monkeypatch.setitem(sys.modules, compat.PIPELINE_MODULE, None)
    monkeypatch.setitem(sys.modules, qk_rope.TRANSFORMER_MODULE, None)
    monkeypatch.setitem(sys.modules, qk_rope.BLOCKS_MODULE, None)
    assert qk_rope.patch_attention_fused_qk_norm_rope() is False
    assert not warnings  # module unloaded and pipeline unloaded: debug only

    empty = types.ModuleType(qk_rope.TRANSFORMER_MODULE)
    _install(monkeypatch, empty)
    assert qk_rope.patch_attention_fused_qk_norm_rope() is False
    assert any(
        "minimax_h3 patch skipped: patch_attention_fused_qk_norm_rope:" in w
        and qk_rope.TRANSFORMER_MODULE in w
        and qk_rope.BLOCKS_MODULE not in w
        for w in warnings
    )

    # When both modules are loaded, BLOCKS_MODULE takes precedence.
    class _BlocksAttn:
        def forward(self, x, *, rope_table, **kw):
            return x

    class _TransformerAttn:
        def forward(self, x, *, rope_table, **kw):
            return x

    blocks_mod = types.ModuleType(qk_rope.BLOCKS_MODULE)
    blocks_mod.MiniMaxH3Attention = _BlocksAttn
    tx_mod = types.ModuleType(qk_rope.TRANSFORMER_MODULE)
    tx_mod.MiniMaxH3Attention = _TransformerAttn
    monkeypatch.setitem(sys.modules, qk_rope.BLOCKS_MODULE, blocks_mod)
    monkeypatch.setitem(sys.modules, qk_rope.TRANSFORMER_MODULE, tx_mod)
    assert qk_rope.patch_attention_fused_qk_norm_rope() is True
    assert "_tpu_orig_forward" in _BlocksAttn.__dict__
    assert "_tpu_orig_forward" not in _TransformerAttn.__dict__

    # Empty blocks + empty transformer warns naming both searched modules.
    warnings.clear()
    monkeypatch.setitem(
        sys.modules, qk_rope.BLOCKS_MODULE, types.ModuleType(qk_rope.BLOCKS_MODULE)
    )
    monkeypatch.setitem(sys.modules, qk_rope.TRANSFORMER_MODULE, empty)
    assert qk_rope.patch_attention_fused_qk_norm_rope() is False
    assert any(
        f"{qk_rope.BLOCKS_MODULE}, {qk_rope.TRANSFORMER_MODULE}" in w for w in warnings
    )


def test_cpu_and_unsupported_calls_keep_upstream_forward(monkeypatch, fused_calls):
    _, warnings = _capture_logs(monkeypatch)
    module = _fake_transformer_module(monkeypatch)
    cls = module.MiniMaxH3Attention
    original = cls.forward
    assert qk_rope.patch_attention_fused_qk_norm_rope()
    attn = cls()
    x, table, kwargs = _inputs()
    for rope_table in (table, None):
        want = original(attn, x, rope_table=rope_table, **kwargs)
        assert torch.equal(attn.forward(x, rope_table=rope_table, **kwargs), want)
    assert not warnings  # CPU calls never warn

    _force_tpu(monkeypatch)
    # Token refiner (rope_table=None) keeps upstream silently without warning.
    want_refiner = original(attn, x, rope_table=None, **kwargs)
    got_refiner = cls.forward(attn, x, rope_table=None, **kwargs)
    assert torch.equal(got_refiner, want_refiner)
    assert not warnings

    # Unsupported TPU call (e.g. vdn_window) logs a skip warning once.
    extra = {"vdn_window": object()}
    want = original(attn, x, rope_table=table, **kwargs, **extra)
    got = cls.forward(attn, x, rope_table=table, **kwargs, **extra)
    assert torch.equal(got, want)
    assert any(
        "minimax_h3 patch skipped: patch_attention_fused_qk_norm_rope:" in w
        for w in warnings
    )
    assert fused_calls == []


def test_tpu_forward_uses_fused_kernel(monkeypatch, fused_calls):
    module = _fake_transformer_module(monkeypatch)
    cls = module.MiniMaxH3Attention
    original = cls.forward
    assert qk_rope.patch_attention_fused_qk_norm_rope()
    _force_tpu(monkeypatch)
    attn = cls()
    x, table, kwargs = _inputs()
    video_layout = object()
    call_kwargs = dict(**kwargs, video_layout=video_layout, vsa_prefix_segments=(3,))
    want = original(attn, x, rope_table=table, **call_kwargs)
    ref_q, ref_k, ref_v, ref_kwargs = attn.attention_calls.pop()
    got = cls.forward(attn, x, rope_table=table, **call_kwargs)
    q, k, v, got_kwargs = attn.attention_calls.pop()

    (args,) = fused_calls
    qkv, wq, wk, cos, sin, eps, head_dim, rot_dim = args
    assert qkv.shape == (x.shape[0], 3 * HEADS * HEAD_DIM)
    assert wq is attn.q_norm.weight and wk is attn.k_norm.weight
    tables = qk_rope.h3_rope_tables(table, HEAD_DIM)
    assert cos is tables[0] and sin is tables[1]
    assert (eps, head_dim, rot_dim) == (EPS, HEAD_DIM, ROT_DIM)
    assert got_kwargs == ref_kwargs
    assert got_kwargs["packed_total"] == x.shape[0]
    assert got_kwargs["video_layout"] is video_layout
    assert got.shape == want.shape
    assert torch.equal(v, ref_v)
    # f32 rotate with one rounding vs upstream's bf16 eager chain.
    for out, ref in ((q, ref_q), (k, ref_k)):
        assert out.shape == ref.shape and out.dtype == ref.dtype
        diff = (out.float() - ref.float()).abs()
        assert diff.max() <= 2 * 2.0**-7 * ref.float().abs().max(), diff.max()
        assert diff.mean() < 1e-2, diff.mean()


def test_rope_op_builders_use_module_global_cache(monkeypatch):
    """MiniMax-H3 op builder uses a Dynamo-safe module global, not functools.cache."""
    assert not hasattr(omni_rope._minimax_h3_qk_norm_rope_op, "cache_info")

    sentinel = object()
    builds = []

    def fake_build():
        builds.append(1)
        return sentinel

    monkeypatch.setattr(omni_rope, "_minimax_h3_qk_norm_rope", None)
    monkeypatch.setattr(omni_rope, "_build_minimax_h3_qk_norm_rope_op", fake_build)
    assert omni_rope._minimax_h3_qk_norm_rope_op() is sentinel
    assert omni_rope._minimax_h3_qk_norm_rope_op() is sentinel
    assert builds == [1]


def test_apply_installs_fused_qk_norm_rope_patch(monkeypatch):
    # Minimal pipeline_minimax_h3 stand-in (as in test_minimax_h3_opt.py).
    pipeline = types.ModuleType(compat.PIPELINE_MODULE)
    pipeline.dist = torch.distributed

    def _broadcast_tensor(tensor, *, dtype, device):
        raise AssertionError("unpatched _broadcast_tensor")

    class MiniMaxH3Pipeline:
        def _encoder_group_broadcast_tensor(self, tensor, *, dtype, device):
            raise AssertionError("unpatched")

        def _distribute_encode_inputs(self, ids, vision_kwargs):
            raise AssertionError("unpatched")

    pipeline._broadcast_tensor = _broadcast_tensor
    pipeline.MiniMaxH3Pipeline = MiniMaxH3Pipeline
    _install(monkeypatch, pipeline)
    for name in (
        compat.INDEXED_MODULATION_MODULE,
        denoise.ADALN_CACHE_MODULE,
        denoise.DENOISE_LOOP_MODULE,
        denoise.SCHEDULER_MODULE,
    ):
        monkeypatch.setitem(sys.modules, name, None)
    module = _fake_transformer_module(monkeypatch)
    original = module.MiniMaxH3Attention.forward
    assert minimax_h3.apply_minimax_h3_patches()
    assert module.MiniMaxH3Attention._tpu_orig_forward is original
    assert not minimax_h3.apply_minimax_h3_patches()


def test_attention_forward_kwargs_guard_matches_v034_block():
    expected_12 = frozenset(
        {
            "rope_table",
            "cu_seqlens",
            "max_seqlen",
            "packed_total",
            "num_requests",
            "sp_seq_lens",
            "video_layout",
            "vsa_prefix_segments",
            "reference_kv_state",
            "reference_kv_layer_index",
            "reference_kv_compact",
            "vdn_window",
        }
    )
    assert expected_12 == qk_rope._H3_ATTENTION_FORWARD_KWARGS


def test_real_v034_dit_block_fused_and_fallbacks(monkeypatch, fused_calls):
    """Drive the real v0.34.0 MiniMaxH3DiTBlock -> MiniMaxH3Attention call site.

    Verifies (a) the fused path runs in the default config (where
    MiniMaxH3DiTBlock passes reference_kv_layer_index=self.layer_index), and
    (b) upstream MiniMaxH3Attention.forward runs when reference_kv_state,
    reference_kv_compact, or vdn_window is active.
    """
    blocks = pytest.importorskip(
        "vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks"
    )
    attn_cls = blocks.MiniMaxH3Attention
    block_cls = blocks.MiniMaxH3DiTBlock

    orig_forward = attn_cls.__dict__.get("_tpu_orig_forward", attn_cls.forward)
    monkeypatch.setattr(attn_cls, "forward", orig_forward)
    monkeypatch.delattr(attn_cls, "_tpu_orig_forward", raising=False)
    monkeypatch.setitem(sys.modules, qk_rope.BLOCKS_MODULE, blocks)
    monkeypatch.setitem(sys.modules, qk_rope.TRANSFORMER_MODULE, None)
    assert qk_rope.patch_attention_fused_qk_norm_rope()
    _force_tpu(monkeypatch)

    hidden = HEADS * HEAD_DIM
    rows = 16
    gen = torch.Generator().manual_seed(7)

    class _SimpleNorm:
        def __init__(self, dim: int):
            self.weight = torch.ones(dim, dtype=torch.bfloat16)
            self.variance_epsilon = EPS

        def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.rms_norm(
                tensor, (tensor.shape[-1],), self.weight, self.variance_epsilon
            )

    def _build_block(*, with_vdn: bool = False):
        attn = object.__new__(attn_cls)
        torch.nn.Module.__init__(attn)
        attn.num_heads = HEADS
        attn.num_kv_heads = HEADS
        attn.head_dim = HEAD_DIM
        attn.rot_dim = ROT_DIM
        attn._prefix = "blocks.3.attn"
        attn.to_gate_compress = None
        attn.rope = SimpleNamespace(is_neox_style=True)
        attn.q_norm = _SimpleNorm(HEAD_DIM)
        attn.k_norm = _SimpleNorm(HEAD_DIM)
        attn.qkv_proj = lambda h: (torch.cat((h, h, h), dim=-1), None)
        attn.out_proj = lambda h: (h, None)
        packed_calls = []

        def _record_packed(q, k, v, **kw):
            packed_calls.append((q, k, v, kw))
            return q

        attn._run_packed_attention = _record_packed
        vdn_calls = []
        if with_vdn:
            attn.vdn = SimpleNamespace(
                gate_softmax=lambda out, h: out,
                add_linear=lambda out, h, q_raw, k_raw, v, win: (
                    vdn_calls.append((q_raw.shape, k_raw.shape, win)) or out
                ),
            )
        else:
            attn.vdn = None

        block = object.__new__(block_cls)
        torch.nn.Module.__init__(block)
        block.layer_index = 3
        block.norm1 = _SimpleNorm(hidden)
        block.norm2 = _SimpleNorm(hidden)
        block.adaln_proj = lambda t_emb: tuple(
            torch.zeros(t_emb.shape[0], hidden, dtype=torch.bfloat16) for _ in range(6)
        )
        block.attn = attn
        block.mlp = lambda h: h
        return block, packed_calls, vdn_calls

    x = torch.randn(rows, hidden, generator=gen, dtype=torch.bfloat16)
    t_emb = torch.zeros(2, 16, dtype=torch.bfloat16)
    combined_indices = torch.zeros(rows, dtype=torch.long)
    rope_table = _rope_table(rows)
    cu_seqlens = torch.tensor([0, rows], dtype=torch.int32)

    # (a) Default config: fused path is taken.
    block, packed_calls, _ = _build_block(with_vdn=False)
    out_default = block(
        x,
        t_emb=t_emb,
        combined_indices=combined_indices,
        rope_table=rope_table,
        cu_seqlens=cu_seqlens,
        max_seqlen=rows,
        packed_total=rows,
    )
    assert out_default.shape == x.shape
    assert len(fused_calls) == 1
    assert len(packed_calls) == 1
    assert packed_calls[0][3]["reference_kv_layer_index"] == 3
    assert packed_calls[0][3]["reference_kv_state"] is None
    assert packed_calls[0][3]["reference_kv_compact"] is False

    # (b1) reference_kv_state active: fallback to upstream attention path.
    fused_calls.clear()
    packed_calls.clear()
    skip_calls = []
    ref_state = SimpleNamespace(
        local_sequence_rows=rows,
        record_projection_skip=lambda layer, local_rows, projected_rows: (
            skip_calls.append((layer, local_rows, projected_rows))
        ),
    )
    out_ref = block(
        x,
        t_emb=t_emb,
        combined_indices=combined_indices,
        rope_table=rope_table,
        cu_seqlens=cu_seqlens,
        max_seqlen=rows,
        packed_total=rows,
        reference_kv_state=ref_state,
    )
    assert out_ref.shape == x.shape
    assert fused_calls == []
    assert packed_calls[0][3]["reference_kv_state"] is ref_state
    assert packed_calls[0][3]["reference_kv_layer_index"] == 3

    # (b2) reference_kv_compact active: fallback runs record_projection_skip.
    fused_calls.clear()
    packed_calls.clear()
    block(
        x,
        t_emb=t_emb,
        combined_indices=combined_indices,
        rope_table=rope_table,
        cu_seqlens=cu_seqlens,
        max_seqlen=rows,
        packed_total=rows,
        reference_kv_state=ref_state,
        reference_kv_compact=True,
    )
    assert fused_calls == []
    assert skip_calls == [(3, rows, rows)]

    # (b3) vdn_window set: fallback runs upstream _project_qkv and vdn.add_linear.
    fused_calls.clear()
    vdn_block, vdn_packed_calls, vdn_calls = _build_block(with_vdn=True)
    fake_window = SimpleNamespace(name="vdn_window")
    out_vdn = vdn_block(
        x,
        t_emb=t_emb,
        combined_indices=combined_indices,
        rope_table=rope_table,
        cu_seqlens=cu_seqlens,
        max_seqlen=rows,
        packed_total=rows,
        vdn_window=fake_window,
    )
    assert out_vdn.shape == x.shape
    assert fused_calls == []
    assert len(vdn_packed_calls) == 1
    assert vdn_packed_calls[0][3]["vdn_window"] is fake_window
    assert vdn_calls == [
        ((rows, HEADS, HEAD_DIM), (rows, HEADS, HEAD_DIM), fake_window)
    ]
