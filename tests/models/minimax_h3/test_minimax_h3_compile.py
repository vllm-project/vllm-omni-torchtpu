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
"""CPU tests for MiniMax-H3 regional DiT torch.compile on TPU.

Exercises the real upstream ``MiniMaxH3DiTBlock`` (``MiniMaxH3AdalnProj``,
``MiniMaxH3Attention``, ``MiniMaxH3MLP``) with MiniMax-H3's TPU patches
installed and the Pallas custom ops replaced by CPU ``@torch.library.custom_op``
reference implementations of identical signatures, verifying:
- ``torch._dynamo.explain`` traces one block as a single graph with 0 graph
  breaks for both padded (``valid_kv_length < packed_total``, including odd
  lengths) and unpadded (``valid_kv_length == packed_total``) sequences.
- ``TpuFlashAttentionBackend.supports_prefix_kv_slicing`` routes mask-free
  prefix key-padding through ``pallas::diffusion_flash_attention_kv_len``.
- Default-off behavior when ``VLLM_OMNI_COMPILE`` is unset.
- Idempotent (install-once) hook installation and atomic rollback on compile
  setup errors.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.compiler.config as compiler_config
import torch.nn.functional as F

from vllm_omni_torchtpu import attention as omni_attention
from vllm_omni_torchtpu import patches
from vllm_omni_torchtpu import platform as omni_platform
from vllm_omni_torchtpu import rope as omni_rope
from vllm_omni_torchtpu.patches import minimax_h3
from vllm_omni_torchtpu.patches.minimax_h3 import (
    compat,
    qk_rope,
)
from vllm_omni_torchtpu.patches.minimax_h3 import (
    compile as h3_compile,
)
from vllm_omni_torchtpu.platform import OmniTpuPlatform

_RUNNER = "vllm_omni.diffusion.worker.diffusion_model_runner"
_SPMD_UTIL = "torch_tpu._internal.distributed.spmd_util"

HEAD_DIM = 128
ROT_DIM = 96
NUM_HEADS = 2
HIDDEN_SIZE = NUM_HEADS * HEAD_DIM  # 256
TIME_DIM = 64
FFN_HIDDEN = 512
MODALITY_NUM = 3
EPS = 1e-6

_CALLS: dict[str, list[Any]] = {}


def _record(name: str, value: Any = 1) -> None:
    _CALLS.setdefault(name, []).append(value)


@pytest.fixture(autouse=True)
def _restore_split_hook(monkeypatch):
    # Regional tpu_compile_transformer installs _patch_sp_split_clone_shard on
    # vLLM-Omni's real split hook; undo it after each test so later tests
    # (e.g. tests/patches/test_ltx2.py) see the unpatched hook.
    try:
        from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks
    except ImportError:
        return
    hook_cls = sp_hooks.SequenceParallelSplitHook
    monkeypatch.setattr(hook_cls, "_prepare_sp_input", hook_cls._prepare_sp_input)


def _half_split_rotate(head_dim: int, rotary_dim: int, dtype: torch.dtype):
    p = torch.zeros(head_dim, head_dim, dtype=dtype)
    first = torch.arange(rotary_dim // 2)
    p[first + rotary_dim // 2, first] = -1.0
    p[first, first + rotary_dim // 2] = 1.0
    return p


@torch.library.custom_op("h3compiletest::minimax_h3_qk_norm_rope", mutates_args=())
def _fake_h3_qk_norm_rope(
    qkv: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    head_dim: int,
    rotary_dim: int,
    block_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _record("minimax_h3_qk_norm_rope", block_rows)
    rows, width = qkv.shape
    dim = width // 3
    p = _half_split_rotate(head_dim, rotary_dim, torch.float32)
    outs = []
    for idx, weight in ((0, wq), (1, wk)):
        x = qkv[:, idx * dim : (idx + 1) * dim].float().reshape(rows, -1, head_dim)
        inv_rms = torch.rsqrt(x.square().sum(-1, keepdim=True) / head_dim + eps)
        y = (x * inv_rms * weight.float()).to(torch.bfloat16).float()
        out = y * cos.float()[:, None] + (y @ p) * sin.float()[:, None]
        outs.append(out.to(qkv.dtype).reshape(rows, dim))
    return outs[0], outs[1]


@_fake_h3_qk_norm_rope.register_fake
def _(qkv, wq, wk, cos, sin, eps, head_dim, rotary_dim, block_rows):
    shape = (qkv.shape[0], qkv.shape[1] // 3)
    return qkv.new_empty(shape), qkv.new_empty(shape)


@torch.library.custom_op("h3compiletest::flash_attention", mutates_args=())
def _fake_flash_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    _record("flash_attention", tuple(k.shape))
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
    )
    return out.transpose(1, 2).contiguous()


@_fake_flash_attention.register_fake
def _(q, k, v, scale):
    return q.new_empty((*q.shape[:3], v.shape[-1]))


@torch.library.custom_op("h3compiletest::flash_attention_kv_len", mutates_args=())
def _fake_flash_attention_kv_len(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_len: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    _record("flash_attention_kv_len", kv_len.tolist())
    # Mask keys >= kv_len[b] exactly like the Pallas kernel.
    s_kv = k.shape[1]
    key_pos = torch.arange(s_kv, device=k.device)[None, :]
    mask = (key_pos < kv_len[:, None])[:, None, None, :]
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask,
        scale=scale,
    )
    return out.transpose(1, 2).contiguous()


@_fake_flash_attention_kv_len.register_fake
def _(q, k, v, kv_len, scale):
    return q.new_empty((*q.shape[:3], v.shape[-1]))


class _ParallelLinearStandin(torch.nn.Linear):
    """Returns ``(out, None)`` like vLLM's parallel linear layers."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return super().forward(x), None


class _RMSNormStandin(torch.nn.Module):
    def __init__(self, size: int, eps: float = EPS) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(size, dtype=torch.bfloat16))
        self.variance_epsilon = eps


class _AttentionLayerStandin(torch.nn.Module):
    """Stand-in for ``vllm_omni.diffusion.attention.layer.Attention``."""

    def __init__(self, impl: omni_attention.TpuFlashAttentionImpl) -> None:
        super().__init__()
        self.attn_backend = omni_attention.TpuFlashAttentionBackend
        self.attention = impl
        self.use_ring = False
        self.skip_sequence_parallel = True
        self._schedule_configured = False

    def effective_attention(self):
        return self.attention, self.attn_backend, None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        return self.attention.forward(query, key, value, attn_metadata)


def _build_small_h3_block(*, with_adaln_cache: bool = False):
    """Build a real upstream ``MiniMaxH3DiTBlock`` with small CPU weights.

    Avoids vLLM TP process-group initialization by binding plain CPU linear
    stand-ins onto real ``MiniMaxH3DiTBlock``, ``MiniMaxH3AdalnProj``,
    ``MiniMaxH3Attention``, and ``MiniMaxH3MLP`` instances so every upstream
    ``forward`` method runs verbatim under Dynamo.
    """
    from vllm_omni.diffusion.layers.activation import SiluAndMul
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3_mod

    torch.manual_seed(0)

    # AdalnProj
    adaln = h3_mod.MiniMaxH3AdalnProj.__new__(h3_mod.MiniMaxH3AdalnProj)
    torch.nn.Module.__init__(adaln)
    adaln._adaln_cache = (
        SimpleNamespace(
            max_bytes=256 * 1024 * 1024,
            offload_weights=False,
            sidecar=None,
            project=lambda _name, _lin, _t, compute: compute(),
        )
        if with_adaln_cache
        else None
    )
    adaln._offload_weights = False
    adaln._weight_stager = None
    adaln._host_signature = None
    adaln._cache_name = "blocks.0.adaln_proj.linear"
    adaln.expand_ratio = 6
    adaln.modality_num = MODALITY_NUM
    adaln.hidden_size = HIDDEN_SIZE
    adaln.linear = _ParallelLinearStandin(
        TIME_DIM, 6 * HIDDEN_SIZE * MODALITY_NUM, bias=True, dtype=torch.bfloat16
    )

    # Attention
    attn = h3_mod.MiniMaxH3Attention.__new__(h3_mod.MiniMaxH3Attention)
    torch.nn.Module.__init__(attn)
    attn._prefix = "blocks.0.attn"
    attn.num_heads = NUM_HEADS
    attn.num_kv_heads = NUM_HEADS
    attn.head_dim = HEAD_DIM
    attn.rot_dim = ROT_DIM
    attn.vdn = None
    attn.to_gate_compress = None
    attn.vsa_sparsity = None
    attn.vsa_tile_size = 64
    attn.vsa_ref_policy = None
    attn.vsa_ref_keep_rate = None
    attn.rope = SimpleNamespace(is_neox_style=True)
    attn.qkv_proj = _ParallelLinearStandin(
        HIDDEN_SIZE, 3 * HIDDEN_SIZE, bias=False, dtype=torch.bfloat16
    )
    attn.out_proj = _ParallelLinearStandin(
        HIDDEN_SIZE, HIDDEN_SIZE, bias=False, dtype=torch.bfloat16
    )
    attn.q_norm = _RMSNormStandin(HEAD_DIM, eps=EPS)
    attn.k_norm = _RMSNormStandin(HEAD_DIM, eps=EPS)
    impl = omni_attention.TpuFlashAttentionImpl(
        num_heads=NUM_HEADS,
        head_size=HEAD_DIM,
        softmax_scale=HEAD_DIM**-0.5,
    )
    attn.attention = _AttentionLayerStandin(impl)

    # MLP
    mlp = h3_mod.MiniMaxH3MLP.__new__(h3_mod.MiniMaxH3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.fc1 = _ParallelLinearStandin(
        HIDDEN_SIZE, 2 * FFN_HIDDEN, bias=False, dtype=torch.bfloat16
    )
    act = SiluAndMul.__new__(SiluAndMul)
    torch.nn.Module.__init__(act)
    act._forward_method = act.forward_native
    mlp.act_fn = act
    mlp.fc2 = _ParallelLinearStandin(
        FFN_HIDDEN, HIDDEN_SIZE, bias=False, dtype=torch.bfloat16
    )

    # DiTBlock
    block = h3_mod.MiniMaxH3DiTBlock.__new__(h3_mod.MiniMaxH3DiTBlock)
    torch.nn.Module.__init__(block)
    block.layer_index = 0
    block.norm1 = _RMSNormStandin(HIDDEN_SIZE, eps=EPS)
    block.norm2 = _RMSNormStandin(HIDDEN_SIZE, eps=EPS)
    block.attn = attn
    block.mlp = mlp
    block.adaln_proj = adaln
    return block


def _block_inputs(packed_total: int = 16, valid_kv: int = 11, seed: int = 1):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(packed_total, HIDDEN_SIZE, generator=gen, dtype=torch.bfloat16)
    t_emb = torch.randn(4, TIME_DIM, generator=gen, dtype=torch.bfloat16)
    combined_indices = torch.randint(
        0, 4 * MODALITY_NUM, (packed_total,), generator=gen, dtype=torch.long
    )
    theta = torch.randn(packed_total, ROT_DIM // 2, generator=gen)
    rope_table = torch.cat((theta.cos(), theta.sin()), dim=-1).to(torch.bfloat16)
    cu_seqlens = torch.tensor([0, valid_kv, packed_total], dtype=torch.int32)
    return x, {
        "t_emb": t_emb,
        "combined_indices": combined_indices,
        "rope_table": rope_table,
        "cu_seqlens": cu_seqlens,
        "max_seqlen": valid_kv,
        "packed_total": packed_total,
        "num_requests": 1,
    }


@pytest.fixture
def patched_h3_compile_env(monkeypatch):
    """Install all MiniMax-H3 compile-path patches with CPU reference ops."""
    from vllm_omni.diffusion.layers import indexed_modulation as idx_mod
    from vllm_omni.diffusion.models.minimax_h3 import (
        minimax_h3_blocks as h3_blocks_mod,
    )
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3_mod

    # Snapshot upstream attributes so monkeypatch restores them cleanly.
    orig_attn_cls = h3_mod.MiniMaxH3Attention
    orig_forward = orig_attn_cls.__dict__.get(
        "_tpu_orig_forward", orig_attn_cls.forward
    )
    orig_packed = orig_attn_cls.__dict__.get(
        "_tpu_orig_run_packed_attention", orig_attn_cls._run_packed_attention
    )
    monkeypatch.setattr(orig_attn_cls, "forward", orig_forward)
    monkeypatch.delattr(orig_attn_cls, "_tpu_orig_forward", raising=False)
    monkeypatch.setattr(orig_attn_cls, "_run_packed_attention", orig_packed)
    monkeypatch.delattr(orig_attn_cls, "_tpu_orig_run_packed_attention", raising=False)

    for fn_name, _, _ in compat.INDEXED_MODULATION_FUNCTIONS:
        marker = f"_tpu_orig_{fn_name}"
        orig_fn = getattr(idx_mod, marker, getattr(idx_mod, fn_name))
        monkeypatch.setattr(idx_mod, fn_name, orig_fn)
        monkeypatch.delattr(idx_mod, marker, raising=False)
        if hasattr(h3_mod, fn_name):
            monkeypatch.setattr(h3_mod, fn_name, orig_fn)
        if hasattr(h3_blocks_mod, fn_name):
            monkeypatch.setattr(h3_blocks_mod, fn_name, orig_fn)

    # Wire CPU reference custom ops into module globals (like _build_dit_ops_eagerly).
    monkeypatch.setattr(omni_rope, "_minimax_h3_qk_norm_rope", _fake_h3_qk_norm_rope)
    monkeypatch.setattr(omni_attention, "_flash_attention", _fake_flash_attention)
    monkeypatch.setattr(
        omni_attention, "_flash_attention_kv_len", _fake_flash_attention_kv_len
    )
    monkeypatch.setattr(
        qk_rope, "_minimax_h3_qk_norm_rope_fn", omni_rope.minimax_h3_qk_norm_rope
    )
    monkeypatch.setattr(qk_rope, "_H3_ROPE_TABLES", [None, None])
    # Exercise TPU branches on CPU tensors.
    monkeypatch.setattr(qk_rope, "_is_tpu", lambda value: True)
    monkeypatch.setattr(h3_compile, "_is_tpu", lambda value: True)
    monkeypatch.setattr(compat, "upstream_handles_device", lambda tensor: False)

    assert compat.patch_indexed_modulation() is True
    assert qk_rope.patch_attention_fused_qk_norm_rope() is True
    assert h3_compile.patch_packed_attention_compile_through() is True

    torch._dynamo.reset()
    _CALLS.clear()
    yield h3_mod
    torch._dynamo.reset()
    _CALLS.clear()


# --------------------------------------------------------------------------
# 1. Dynamo graph-break tests on a real MiniMaxH3DiTBlock
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("packed_total", "valid_kv", "expected_attn_op"),
    [
        (16, 11, "flash_attention_kv_len"),
        (16, 16, "flash_attention"),
    ],
    ids=["padded_odd_kv_len", "unpadded_full_kv"],
)
def test_h3_dit_block_dynamo_explain_zero_graph_breaks(
    patched_h3_compile_env, packed_total, valid_kv, expected_attn_op
):
    """One MiniMaxH3DiTBlock traces as a single graph with 0 graph breaks."""
    block = _build_small_h3_block(with_adaln_cache=False)
    x, kwargs = _block_inputs(packed_total=packed_total, valid_kv=valid_kv)

    # Pre-populate _H3_ROPE_TABLES with a real weakref (from an eager call) to
    # confirm Dynamo never touches the weakref cache while tracing.
    qk_rope.h3_rope_tables(kwargs["rope_table"], HEAD_DIM)
    assert qk_rope._H3_ROPE_TABLES[0] is not None
    saved_cache_ref = qk_rope._H3_ROPE_TABLES[0]

    with torch.no_grad():
        eager = block(x, **kwargs)
    eager_calls = {k: list(v) for k, v in _CALLS.items()}
    assert list(eager_calls) == ["minimax_h3_qk_norm_rope", expected_attn_op]
    if expected_attn_op == "flash_attention_kv_len":
        assert eager_calls["flash_attention_kv_len"] == [[valid_kv]]

    _CALLS.clear()
    with torch.no_grad():
        explanation = torch._dynamo.explain(block)(x, **kwargs)
    assert explanation.graph_count == 1, explanation
    assert explanation.graph_break_count == 0, explanation.break_reasons

    # Verify the captured FX graph executes our custom ops and matches eager.
    graphs = []

    def recording_backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    _CALLS.clear()
    compiled = torch.compile(
        block, backend=recording_backend, fullgraph=True, dynamic=False
    )
    with torch.no_grad():
        out = compiled(x, **kwargs)
    assert len(graphs) == 1
    # Compiled mode always routes through flash_attention_kv_len with a device
    # tensor sliced from cu_seqlens[1:2] so different prompt lengths sharing
    # packed_total reuse one compiled graph.
    assert _CALLS["minimax_h3_qk_norm_rope"] == eager_calls["minimax_h3_qk_norm_rope"]
    assert _CALLS["flash_attention_kv_len"] == [[valid_kv]]
    targets = {str(n.target) for n in graphs[0].graph.nodes if n.op == "call_function"}
    assert any("h3compiletest.minimax_h3_qk_norm_rope" in t for t in targets), targets
    assert any("h3compiletest.flash_attention_kv_len" in t for t in targets), targets
    torch.testing.assert_close(out, eager, rtol=0, atol=0)
    # Tracing did not overwrite the module-level weakref cache.
    assert qk_rope._H3_ROPE_TABLES[0] is saved_cache_ref


def test_h3_dit_block_does_not_recompile_across_steps(patched_h3_compile_env):
    """Static-shape dynamic=False regional compile does not recompile on later steps."""
    block = _build_small_h3_block(with_adaln_cache=False)
    compiled = torch.compile(block, backend="eager", fullgraph=True, dynamic=False)
    x0, kw0 = _block_inputs(packed_total=16, valid_kv=11, seed=1)
    with torch.no_grad():
        compiled(x0, **kw0)
        with torch._dynamo.config.patch(error_on_recompile=True):
            for step in range(2, 5):
                xs, kws = _block_inputs(packed_total=16, valid_kv=11, seed=step)
                compiled(xs, **kws)


def test_h3_dit_block_does_not_recompile_across_prompt_lengths(
    patched_h3_compile_env,
):
    """Distinct prompt lengths at the same packed_total reuse one compiled graph."""
    block = _build_small_h3_block(with_adaln_cache=False)
    graphs = []

    def recording_backend(gm, example_inputs):
        del example_inputs
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(
        block, backend=recording_backend, fullgraph=True, dynamic=False
    )
    lengths = (11, 13, 16)
    eagers = []
    inputs = []
    with torch.no_grad():
        for idx, valid_kv in enumerate(lengths):
            xi, kwi = _block_inputs(packed_total=16, valid_kv=valid_kv, seed=idx + 10)
            inputs.append((xi, kwi))
            eagers.append(block(xi, **kwi))

        _CALLS.clear()
        out0 = compiled(inputs[0][0], **inputs[0][1])
        torch.testing.assert_close(out0, eagers[0], rtol=0, atol=0)
        assert len(graphs) == 1

        with torch._dynamo.config.patch(error_on_recompile=True):
            for (xi, kwi), eager in zip(inputs[1:], eagers[1:]):
                out = compiled(xi, **kwi)
                torch.testing.assert_close(out, eager, rtol=0, atol=0)

    assert len(graphs) == 1
    assert _CALLS["flash_attention_kv_len"] == [[11], [13], [16]]


def test_h3_adaln_cache_detach_removes_graph_break(patched_h3_compile_env):
    """Clearing ExactProjectionCache removes the _project_cached graph break."""
    block = _build_small_h3_block(with_adaln_cache=True)
    x, kwargs = _block_inputs(packed_total=16, valid_kv=11)

    with torch.no_grad():
        expl_with_cache = torch._dynamo.explain(block)(x, **kwargs)
    assert expl_with_cache.graph_break_count >= 1

    model = SimpleNamespace(
        adaln_cache=block.adaln_proj._adaln_cache,
        _adaln_offload=False,
        modules=lambda: [block, block.adaln_proj],
    )
    saved = h3_compile.disable_tpu_adaln_cache(model)
    assert model.adaln_cache is None
    assert block.adaln_proj._adaln_cache is None

    torch._dynamo.reset()
    with torch.no_grad():
        expl_without_cache = torch._dynamo.explain(block)(x, **kwargs)
    assert expl_without_cache.graph_count == 1
    assert expl_without_cache.graph_break_count == 0

    h3_compile.restore_tpu_adaln_cache(saved)
    assert model.adaln_cache is not None
    assert block.adaln_proj._adaln_cache is model.adaln_cache


# --------------------------------------------------------------------------
# 2. Regional compile hook, default-off behavior, idempotency, and rollback
# --------------------------------------------------------------------------


def _make_fake_h3_model(n_blocks: int = 2, *, offload: bool = False, sidecar=None):
    class MiniMaxH3DiTBlock(torch.nn.Module):
        def __init__(self, cache):
            super().__init__()
            self.seen_offsets = []
            self.adaln_proj = torch.nn.Module()
            self.adaln_proj._adaln_cache = cache

        def forward(self, x):
            self.seen_offsets.append(x.storage_offset())
            return x + 1.0

    class MiniMaxH3DiTModel(torch.nn.Module):
        _repeated_blocks = ["MiniMaxH3DiTBlock"]

        def __init__(self):
            super().__init__()
            self.adaln_cache = SimpleNamespace(max_bytes=1024, sidecar=sidecar)
            self._adaln_offload = offload
            self.blocks = torch.nn.ModuleList(
                MiniMaxH3DiTBlock(self.adaln_cache) for _ in range(n_blocks)
            )

    return MiniMaxH3DiTModel()


def _install_fake_runner_and_spmd(monkeypatch):
    compiled = []

    def regionally_compile(model, *args, **kwargs):
        for _, block in model.named_modules():
            if type(block).__name__ in model._repeated_blocks:
                inner = block.forward
                compiled.append((inner, kwargs))
                block.forward = lambda *a, _f=inner, **k: _f(*a, **k)
        return model

    runner_mod = types.ModuleType(_RUNNER)
    runner_mod.compiled = compiled
    runner_mod.regionally_compile = MagicMock(side_effect=regionally_compile)

    class DiffusionModelRunner:
        def __init__(self, pipeline, enforce_eager=False):
            self.pipeline = None
            self._pipeline = pipeline
            self.od_config = SimpleNamespace(
                enforce_eager=enforce_eager,
                diffusion_compile_granularity="regional",
                diffusion_compile_dynamic=True,
            )

        def _compile_transformer(self, attr_name):
            raise AssertionError("patched TPU compiler must replace this")

        def load_model(self):
            self.pipeline = self._pipeline
            if (
                not self.od_config.enforce_eager
                and OmniTpuPlatform.supports_torch_inductor()
            ):
                for attr_name in self.pipeline._dit_modules:
                    self._compile_transformer(attr_name)

    runner_mod.DiffusionModelRunner = DiffusionModelRunner
    monkeypatch.setitem(sys.modules, _RUNNER, runner_mod)

    spmd_mod = types.ModuleType(_SPMD_UTIL)

    def spmd_safe(fn):
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        wrapper.spmd_safe_inner = fn
        return wrapper

    spmd_mod.spmd_safe = MagicMock(side_effect=spmd_safe)
    monkeypatch.setitem(sys.modules, _SPMD_UTIL, spmd_mod)

    monkeypatch.setattr(patches, "_register_tpu_dynamo_backend", lambda: None)
    monkeypatch.setattr(patches, "_build_dit_ops_eagerly", lambda: None)
    return runner_mod, spmd_mod


def test_h3_regional_compile_registers_blocks_spmd_safe_and_clears_adaln_cache(
    monkeypatch,
):
    runner_mod, spmd_mod = _install_fake_runner_and_spmd(monkeypatch)
    monkeypatch.setenv(patches.OMNI_COMPILE_ENV, "regional")

    with compiler_config.patch(cache_key_tag=""):
        patches._patch_dit_compile()
        model = _make_fake_h3_model(n_blocks=3)
        pipeline = SimpleNamespace(transformer=model, _dit_modules=["transformer"])
        runner = runner_mod.DiffusionModelRunner(pipeline, enforce_eager=False)
        runner.load_model()

        assert len(runner_mod.compiled) == 3
        assert spmd_mod.spmd_safe.call_count == 3
        for inner, kwargs in runner_mod.compiled:
            assert hasattr(inner, "spmd_safe_inner")
            assert kwargs == {"backend": "tpu", "dynamic": False}
        assert patches.SPMD_SAFE_CACHE_TAG in compiler_config.cache_key_tag.split("|")
        # ExactProjectionCache detached from model and every block's adaln_proj.
        assert model.adaln_cache is None
        assert all(b.adaln_proj._adaln_cache is None for b in model.blocks)

        # Sequence-parallel chunk views with non-zero storage_offset arrive at offset 0.
        full = torch.arange(24.0).view(6, 4)
        shard = full.chunk(2, dim=0)[1]
        assert shard.storage_offset() == 12
        out = model.blocks[0](shard)
        assert model.blocks[0].seen_offsets == [0]
        torch.testing.assert_close(out, shard + 1.0)


def test_h3_compile_setup_failure_restores_adaln_cache(monkeypatch):
    runner_mod, _ = _install_fake_runner_and_spmd(monkeypatch)
    runner_mod.regionally_compile = MagicMock(side_effect=RuntimeError("boom"))
    monkeypatch.setenv(patches.OMNI_COMPILE_ENV, "regional")

    model = _make_fake_h3_model(n_blocks=2)
    orig_cache = model.adaln_cache
    pipeline = SimpleNamespace(transformer=model, _dit_modules=["transformer"])
    runner = runner_mod.DiffusionModelRunner(pipeline, enforce_eager=False)
    runner.pipeline = pipeline
    with compiler_config.patch(cache_key_tag="user-tag"):
        patches.tpu_compile_transformer(runner, "transformer")
        assert compiler_config.cache_key_tag == "user-tag"
    assert model.adaln_cache is orig_cache
    assert all(b.adaln_proj._adaln_cache is orig_cache for b in model.blocks)


def test_disable_tpu_adaln_cache_skips_offload_and_sidecar():
    offload_model = _make_fake_h3_model(offload=True)
    assert h3_compile.disable_tpu_adaln_cache(offload_model) == []
    assert offload_model.adaln_cache is not None

    sidecar_model = _make_fake_h3_model(sidecar=object())
    assert h3_compile.disable_tpu_adaln_cache(sidecar_model) == []
    assert sidecar_model.adaln_cache is not None


def test_default_off_behavior_unchanged_without_compile_env_vars(monkeypatch):
    """Without VLLM_OMNI_COMPILE, compile stays off and eager packed attention runs."""
    runner_mod, spmd_mod = _install_fake_runner_and_spmd(monkeypatch)
    monkeypatch.delenv(patches.OMNI_COMPILE_ENV, raising=False)

    # 1. set_device does not install _patch_dit_compile or touch cache_key_tag.
    hook_calls = []
    monkeypatch.setattr(
        omni_platform, "_patch_dit_compile", lambda: hook_calls.append("patch")
    )
    monkeypatch.setattr(
        OmniTpuPlatform,
        "_prepare_singlehost_tpu_env",
        staticmethod(lambda world_size: None),
    )
    monkeypatch.setattr(torch, "accelerator", MagicMock(), raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with (
        compiler_config.patch(cache_key_tag="orig-tag"),
        patch("torch.empty"),
        patch("torch.device"),
    ):
        OmniTpuPlatform.set_device(None)
        assert compiler_config.cache_key_tag == "orig-tag"
    assert hook_calls == []
    assert OmniTpuPlatform.supports_torch_inductor() is False

    # 2. Even if tpu_compile_transformer is invoked directly, flag "0" is a no-op
    #    and leaves adaln_cache untouched.
    model = _make_fake_h3_model(n_blocks=2)
    orig_cache = model.adaln_cache
    pipeline = SimpleNamespace(transformer=model, _dit_modules=["transformer"])
    runner = runner_mod.DiffusionModelRunner(pipeline, enforce_eager=False)
    runner.pipeline = pipeline
    patches.tpu_compile_transformer(runner, "transformer")
    assert runner_mod.compiled == []
    spmd_mod.spmd_safe.assert_not_called()
    assert model.adaln_cache is orig_cache


def test_unset_compile_knob_never_calls_torch_compile_on_minimax_h3_path(monkeypatch):
    """Unset VLLM_OMNI_COMPILE never calls torch.compile on MiniMax-H3."""
    runner_mod, spmd_mod = _install_fake_runner_and_spmd(monkeypatch)
    monkeypatch.delenv(patches.OMNI_COMPILE_ENV, raising=False)

    torch_compile_spy = MagicMock(
        side_effect=AssertionError(
            "torch.compile must not be called when knob is unset"
        )
    )
    monkeypatch.setattr(torch, "compile", torch_compile_spy)

    # 1. Worker platform init does not enable compile hooks.
    monkeypatch.setattr(
        OmniTpuPlatform,
        "_prepare_singlehost_tpu_env",
        staticmethod(lambda world_size: None),
    )
    monkeypatch.setattr(torch, "accelerator", MagicMock(), raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with patch("torch.empty"), patch("torch.device"):
        OmniTpuPlatform.set_device(None)

    # 2. MiniMax-H3 load_model with enforce_eager=False stays eager.
    model = _make_fake_h3_model(n_blocks=2)
    model_compile_spy = MagicMock(
        side_effect=AssertionError(
            "model.compile must not be called when knob is unset"
        )
    )
    monkeypatch.setattr(model, "compile", model_compile_spy)
    pipeline = SimpleNamespace(transformer=model, _dit_modules=["transformer"])
    runner = runner_mod.DiffusionModelRunner(pipeline, enforce_eager=False)
    runner.load_model()

    # 3. Even if _patch_dit_compile was previously installed, unset knob keeps
    #    both load_model and direct tpu_compile_transformer eager.
    patches._patch_dit_compile()
    runner.load_model()
    patches.tpu_compile_transformer(runner, "transformer")

    torch_compile_spy.assert_not_called()
    model_compile_spy.assert_not_called()
    runner_mod.regionally_compile.assert_not_called()
    spmd_mod.spmd_safe.assert_not_called()
    assert runner_mod.compiled == []
    assert model.adaln_cache is not None


def test_packed_attention_patch_installs_once_and_delegates_eager_and_fallbacks(
    monkeypatch,
):
    """Hook installs once, runs eager via original, and handles fallbacks."""
    orig_calls = []

    class _FakeAttn:
        def __init__(
            self,
            *,
            supports_slicing=True,
            use_ring=False,
            scheduled_supports_slicing=None,
        ):
            self.attention = MagicMock(side_effect=lambda q, k, v, meta: q.clone())
            baseline = SimpleNamespace(supports_prefix_kv_slicing=supports_slicing)
            effective = (
                SimpleNamespace(supports_prefix_kv_slicing=scheduled_supports_slicing)
                if scheduled_supports_slicing is not None
                else baseline
            )
            self.attention.attn_backend = baseline
            self.attention.effective_attention = lambda: (
                self.attention,
                effective,
                None,
            )
            self.attention.use_ring = use_ring

        @torch.compiler.disable
        def _run_packed_attention(self, q, k, v, **kwargs):
            orig_calls.append(kwargs)
            return q.clone()

    fake_mod = types.ModuleType(h3_compile.TRANSFORMER_MODULE)
    fake_mod.MiniMaxH3Attention = _FakeAttn
    fake_mod.AttentionMetadata = lambda **kw: SimpleNamespace(**kw)
    fake_mod._ring_sequence_parallel_is_active = lambda layer: layer.use_ring
    monkeypatch.setitem(sys.modules, h3_compile.TRANSFORMER_MODULE, fake_mod)
    monkeypatch.setitem(sys.modules, h3_compile.BLOCKS_MODULE, None)
    monkeypatch.setattr(h3_compile, "_is_tpu", lambda value: True)

    # Installs once; second call is idempotent.
    orig_method = _FakeAttn._run_packed_attention
    assert h3_compile.patch_packed_attention_compile_through() is True
    wrapped_method = _FakeAttn._run_packed_attention
    assert wrapped_method is not orig_method
    assert _FakeAttn._tpu_orig_run_packed_attention is orig_method
    assert h3_compile.patch_packed_attention_compile_through() is False
    assert _FakeAttn._run_packed_attention is wrapped_method

    q = torch.randn(16, 2, 16, dtype=torch.bfloat16)
    cu = torch.tensor([0, 11, 16], dtype=torch.int32)
    attn = _FakeAttn()

    # Eager call (torch.compiler.is_compiling() is False) delegates to original.
    attn._run_packed_attention(q, q, q, cu_seqlens=cu, max_seqlen=11, packed_total=16)
    assert len(orig_calls) == 1
    attn.attention.assert_not_called()

    # While compiling: matching single-request TPU call compiles through.
    with patch("torch.compiler.is_compiling", return_value=True):
        attn._run_packed_attention(
            q, q, q, cu_seqlens=cu, max_seqlen=11, packed_total=16
        )
        assert attn.attention.call_count == 1
        meta = attn.attention.call_args.args[3]
        assert meta.attn_mask is None
        kv_len = meta.extra["valid_kv_length"]
        assert isinstance(kv_len, torch.Tensor)
        assert kv_len.dtype == torch.int32 and kv_len.tolist() == [11]
        assert len(orig_calls) == 1

        # Unsupported cases fall back to original even while compiling.
        fallback_cases = [
            (_FakeAttn(), {"num_requests": 2}),
            (_FakeAttn(use_ring=True), {}),
            (_FakeAttn(supports_slicing=False), {}),
            (_FakeAttn(supports_slicing=True, scheduled_supports_slicing=False), {}),
            (_FakeAttn(), {"gate_compress": torch.zeros_like(q)}),
            (_FakeAttn(), {"vdn_window": object()}),
            (_FakeAttn(), {"reference_kv_state": object()}),
            (_FakeAttn(), {"reference_kv_compact": True}),
            (_FakeAttn(), {"cu_seqlens": torch.tensor([0], dtype=torch.int32)}),
            (_FakeAttn(), {"cu_seqlens": torch.zeros((2, 2), dtype=torch.int32)}),
            (_FakeAttn(), {"packed_total": 0}),
        ]
        for idx, (layer, extra_kw) in enumerate(fallback_cases, start=2):
            kw = {"cu_seqlens": cu, "max_seqlen": 11, "packed_total": 16, **extra_kw}
            layer._run_packed_attention(q, q, q, **kw)
            assert len(orig_calls) == idx
            layer.attention.assert_not_called()


def test_apply_minimax_h3_patches_installs_compile_through_unconditionally(monkeypatch):
    """apply_minimax_h3_patches installs compile-through once unconditionally."""
    monkeypatch.delenv(patches.OMNI_COMPILE_ENV, raising=False)
    fake_pipeline = types.ModuleType(compat.PIPELINE_MODULE)
    monkeypatch.setitem(sys.modules, compat.PIPELINE_MODULE, fake_pipeline)

    calls = []
    monkeypatch.setattr(
        minimax_h3, "patch_pipeline_tensor_broadcasts", lambda _p: False
    )
    monkeypatch.setattr(
        minimax_h3, "patch_pipeline_object_collectives", lambda _p: False
    )
    monkeypatch.setattr(minimax_h3, "patch_video_vae_device_module", lambda _p: False)
    monkeypatch.setattr(minimax_h3, "patch_video_vae_tile_gather", lambda _p: False)
    monkeypatch.setattr(minimax_h3, "patch_indexed_modulation", lambda: False)
    monkeypatch.setattr(minimax_h3, "patch_adaln_projection_cache", lambda: False)
    monkeypatch.setattr(minimax_h3, "patch_denoise_branch_timestep_rows", lambda: False)
    monkeypatch.setattr(minimax_h3, "patch_scheduler_finite_checks", lambda: False)
    monkeypatch.setattr(minimax_h3, "patch_attention_fused_qk_norm_rope", lambda: False)
    monkeypatch.setattr(minimax_h3, "patch_ulysses_full_span_embed", lambda: False)
    monkeypatch.setattr(minimax_h3, "patch_denoise_loop_rope_table", lambda: False)
    monkeypatch.setattr(
        minimax_h3,
        "patch_packed_attention_compile_through",
        lambda: calls.append("compile_through") or True,
    )

    assert minimax_h3.apply_minimax_h3_patches() is True
    assert calls == ["compile_through"]


def test_real_omni_attention_layer_traces_zero_graph_breaks(patched_h3_compile_env):
    """Real vLLM-Omni Attention._forward_impl traces with 0 graph breaks."""
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention

    block = _build_small_h3_block(with_adaln_cache=False)
    impl = block.attn.attention.attention

    real_attn = Attention.__new__(Attention)
    torch.nn.Module.__init__(real_attn)
    no_parallel = NoParallelAttention()
    real_attn._no_parallel_strategy = no_parallel
    real_attn.parallel_strategy = no_parallel
    real_attn._hsdp_compile_boundary_enabled = False
    real_attn._explicit_cross_contract = False
    real_attn._scheduler_paged_kv = False
    real_attn.paged_kv_cache_role = None
    real_attn.use_ring = False
    real_attn.skip_sequence_parallel = True
    real_attn._has_custom_attention = False
    real_attn.allow_fp32_fallback = False
    real_attn.backend_explicit = False
    real_attn.attn_backend = omni_attention.TpuFlashAttentionBackend
    real_attn.attention = impl
    real_attn._kv_cache_dtype = None
    real_attn._disable_kv_quant = True
    real_attn._schedule_configured = False
    real_attn.prefix = "blocks.0.attn.attention"
    block.attn.attention = real_attn

    x, kwargs = _block_inputs(packed_total=16, valid_kv=11)
    with torch.no_grad():
        eager = block(x, **kwargs)
        explanation = torch._dynamo.explain(block)(x, **kwargs)
    assert explanation.graph_count == 1, explanation
    assert explanation.graph_break_count == 0, explanation.break_reasons

    torch._dynamo.reset()
    compiled = torch.compile(block, backend="eager", fullgraph=True, dynamic=False)
    with torch.no_grad():
        out = compiled(x, **kwargs)
    torch.testing.assert_close(out, eager, rtol=0, atol=0)


def test_packed_attention_lookup_prefers_blocks_and_names_searched(monkeypatch):
    """BLOCKS_MODULE is searched before TRANSFORMER_MODULE; warning names it."""
    warnings: list[str] = []
    monkeypatch.setattr(
        h3_compile.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )

    class _BlocksAttn:
        def _run_packed_attention(self, q, k, v, **kw):
            return q

    class _TransformerAttn:
        def _run_packed_attention(self, q, k, v, **kw):
            return q

    blocks_mod = types.ModuleType(h3_compile.BLOCKS_MODULE)
    blocks_mod.MiniMaxH3Attention = _BlocksAttn
    tx_mod = types.ModuleType(h3_compile.TRANSFORMER_MODULE)
    tx_mod.MiniMaxH3Attention = _TransformerAttn
    monkeypatch.setitem(sys.modules, h3_compile.BLOCKS_MODULE, blocks_mod)
    monkeypatch.setitem(sys.modules, h3_compile.TRANSFORMER_MODULE, tx_mod)
    assert h3_compile.patch_packed_attention_compile_through() is True
    assert "_tpu_orig_run_packed_attention" in _BlocksAttn.__dict__
    assert "_tpu_orig_run_packed_attention" not in _TransformerAttn.__dict__

    # Empty blocks module alone warns naming only BLOCKS_MODULE.
    monkeypatch.setitem(
        sys.modules,
        h3_compile.BLOCKS_MODULE,
        types.ModuleType(h3_compile.BLOCKS_MODULE),
    )
    monkeypatch.setitem(sys.modules, h3_compile.TRANSFORMER_MODULE, None)
    monkeypatch.setitem(sys.modules, h3_compile.PIPELINE_MODULE, None)
    assert h3_compile.patch_packed_attention_compile_through() is False
    assert any(
        h3_compile.BLOCKS_MODULE in w and h3_compile.TRANSFORMER_MODULE not in w
        for w in warnings
    )
