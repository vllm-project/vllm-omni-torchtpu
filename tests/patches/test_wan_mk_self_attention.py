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
"""CPU tests of the Wan self-attention megakernel hooks, with a fake op."""

import contextlib
import inspect
from types import SimpleNamespace

import pytest
import torch
import vllm_omni.diffusion.distributed.parallel_state as ps
import vllm_omni.diffusion.forward_context as fc
from vllm_omni.diffusion.hooks import sequence_parallel as sp
from vllm_omni.diffusion.models.wan2_2 import wan2_2_transformer as wan

from vllm_omni_torchtpu.kernels.megakernels.wan import self_attention as kernels
from vllm_omni_torchtpu.patches import wan_mk_self_attention as mk


@contextlib.contextmanager
def _active(plan):
    token = mk._plan.set(plan)
    try:
        yield
    finally:
        mk._plan.reset(token)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(mk.WAN_MK_SELF_ATTN_ENV, raising=False)
    before = (
        wan.WanTransformer3DModel.forward,
        wan.WanTransformerBlock.forward,
        sp.SequenceParallelSplitHook._shard_with_auto_pad,
        sp.SequenceParallelGatherHook.post_forward,
    )
    mk.patch_wan_mk_self_attention()
    assert before == (
        wan.WanTransformer3DModel.forward,
        wan.WanTransformerBlock.forward,
        sp.SequenceParallelSplitHook._shard_with_auto_pad,
        sp.SequenceParallelGatherHook.post_forward,
    )


def test_patch_is_installed_once(monkeypatch):
    monkeypatch.setenv(mk.WAN_MK_SELF_ATTN_ENV, "1")
    for cls, name in (
        (wan.WanTransformer3DModel, "forward"),
        (wan.WanTransformerBlock, "forward"),
        (sp.SequenceParallelSplitHook, "_shard_with_auto_pad"),
        (sp.SequenceParallelGatherHook, "post_forward"),
    ):
        # Restores the original after the test.
        monkeypatch.setattr(cls, name, getattr(cls, name))
    mk.patch_wan_mk_self_attention()
    first = wan.WanTransformerBlock.forward
    mk.patch_wan_mk_self_attention()
    assert wan.WanTransformerBlock.forward is first


def _hooks():
    """Patched split and gather hooks over recording stand-ins."""

    class Split:
        def _shard_with_auto_pad(self, x, dim, shard_group):
            return "stock"

    class Gather:
        metadata = (SimpleNamespace(gather_dim=1),)

        def post_forward(self, module, output):
            return output

    mk._patch_split_hook(Split)
    mk._patch_gather_hook(Gather)
    return Split(), Gather()


@pytest.mark.parametrize("dim", [0, 1])
def test_split_pads_each_ring_shard_and_gather_removes_it(monkeypatch, dim):
    split, gather = _hooks()
    gather.metadata = (SimpleNamespace(gather_dim=dim),)
    tokens = torch.arange(1.0, 401.0).unsqueeze(1 - dim)
    plan = mk._Plan(outer_size=1, seq_len=400, pad=56)
    assert plan.kv_seq_len == 200
    shards = []
    with _active(plan):
        for rank in range(4):
            monkeypatch.setattr(ps, "get_ring_parallel_rank", lambda r=rank: r // 2)
            monkeypatch.setattr(ps, "get_ulysses_parallel_rank", lambda r=rank: r % 2)
            shards.append(split._shard_with_auto_pad(tokens, dim, None))
        assert [s.size(dim) for s in shards] == [128] * 4
        # The padding is at the end of the last Ulysses shard of each ring rank.
        zeros = [int((s == 0).sum()) for s in shards]
        assert zeros == [0, 56, 0, 56]
        out = gather.post_forward(None, torch.cat(shards, dim=dim))
    assert torch.equal(out, tokens)


@pytest.mark.parametrize("plan", [None, mk._Plan(outer_size=1, seq_len=512, pad=0)])
def test_hooks_are_stock_without_padding(plan):
    split, gather = _hooks()
    x = torch.ones(1, 512, 4)
    with _active(plan):
        assert split._shard_with_auto_pad(x, 1, None) == "stock"
        assert gather.post_forward(None, x) is x


def test_split_hook_does_not_inherit_markers():
    class Split:
        def _shard_with_auto_pad(self, x, dim, shard_group):
            return x

    Split._shard_with_auto_pad.accepts_placeholder = True
    mk._patch_split_hook(Split)
    assert not hasattr(Split._shard_with_auto_pad, "accepts_placeholder")


def test_split_rejects_another_sequence():
    split, _ = _hooks()
    with (
        _active(mk._Plan(outer_size=1, seq_len=400, pad=56)),
        pytest.raises(ValueError, match="expected 400 tokens"),
    ):
        split._shard_with_auto_pad(torch.ones(1, 300, 4), 1, None)


class _FakeBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale_shift_table = torch.zeros(1, 6, 8)
        self.norm2 = torch.nn.Identity()

    def norm3(self, x, scale, shift):
        return x * (1 + scale) + shift

    def attn2(self, x, context, metadata):
        assert metadata is None
        return 10 * x

    def ffn(self, x):
        return 2 * x

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb,
        mask=None,
        vsa_dit_seq_shape=None,
        preserve_vsa_all_blocks=False,
        **kwargs,
    ):
        return "stock"


def test_block_runs_the_op_only_with_a_plan(monkeypatch):
    seen = []

    def _residual(block, x, shift, scale, gate, rotary_emb, plan):
        seen.append(
            (float(shift[0, 0, 0]), float(scale[0, 0, 0]), float(gate[0, 0, 0]))
        )
        return x + 1

    monkeypatch.setattr(mk, "_self_attention_residual", _residual)
    monkeypatch.setattr(mk, "synchronize_tensors", lambda *a, **k: None)
    mk._patch_block(_FakeBlock)
    block = _FakeBlock()
    x = torch.zeros(1, 4, 8)
    # shift, scale and gate of self-attention, then of the FFN.
    temb = torch.arange(1.0, 7.0).reshape(1, 6, 1).expand(1, 6, 8)
    assert block(x, None, temb, None, None) == "stock"
    with _active(mk._Plan(outer_size=1, seq_len=16, pad=0)):
        # WanTransformer3DModel unconditionally passes vsa_dit_seq_shape;
        # the megakernel must still engage when preserve_vsa_all_blocks=False.
        out = block(x, None, temb, None, None, (21, 45, 80), False)
        # Non-None hidden_states_mask, preserve_vsa_all_blocks, or extra kwargs
        # must delegate to the stock forward.
        assert block(x, None, temb, None, torch.ones(1, 4)) == "stock"
        assert block(x, None, temb, None, None, (21, 45, 80), True) == "stock"
        assert block(x, None, temb, None, extra_flag=True) == "stock"
    assert seen == [(1.0, 2.0, 3.0)]
    after_cross = 1.0 + 10.0
    want = after_cross + 2 * (after_cross * (1 + 5.0) + 4.0) * 6.0
    assert torch.equal(out, torch.full_like(x, want))


def test_composition_with_ffn_megakernel_installs_ffn_on_first_call(monkeypatch):
    """Installing self-attention before FFN ensures FFN initializes on call 1."""
    from vllm_omni_torchtpu.patches import wan_ffn_megakernel as ffn_mk

    for cls, name in (
        (wan.WanTransformer3DModel, "forward"),
        (wan.WanTransformerBlock, "forward"),
        (sp.SequenceParallelSplitHook, "_shard_with_auto_pad"),
        (sp.SequenceParallelGatherHook, "post_forward"),
    ):
        monkeypatch.setattr(cls, name, getattr(cls, name))
    monkeypatch.setattr(
        wan.WanTransformerBlock,
        ffn_mk._ORIG_ATTR,
        getattr(wan.WanTransformerBlock, ffn_mk._ORIG_ATTR, None),
        raising=False,
    )
    if hasattr(wan.WanTransformerBlock, ffn_mk._ORIG_ATTR):
        monkeypatch.delattr(wan.WanTransformerBlock, ffn_mk._ORIG_ATTR)

    monkeypatch.setenv(mk.WAN_MK_SELF_ATTN_ENV, "1")
    monkeypatch.setenv(ffn_mk.WAN_MK_FFN_ENV, "1")
    installed = []
    sa_calls = []
    monkeypatch.setattr(
        ffn_mk,
        "_install_ffn",
        lambda block, **kw: (
            installed.append(block),
            setattr(block, ffn_mk._INSTALLED, True),
        ),
    )
    monkeypatch.setattr(
        mk, "_self_attention_residual", lambda b, x, *a: (sa_calls.append(b), x)[1]
    )
    monkeypatch.setattr(mk, "synchronize_tensors", lambda *a, **k: None)

    # Same order as patches/__init__.py: self-attention first, FFN second.
    mk.patch_wan_mk_self_attention()
    assert ffn_mk.patch_wan_ffn_megakernel() is True

    block = SimpleNamespace(
        scale_shift_table=torch.zeros(1, 6, 8),
        norm2=torch.nn.Identity(),
        norm3=lambda x, sc, sh: x,
        attn2=lambda x, ctx, meta: torch.zeros_like(x),
        ffn=lambda x: torch.zeros_like(x),
    )
    x = torch.zeros(1, 4, 8)
    temb = torch.zeros(1, 6, 8)
    with _active(mk._Plan(outer_size=1, seq_len=16, pad=0)):
        wan.WanTransformerBlock.forward(block, x, None, temb, None, None)
    assert installed == [block]
    assert sa_calls == [block]


def _model(**attn_overrides):
    """A one-block Wan2.2 14B stand-in that every check accepts."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    from vllm_omni_torchtpu.attention import TpuFlashAttentionImpl

    attention_impl = object.__new__(TpuFlashAttentionImpl)
    attention_impl.softmax_scale = 128.0**-0.5
    layer = SimpleNamespace(
        causal=False,
        _schedule_configured=False,
        is_paged_kv_active=lambda: False,
        use_ring=True,
        ring_runner=SimpleNamespace(attn_backend_pref=None),
        attention=attention_impl,
    )
    attn = SimpleNamespace(
        num_heads=40,
        num_kv_heads=40,
        head_dim=128,
        to_gate_compress=None,
        norm_q=RMSNorm(1),
        norm_k=RMSNorm(1),
        to_qkv=SimpleNamespace(weight=SimpleNamespace(numel=lambda: 3 * 5120**2)),
        to_out=SimpleNamespace(),
        attn=layer,
    )
    for name, value in attn_overrides.items():
        setattr(layer if hasattr(layer, name) else attn, name, value)
    norm1 = SimpleNamespace(parameters=lambda: iter(()))
    return SimpleNamespace(
        blocks=[SimpleNamespace(attn1=attn, norm1=norm1, training=False)],
        config=SimpleNamespace(patch_size=(1, 2, 2)),
    )


@pytest.fixture
def ring2_uly2(monkeypatch):
    config = SimpleNamespace(parallel_config=SimpleNamespace(mask_sp_padding=False))
    monkeypatch.setattr(ps, "get_ring_parallel_world_size", lambda: 2)
    monkeypatch.setattr(ps, "get_ulysses_parallel_world_size", lambda: 2)
    monkeypatch.setattr(ps, "is_pipeline_first_stage", lambda: True)
    monkeypatch.setattr(ps, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(omni_diffusion_config=config)
    )
    monkeypatch.setattr(mk, "_bf16_linear", lambda linear, *a: True)
    monkeypatch.setattr(mk, "_valid_qk_norm_weight", lambda norm, dim: True)
    monkeypatch.setattr(kernels, "supports_shape", lambda *a: a[2] == 18944)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.attention.validate_ring_mesh_groups", lambda *a: None
    )
    monkeypatch.delenv("VLLM_OMNI_COMPILE", raising=False)
    with torch.no_grad():
        yield config.parallel_config


def _latents(frames=21, height=90, width=160, **kwargs):
    fields = {
        "shape": torch.Size((1, 16, frames, height, width)),
        "dtype": torch.bfloat16,
        "device": SimpleNamespace(type="tpu"),
    }
    return SimpleNamespace(**(fields | kwargs))


def test_plan_of_wan_720p(ring2_uly2):
    plan, reason = mk._make_plan(_model(), _latents(), torch.zeros(1))
    assert reason == ""
    assert plan == mk._Plan(outer_size=2, seq_len=75600, pad=88)
    assert plan.kv_seq_len == 37800


@pytest.mark.parametrize(
    ("model", "latents", "timestep", "reason"),
    [
        ({"num_kv_heads": 20}, {}, 1, "grouped"),
        ({"causal": True}, {}, 1, "causal"),
        ({"use_ring": False}, {}, 1, "ring attention backend"),
        ({"attention": object()}, {}, 1, "custom attention"),
        ({}, {"dtype": torch.float32}, 1, "float32"),
        ({}, {"height": 60, "width": 104}, 1, "no block sizes"),
        ({}, {"frames": 1, "height": 6, "width": 6}, 1, "do not split"),
        ({}, {}, 2, "per-token timesteps"),
    ],
)
def test_no_plan(ring2_uly2, model, latents, timestep, reason):
    plan, got = mk._make_plan(
        _model(**model), _latents(**latents), torch.zeros((1,) * timestep)
    )
    assert plan is None
    assert reason in got


def test_no_plan_with_masked_padding_or_another_layout(monkeypatch, ring2_uly2):
    ring2_uly2.mask_sp_padding = True
    assert "mask_sp_padding" in mk._make_plan(_model(), _latents(), torch.zeros(1))[1]
    monkeypatch.setattr(ps, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(ps, "get_ulysses_parallel_world_size", lambda: 4)
    assert "ulysses=4" in mk._make_plan(_model(), _latents(), torch.zeros(1))[1]


def test_plan_is_reset_after_the_call(monkeypatch):
    plan = mk._Plan(outer_size=1, seq_len=16, pad=0)
    monkeypatch.setattr(mk, "_make_plan", lambda *a: (plan, ""))

    class Model:
        def forward(self, hidden_states, timestep):
            assert mk._plan.get() is plan
            raise RuntimeError("inside")

    mk._patch_model(Model)
    with pytest.raises(RuntimeError, match="inside"):
        Model().forward(None, None)
    assert mk._plan.get() is None


def test_rope_cache_invalidated_when_padding_changes(monkeypatch):
    plans = [
        (mk._Plan(outer_size=2, seq_len=75600, pad=88), ""),
        (mk._Plan(outer_size=2, seq_len=75600, pad=88), ""),
        (None, "fallback"),
    ]
    it = iter(plans)
    monkeypatch.setattr(mk, "_make_plan", lambda *a: next(it))
    seen_cached = []

    class Model:
        def __init__(self):
            self._cached_rope_resolution = (21, 45, 80)
            self._cached_rope_emb = ("stale",)

        def forward(self, hidden_states, timestep):
            seen_cached.append(self._cached_rope_emb)
            if self._cached_rope_emb is None:
                self._cached_rope_resolution = (21, 45, 80)
                self._cached_rope_emb = (f"pad={mk._plan.get()}",)

    mk._patch_model(Model)
    m = Model()
    m.forward(None, None)  # first call clears pre-existing stale cache
    m.forward(None, None)  # same pad=88 keeps the cached RoPE
    m.forward(None, None)  # switch to fallback (pad=0) clears padded RoPE
    assert seen_cached[0] is None
    assert seen_cached[1] is not None
    assert seen_cached[2] is None


def test_make_plan_guards_compile_grad_and_invariants(monkeypatch, ring2_uly2):
    # Regional compile is rejected even when torch.compiler.is_compiling() is False.
    monkeypatch.setenv("VLLM_OMNI_COMPILE", "regional")
    assert "torch.compile" in mk._make_plan(_model(), _latents(), torch.zeros(1))[1]
    monkeypatch.delenv("VLLM_OMNI_COMPILE", raising=False)

    # Autograd enabled is rejected.
    with torch.enable_grad():
        assert "autograd" in mk._make_plan(_model(), _latents(), torch.zeros(1))[1]

    # Malformed inputs / broken invariants raise loudly instead of falling back.
    bad_lat = _latents(shape=torch.Size((1, 16, 90, 160)))
    with pytest.raises(ValueError, match="expected 5D latents"):
        mk._make_plan(_model(), bad_lat, torch.zeros(1))

    empty = _model()
    empty.blocks = []
    with pytest.raises(ValueError, match="no blocks"):
        mk._make_plan(empty, _latents(), torch.zeros(1))

    # Mismatched norm eps and missing softmax_scale fall back cleanly.
    m_eps = _model()
    m_eps.blocks[0].attn1.norm_k.variance_epsilon = 1e-5
    assert "variance_epsilon" in mk._make_plan(m_eps, _latents(), torch.zeros(1))[1]
    m_scale = _model()
    m_scale.blocks[0].attn1.attn.attention.softmax_scale = None
    assert "softmax_scale" in mk._make_plan(m_scale, _latents(), torch.zeros(1))[1]

    # Broken distributed topology / world_size raises loudly.
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 6)
    with pytest.raises(ValueError, match="not divisible"):
        mk._make_plan(_model(), _latents(), torch.zeros(1))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 8)

    from vllm_omni_torchtpu.attention import RingCfgLaneMismatchError

    def _bad_mesh(*_):
        raise RingCfgLaneMismatchError("bad mesh")

    monkeypatch.setattr(
        "vllm_omni_torchtpu.attention.validate_ring_mesh_groups", _bad_mesh
    )
    with pytest.raises(RingCfgLaneMismatchError, match="bad mesh"):
        mk._make_plan(_model(), _latents(), torch.zeros(1))


def test_wan_transformer_block_forward_signature_matches_patch():
    """Catch upstream WanTransformerBlock.forward signature drift loudly."""
    sig = inspect.signature(wan.WanTransformerBlock.forward)
    got = [(name, p.default) for name, p in sig.parameters.items()]
    empty = inspect.Parameter.empty
    assert got == [
        ("self", empty),
        ("hidden_states", empty),
        ("encoder_hidden_states", empty),
        ("temb", empty),
        ("rotary_emb", empty),
        ("hidden_states_mask", None),
        ("vsa_dit_seq_shape", None),
        ("preserve_vsa_all_blocks", False),
    ]


def test_supports_shape_checks_vmem_and_dim_cap(monkeypatch):
    from vllm_omni_torchtpu.kernels.diffusion_attention import block_sizes as bs

    small = bs.TpuSpec("v5p", 5, 32 * 2**20, 128, 1024)
    kernels.supports_shape.cache_clear()
    monkeypatch.setattr(kernels, "detect_spec", lambda: small)
    assert not kernels.supports_shape(5120, 128, 18944, 37800)

    kernels.supports_shape.cache_clear()
    monkeypatch.setattr(kernels, "detect_spec", lambda: bs.V7_SPEC)
    assert kernels.supports_shape(5120, 128, 18944, 37800)
    assert not kernels.supports_shape(6144, 128, 18944, 37800)
    kernels.supports_shape.cache_clear()


def test_bf16_linear_rejects_quantized_and_lora():
    class _FakeTpu(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        @property
        def device(self):
            return SimpleNamespace(type="tpu")

    w = _FakeTpu(torch.zeros(16, 16, dtype=torch.bfloat16))
    b = _FakeTpu(torch.zeros(16, dtype=torch.bfloat16))
    assert mk._bf16_linear(SimpleNamespace(weight=w, bias=b), 16, 16)
    assert not mk._bf16_linear(
        SimpleNamespace(weight=w, bias=b, quant_method=SimpleNamespace()), 16, 16
    )
    assert not mk._bf16_linear(
        SimpleNamespace(weight=w, bias=b, base_layer=object()), 16, 16
    )
    assert not mk._bf16_linear(SimpleNamespace(weight=w, bias=None), 16, 16)
    assert not mk._bf16_linear(SimpleNamespace(weight=w, bias=b), 16, 32)
    with pytest.raises(AttributeError):
        mk._bf16_linear(SimpleNamespace(), 16, 16)
    with pytest.raises(AttributeError):
        mk._valid_qk_norm_weight(SimpleNamespace(), 16)
