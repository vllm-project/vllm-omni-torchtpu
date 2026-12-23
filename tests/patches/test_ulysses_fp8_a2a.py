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
"""CPU unit tests for opt-in per-row FP8 Ulysses all-to-all transport."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm_omni.diffusion.attention.parallel import ulysses as uly_mod
from vllm_omni.diffusion.distributed import comm as comm_mod
from vllm_torchtpu import envs as core_envs

from vllm_omni_torchtpu.patches import ulysses_fp8_a2a as fp8_mod


def _sim_a2a(
    tensor: torch.Tensor, scatter_idx: int, gather_idx: int, world_size: int = 4
) -> torch.Tensor:
    """Deterministic single-process stand-in for cross-rank SeqAllToAll4D."""
    # CPU PyTorch does not implement torch.roll for float8_e4m3fn; view as
    # uint8 inside this test mock only (production code passes float8_e4m3fn).
    is_fp8 = tensor.dtype == torch.float8_e4m3fn
    work = tensor.contiguous().view(torch.uint8) if is_fp8 else tensor
    bs, d1, d2, hs = work.shape
    if scatter_idx == 2 and gather_idx == 1:
        chunks = work.reshape(bs, d1, world_size, d2 // world_size, hs)
        exchanged = torch.roll(chunks, shifts=1, dims=2)
        out = (
            exchanged.permute(2, 1, 0, 3, 4)
            .contiguous()
            .reshape(d1 * world_size, bs, d2 // world_size, hs)
            .transpose(0, 1)
            .contiguous()
        )
    else:
        assert scatter_idx == 1 and gather_idx == 2
        chunks = work.reshape(bs, world_size, d1 // world_size, d2, hs)
        exchanged = torch.roll(chunks, shifts=-1, dims=1)
        out = (
            exchanged.permute(0, 2, 1, 3, 4)
            .contiguous()
            .reshape(bs, d1 // world_size, d2 * world_size, hs)
        )
    return out.view(torch.float8_e4m3fn) if is_fp8 else out


def _old_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Frozen fd260c4 fp8_quantize_per_row body for bit-exact parity checks."""
    x_f32 = x.to(torch.float32)
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(amax / fp8_mod._FP8_E4M3_MAX, min=fp8_mod._FP8_MIN_SCALE)
    q = torch.clamp(
        x_f32 / scale, min=-fp8_mod._FP8_E4M3_MAX, max=fp8_mod._FP8_E4M3_MAX
    ).to(torch.float8_e4m3fn)
    return q, scale


def _old_dequantize(
    q_fp8: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Frozen fd260c4 fp8_dequantize_per_row body for bit-exact parity checks."""
    return (q_fp8.to(torch.float32) * scale).to(out_dtype)


def _make_ulysses_instance(world_size: int = 4) -> uly_mod.UlyssesParallelAttention:
    uly = object.__new__(uly_mod.UlyssesParallelAttention)
    uly._sp_group = SimpleNamespace(ulysses_world_size=world_size, ring_world_size=1)
    uly._ulysses_pg = SimpleNamespace(size=lambda: world_size)
    uly._scatter_idx = 2
    uly._gather_idx = 1
    uly._use_sync = False
    uly._ulysses_a2a_permute = False
    return uly


class _FakeTpuTensor(torch.Tensor):
    @property
    def device(self):  # type: ignore[override]
        return SimpleNamespace(type="tpu")


@pytest.fixture
def clean_ulysses_fp8(monkeypatch):
    cls = uly_mod.UlyssesParallelAttention
    orig_pre = cls.pre_attention
    orig_post = cls.post_attention
    monkeypatch.setattr(cls, "pre_attention", orig_pre)
    monkeypatch.setattr(cls, "post_attention", orig_post)
    monkeypatch.setattr(fp8_mod, "_ULYSSES_FP8_A2A_ENABLED", None)
    yield orig_pre, orig_post
    fp8_mod.reset_ulysses_fp8_a2a_cache()


def test_env_knob_not_added_to_core_environment_variables():
    assert fp8_mod.ULYSSES_FP8_A2A_ENV not in core_envs.environment_variables


def test_off_path_identity_and_env_cached_once_at_init(monkeypatch, clean_ulysses_fp8):
    orig_pre, orig_post = clean_ulysses_fp8
    cls = uly_mod.UlyssesParallelAttention

    monkeypatch.delenv(fp8_mod.ULYSSES_FP8_A2A_ENV, raising=False)
    read_calls = 0
    real_env_bool = fp8_mod.env_bool

    def spy_env_bool(name: str, default: bool = False):
        nonlocal read_calls
        read_calls += 1
        assert name == fp8_mod.ULYSSES_FP8_A2A_ENV
        assert default is False
        return real_env_bool(name, default)

    monkeypatch.setattr(fp8_mod, "env_bool", spy_env_bool)

    assert fp8_mod._patch_ulysses_fp8_a2a() is False
    assert fp8_mod.is_ulysses_fp8_a2a_enabled() is False
    assert read_calls == 1
    # OFF path installs no wrapper: methods are the exact originals.
    assert cls.pre_attention is orig_pre
    assert cls.post_attention is orig_post

    # Mutating os.environ after init does not re-read or install wrappers.
    monkeypatch.setenv(fp8_mod.ULYSSES_FP8_A2A_ENV, "1")
    assert fp8_mod.is_ulysses_fp8_a2a_enabled() is False
    assert fp8_mod._patch_ulysses_fp8_a2a() is False
    assert read_calls == 1
    assert cls.pre_attention is orig_pre
    assert cls.post_attention is orig_post


def test_fp8_quantize_and_dequantize_bit_exact_vs_old():
    """New quantize/dequantize match the frozen fd260c4 body bit-exactly."""
    for in_dtype in (torch.bfloat16, torch.float32):
        torch.manual_seed(42)
        x = torch.randn(3, 16, 8, 128, dtype=in_dtype)
        # All-zero rows (+0.0 and -0.0).
        x[0, 0, 0, :] = 0.0
        x[0, 0, 1, :] = -0.0
        # Tiny sub-min-scale rows.
        x[0, 1, 0, :] = torch.tensor(1e-20, dtype=in_dtype)
        x[0, 1, 1, :] = torch.tensor(-1e-35, dtype=in_dtype)
        # Outlier rows.
        x[1, 0, 0, :] *= 1e4
        x[1, 0, 1, 0] = torch.tensor(1e4, dtype=in_dtype)
        x[1, 0, 2, 0] = torch.tensor(-1e4, dtype=in_dtype)
        # +-448 boundary rows (exact, just below, and just above E4M3 max).
        boundary = torch.tensor(
            [448.0, -448.0, 446.0, -446.0, 450.0, -450.0, 1.0, -1.0] * 16,
            dtype=in_dtype,
        )
        x[2, 0, 0, :] = boundary
        x[2, 0, 1, :] = boundary / 448.0

        q_old, s_old = _old_quantize(x)
        q_new, s_new = fp8_mod.fp8_quantize_per_row(x)

        assert q_new.dtype == torch.float8_e4m3fn
        assert s_new.dtype == torch.float32
        assert s_new.shape == (3, 16, 8, 1)
        assert torch.equal(q_new.view(torch.uint8), q_old.view(torch.uint8))
        assert torch.equal(s_new, s_old)

        for out_dtype in (torch.bfloat16, torch.float32):
            deq_old = _old_dequantize(q_old, s_old, out_dtype=out_dtype)
            deq_new = fp8_mod.fp8_dequantize_per_row(q_new, s_new, out_dtype=out_dtype)
            assert deq_new.dtype == out_dtype
            assert torch.equal(deq_new, deq_old)


def test_on_path_roundtrip_error_bound_fp8_transport_and_batched_qkv(
    monkeypatch, clean_ulysses_fp8
):
    orig_pre, orig_post = clean_ulysses_fp8
    cls = uly_mod.UlyssesParallelAttention
    world_size = 4

    seen_calls: list[tuple[torch.dtype, tuple[int, ...], int, int]] = []

    class FakeSeqAllToAll4D:
        @staticmethod
        def apply(pg, inp, scatter_idx, gather_idx, use_sync):
            del pg, use_sync
            seen_calls.append((inp.dtype, tuple(inp.shape), scatter_idx, gather_idx))
            return _sim_a2a(inp, scatter_idx, gather_idx, world_size=world_size)

    monkeypatch.setattr(comm_mod, "SeqAllToAll4D", FakeSeqAllToAll4D)
    monkeypatch.setattr(uly_mod, "SeqAllToAll4D", FakeSeqAllToAll4D)

    torch.manual_seed(2026)
    # Mix RMSNormed Q/K (~O(1)) with large-magnitude V (~O(32)) and an all-zero row.
    q = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16) * 32.0
    q[:, 0, 0, :] = 0.0

    uly = _make_ulysses_instance(world_size=world_size)

    # 1. Exact BF16 reference from original untouched methods (3 pre + 1 post calls).
    seen_calls.clear()
    q_ref, k_ref, v_ref, _, ctx_ref = uly.pre_attention(q, k, v, None)
    assert [c[0] for c in seen_calls] == [torch.bfloat16] * 3
    ctx_in = (q_ref * 0.7 + v_ref * 0.3).to(torch.bfloat16)
    ctx_in[:, 0, 0, :] = 0.0
    out_ref = uly.post_attention(ctx_in, ctx_ref)
    assert [c[0] for c in seen_calls] == [torch.bfloat16] * 4

    # 2. Enable FP8 A2A at init: installs wrappers once (idempotent).
    monkeypatch.setenv(fp8_mod.ULYSSES_FP8_A2A_ENV, "1")
    fp8_mod.reset_ulysses_fp8_a2a_cache()
    assert fp8_mod._patch_ulysses_fp8_a2a() is True
    assert fp8_mod._patch_ulysses_fp8_a2a() is False
    assert cls.pre_attention is not orig_pre
    assert cls.post_attention is not orig_post

    seen_calls.clear()
    q_fp8, k_fp8, v_fp8, _, ctx_fp8 = uly.pre_attention(
        q.as_subclass(_FakeTpuTensor),
        k.as_subclass(_FakeTpuTensor),
        v.as_subclass(_FakeTpuTensor),
        None,
    )
    out_fp8 = uly.post_attention(ctx_in.as_subclass(_FakeTpuTensor), ctx_fp8)

    # Pre-attention packs Q/K/V along dim=0 (batch 3*1=3): native float8 + fp32 scale.
    # Post-attention sends attn_output (batch 1): native float8 + fp32 scale.
    assert seen_calls == [
        (torch.float8_e4m3fn, (3, 8, 8, 128), 2, 1),
        (torch.float32, (3, 8, 8, 1), 2, 1),
        (torch.float8_e4m3fn, (1, 32, 2, 128), 1, 2),
        (torch.float32, (1, 32, 2, 1), 1, 2),
    ]

    for got, ref in (
        (q_fp8, q_ref),
        (k_fp8, k_ref),
        (v_fp8, v_ref),
        (out_fp8, out_ref),
    ):
        assert got.dtype == torch.bfloat16
        assert got.shape == ref.shape
        assert torch.isfinite(got).all()
        row_amax = ref.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        rel_row_err = ((got.float() - ref.float()).abs() / row_amax).max().item()
        # float8_e4m3fn has 3 mantissa bits (half-ULP <= 2^-4 = 0.0625 of binade).
        assert rel_row_err <= 0.07, f"unexpected per-row FP8 error {rel_row_err}"
        cos = torch.nn.functional.cosine_similarity(
            got.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert cos > 0.999, f"unexpected cosine similarity {cos}"

    # All-zero rows remain exact zeros without NaN or Inf.
    zero_mask = q_ref == 0
    assert (q_fp8[zero_mask] == 0).all()


def test_on_path_fallbacks_delegate_to_original_methods(monkeypatch, clean_ulysses_fp8):
    orig_pre, orig_post = clean_ulysses_fp8
    cls = uly_mod.UlyssesParallelAttention

    orig_pre_calls = 0
    orig_post_calls = 0

    def spy_orig_pre(self, query, key, value, attn_metadata, *args, **kwargs):
        nonlocal orig_pre_calls
        orig_pre_calls += 1
        return query, key, value, attn_metadata, "orig-ctx"

    def spy_orig_post(self, attn_output, ctx):
        nonlocal orig_post_calls
        orig_post_calls += 1
        return attn_output

    monkeypatch.setattr(cls, "pre_attention", spy_orig_pre)
    monkeypatch.setattr(cls, "post_attention", spy_orig_post)
    monkeypatch.setenv(fp8_mod.ULYSSES_FP8_A2A_ENV, "1")
    fp8_mod.reset_ulysses_fp8_a2a_cache()
    assert fp8_mod._patch_ulysses_fp8_a2a() is True

    q = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    q_tpu = q.as_subclass(_FakeTpuTensor)
    k_tpu = k.as_subclass(_FakeTpuTensor)
    v_tpu = v.as_subclass(_FakeTpuTensor)

    # Pre-attention fallback cases.
    uly = _make_ulysses_instance(world_size=4)
    # 1. Non-TPU tensor (CPU).
    uly.pre_attention(q, k, v, None)
    # 2. Non-bf16 dtype.
    q_f32 = q.float().as_subclass(_FakeTpuTensor)
    uly.pre_attention(q_f32, q_f32, q_f32, None)
    # 3. world_size == 1.
    _make_ulysses_instance(world_size=1).pre_attention(q_tpu, k_tpu, v_tpu, None)
    # 4. advanced_uaa mode.
    uly_uaa = _make_ulysses_instance(world_size=4)
    uly_uaa._ulysses_mode = "advanced_uaa"
    uly_uaa.pre_attention(q_tpu, k_tpu, v_tpu, None)
    # 5. a2a_permute enabled.
    uly_perm = _make_ulysses_instance(world_size=4)
    uly_perm._ulysses_a2a_permute = True
    uly_perm.pre_attention(q_tpu, k_tpu, v_tpu, None)
    # 6. Joint attention metadata.
    meta_joint = SimpleNamespace(
        joint_query=q_tpu,
        joint_key=k_tpu,
        joint_value=v_tpu,
        extra={},
        attn_mask=None,
        joint_attn_mask=None,
    )
    uly.pre_attention(q_tpu, k_tpu, v_tpu, meta_joint)
    # 7. Mismatched K/V shape (GQA).
    uly.pre_attention(q_tpu, k[:, :, :4, :].as_subclass(_FakeTpuTensor), v_tpu, None)
    # 8. Non-divisible head count.
    _make_ulysses_instance(world_size=3).pre_attention(q_tpu, k_tpu, v_tpu, None)
    assert orig_pre_calls == 8

    # Post-attention fallback cases.
    fp8_ctx_cls = fp8_mod._get_fp8_ctx_cls(uly_mod._UlyssesCtx)
    ctx_ok = fp8_ctx_cls(
        name="ulysses",
        ulysses_pg=uly._ulysses_pg,
        scatter_idx=2,
        gather_idx=1,
        use_sync=False,
    )
    assert isinstance(ctx_ok, uly_mod._UlyssesCtx)
    ctx_plain = uly_mod._UlyssesCtx(
        name="ulysses",
        ulysses_pg=uly._ulysses_pg,
        scatter_idx=2,
        gather_idx=1,
        use_sync=False,
    )
    out = torch.randn(1, 32, 2, 128, dtype=torch.bfloat16)
    out_tpu = out.as_subclass(_FakeTpuTensor)
    # 1. Non-TPU tensor.
    uly.post_attention(out, ctx_ok)
    # 2. Non-bf16 dtype.
    uly.post_attention(out.float().as_subclass(_FakeTpuTensor), ctx_ok)
    # 3. Joint ctx.
    ctx_joint = fp8_ctx_cls(
        name="ulysses",
        ulysses_pg=uly._ulysses_pg,
        scatter_idx=2,
        gather_idx=1,
        use_sync=False,
        joint_len=4,
    )
    uly.post_attention(out_tpu, ctx_joint)
    # 4. Non-_UlyssesCtx.
    uly.post_attention(out_tpu, object())
    # 5. world_size == 1.
    _make_ulysses_instance(world_size=1).post_attention(out_tpu, ctx_ok)
    # 6. Plain _UlyssesCtx (from delegated pre_attention, e.g. 2D mask / GQA).
    uly.post_attention(out_tpu, ctx_plain)
    assert orig_post_calls == 6
    del orig_pre, orig_post


def test_delegated_2d_mask_and_gqa_keep_post_attention_bf16(
    monkeypatch, clean_ulysses_fp8
):
    """Calls delegated in pre_attention (2D mask, GQA) stay BF16 in post_attention."""
    del clean_ulysses_fp8
    world_size = 4
    seen_dtypes: list[torch.dtype] = []

    class RecordingSeqAllToAll4D:
        @staticmethod
        def apply(pg, inp, scatter_idx, gather_idx, use_sync):
            del pg, use_sync
            seen_dtypes.append(inp.dtype)
            return _sim_a2a(inp, scatter_idx, gather_idx, world_size=world_size)

    monkeypatch.setattr(comm_mod, "SeqAllToAll4D", RecordingSeqAllToAll4D)
    monkeypatch.setattr(uly_mod, "SeqAllToAll4D", RecordingSeqAllToAll4D)
    monkeypatch.setattr(fp8_mod, "_is_tpu_tensor", lambda _x: True)
    monkeypatch.setenv(fp8_mod.ULYSSES_FP8_A2A_ENV, "1")
    fp8_mod.reset_ulysses_fp8_a2a_cache()
    assert fp8_mod._patch_ulysses_fp8_a2a() is True

    uly = _make_ulysses_instance(world_size=world_size)
    q = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)

    # 1. 2D mask delegates both pre_attention and post_attention in BF16.
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

    meta_2d = AttentionMetadata(
        attn_mask=torch.ones(1, 8 * world_size, dtype=torch.bool),
    )
    seen_dtypes.clear()
    q_ex, _, _, _, ctx_2d = uly.pre_attention(q, k, v, meta_2d)
    assert type(ctx_2d) is uly_mod._UlyssesCtx
    out_2d = uly.post_attention(q_ex, ctx_2d)
    assert out_2d.shape == q.shape
    assert torch.float8_e4m3fn not in seen_dtypes
    assert seen_dtypes == [torch.bfloat16] * 4

    # 2. GQA (mismatched K/V head count) delegates both pre and post in BF16.
    seen_dtypes.clear()
    k_gqa = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
    v_gqa = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
    q_ex, _, _, _, ctx_gqa = uly.pre_attention(q, k_gqa, v_gqa, None)
    assert type(ctx_gqa) is uly_mod._UlyssesCtx
    out_gqa = uly.post_attention(q_ex, ctx_gqa)
    assert out_gqa.shape == q.shape
    assert torch.float8_e4m3fn not in seen_dtypes
    assert seen_dtypes == [torch.bfloat16] * 4


def test_on_path_dynamo_zero_graph_breaks(monkeypatch, clean_ulysses_fp8):
    """ON pre_attention + post_attention trace as 1 graph with 0 graph breaks."""
    del clean_ulysses_fp8
    world_size = 4

    class TraceableSeqAllToAll4D:
        @staticmethod
        def apply(pg, inp, scatter_idx, gather_idx, use_sync):
            del pg, use_sync
            return _sim_a2a(inp, scatter_idx, gather_idx, world_size=world_size)

    monkeypatch.setattr(comm_mod, "SeqAllToAll4D", TraceableSeqAllToAll4D)
    monkeypatch.setattr(uly_mod, "SeqAllToAll4D", TraceableSeqAllToAll4D)
    monkeypatch.setattr(fp8_mod, "_is_tpu_tensor", lambda _x: True)
    monkeypatch.setenv(fp8_mod.ULYSSES_FP8_A2A_ENV, "1")
    fp8_mod.reset_ulysses_fp8_a2a_cache()
    assert fp8_mod._patch_ulysses_fp8_a2a() is True

    uly = _make_ulysses_instance(world_size=world_size)

    class _UlyssesBlock(torch.nn.Module):
        def forward(
            self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            q_ex, k_ex, v_ex, _, ctx = uly.pre_attention(q, k, v, None)
            attn_out = (q_ex + k_ex + v_ex).to(torch.bfloat16)
            return uly.post_attention(attn_out, ctx)

    torch.manual_seed(7)
    q = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    mod = _UlyssesBlock()

    torch._dynamo.reset()
    with torch.no_grad():
        eager_out = mod(q, k, v)
        explanation = torch._dynamo.explain(mod)(q, k, v)
    assert explanation.graph_count == 1, explanation
    assert explanation.graph_break_count == 0, explanation.break_reasons

    torch._dynamo.reset()
    compiled = torch.compile(mod, backend="eager", fullgraph=True, dynamic=False)
    with torch.no_grad():
        compiled_out = compiled(q, k, v)
    torch.testing.assert_close(compiled_out, eager_out, rtol=0, atol=0)


def test_ring_world_size_delegates_and_ring_one_uses_fp8(
    monkeypatch, clean_ulysses_fp8
):
    """ring_world_size > 1 delegates pre/post; ring_world_size == 1 uses FP8."""
    del clean_ulysses_fp8
    cls = uly_mod.UlyssesParallelAttention
    world_size = 4
    orig_pre_calls = 0
    orig_post_calls = 0
    seen_dtypes: list[torch.dtype] = []

    class RecordingSeqAllToAll4D:
        @staticmethod
        def apply(pg, inp, scatter_idx, gather_idx, use_sync):
            del pg, use_sync
            seen_dtypes.append(inp.dtype)
            return _sim_a2a(inp, scatter_idx, gather_idx, world_size=world_size)

    def spy_orig_pre(self, query, key, value, attn_metadata, *args, **kwargs):
        nonlocal orig_pre_calls
        del args, kwargs
        orig_pre_calls += 1
        plain_ctx = uly_mod._UlyssesCtx(
            name="ulysses",
            ulysses_pg=self._ulysses_pg,
            scatter_idx=self._scatter_idx,
            gather_idx=self._gather_idx,
            use_sync=self._use_sync,
        )
        return query, key, value, attn_metadata, plain_ctx

    def spy_orig_post(self, attn_output, ctx):
        nonlocal orig_post_calls
        del self, ctx
        orig_post_calls += 1
        return attn_output

    monkeypatch.setattr(cls, "pre_attention", spy_orig_pre)
    monkeypatch.setattr(cls, "post_attention", spy_orig_post)
    monkeypatch.setattr(uly_mod, "SeqAllToAll4D", RecordingSeqAllToAll4D)
    monkeypatch.setattr(fp8_mod, "_is_tpu_tensor", lambda _x: True)
    monkeypatch.setenv(fp8_mod.ULYSSES_FP8_A2A_ENV, "1")
    fp8_mod.reset_ulysses_fp8_a2a_cache()
    assert fp8_mod._patch_ulysses_fp8_a2a() is True
    fp8_ctx_cls = fp8_mod._get_fp8_ctx_cls(uly_mod._UlyssesCtx)

    q = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)

    # ring_world_size=2 delegates pre_attention and post_attention (non-FP8 ctx).
    uly_ring2 = _make_ulysses_instance(world_size=world_size)
    uly_ring2._sp_group.ring_world_size = 2
    q_r2, _, _, _, ctx_r2 = uly_ring2.pre_attention(q, k, v, None)
    assert orig_pre_calls == 1
    assert type(ctx_r2) is uly_mod._UlyssesCtx
    assert seen_dtypes == []
    out_r2 = uly_ring2.post_attention(q_r2, ctx_r2)
    assert orig_post_calls == 1
    assert out_r2 is q_r2
    assert seen_dtypes == []

    # ring_world_size=1 takes the FP8 path for both pre and post.
    uly_ring1 = _make_ulysses_instance(world_size=world_size)
    assert uly_ring1._sp_group.ring_world_size == 1
    q_r1, _, _, _, ctx_r1 = uly_ring1.pre_attention(q, k, v, None)
    assert orig_pre_calls == 1
    assert type(ctx_r1) is fp8_ctx_cls
    assert seen_dtypes == [torch.float8_e4m3fn, torch.float32]
    seen_dtypes.clear()
    out_r1 = uly_ring1.post_attention(q_r1, ctx_r1)
    assert orig_post_calls == 1
    assert out_r1.shape == q.shape
    assert seen_dtypes == [torch.float8_e4m3fn, torch.float32]
