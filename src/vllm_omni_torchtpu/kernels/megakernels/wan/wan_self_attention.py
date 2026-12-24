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
"""Head-major Wan2.2 self-attention around the fused Ulysses / ring ops.

Installed only with ``VLLM_OMNI_TPU_RING_ULYSSES_BHSD=1`` or
``VLLM_OMNI_TPU_ULYSSES_BHSD=1`` (both off by default). It replaces the
attention call of ``rope.wan_self_attention_fused`` for the calls that
``ring_ulysses_bhsd`` or ``ulysses_bhsd`` supports; every other call goes to
the forward that was installed before.

With ``VLLM_OMNI_TPU_WAN_QKNORM_BHSD``, ``..._WAN_QKV_BHSD`` and
``..._WAN_QKV_PRECOMPUTE_STATS`` set, one kernel writes q, k and v head-major
and reduces the statistics of the ring fixed-m bound; with
``..._WAN_PRESCALE_QK`` it also folds ``softmax_scale * log2(e)`` into q.
"""

import contextlib
import functools
import math
import os
from typing import Any

import jax
import torch
from torch_tpu._internal import pallas
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.kernels.megakernels.wan.wan_qkv_norm_rope import (
    DEFAULT_QKV_STATS_BLOCK_ROWS,
    qkv_norm_rope_bhsd_with_stats,
)
from vllm_omni_torchtpu.rope import (
    _qk_norm_rope_op,
    _repeat_pairs,
    can_fuse_qk_norm_rope,
)

logger = init_logger(__name__)

# Deliberately not kernel.LOG2_E (1.44269504): the megakernels scale q by this
# value, and the two differ in the last bits of the product.
LOG2_E = 1.4426950408889634
WAN_QKNORM_BHSD_ENV = "VLLM_OMNI_TPU_WAN_QKNORM_BHSD"
WAN_QKV_BHSD_ENV = "VLLM_OMNI_TPU_WAN_QKV_BHSD"
WAN_QKV_PRECOMPUTE_STATS_ENV = "VLLM_OMNI_TPU_WAN_QKV_PRECOMPUTE_STATS"
WAN_PRESCALE_QK_ENV = "VLLM_OMNI_TPU_WAN_PRESCALE_QK"


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _wan_qknorm_bhsd_enabled() -> bool:
    return _env_enabled(WAN_QKNORM_BHSD_ENV)


def _wan_qkv_bhsd_enabled() -> bool:
    return _env_enabled(WAN_QKV_BHSD_ENV)


def _wan_qkv_precompute_stats_enabled() -> bool:
    return _env_enabled(WAN_QKV_PRECOMPUTE_STATS_ENV)


def _wan_prescale_qk_enabled() -> bool:
    return _env_enabled(WAN_PRESCALE_QK_ENV)


@functools.cache
def _qkv_norm_rope_bhsd_stats_op(
    block_rows: int = DEFAULT_QKV_STATS_BLOCK_ROWS, *, prescaled: bool = False
):
    """Builds the torch custom op emitting ``(q, k, v, stats)`` in ``(B, H, ...)``."""
    suffix = "" if block_rows == DEFAULT_QKV_STATS_BLOCK_ROWS else f"_br{block_rows}"
    if prescaled:

        def wan_qkv_norm_rope_bhsd_stats_prescaled(
            qkv: jax.Array,
            wq: jax.Array,
            wk: jax.Array,
            cos: jax.Array,
            sin: jax.Array,
            valid_local_len: jax.Array,
            eps: float,
            head_dim: int,
            q_scale: float,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return qkv_norm_rope_bhsd_with_stats(
                qkv,
                wq,
                wk,
                cos,
                sin,
                valid_local_len,
                eps=eps,
                head_dim=head_dim,
                block_rows=block_rows,
                q_scale=q_scale,
                k_scale=1.0,
            )

        op = pallas.jax_op(
            f"pallas::wan_qkv_norm_rope_bhsd_stats{suffix}_prescaled",
            wan_qkv_norm_rope_bhsd_stats_prescaled,
        )

        def fake_prescaled(
            qkv, wq, wk, cos, sin, valid_local_len, eps, head_dim, q_scale
        ):
            batch, seq, three_dim = qkv.shape
            num_heads = (three_dim // 3) // head_dim
            shape = (batch, num_heads, seq, head_dim)
            stats_shape = (batch, num_heads, 2 * head_dim)
            return (
                qkv.new_empty(shape),
                qkv.new_empty(shape),
                qkv.new_empty(shape),
                qkv.new_empty(stats_shape, dtype=torch.float32),
            )

        op.register_fake(fake_prescaled)
        return op

    def wan_qkv_norm_rope_bhsd_stats(
        qkv: jax.Array,
        wq: jax.Array,
        wk: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        valid_local_len: jax.Array,
        eps: float,
        head_dim: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return qkv_norm_rope_bhsd_with_stats(
            qkv,
            wq,
            wk,
            cos,
            sin,
            valid_local_len,
            eps=eps,
            head_dim=head_dim,
            block_rows=block_rows,
        )

    op = pallas.jax_op(
        f"pallas::wan_qkv_norm_rope_bhsd_stats{suffix}", wan_qkv_norm_rope_bhsd_stats
    )

    def fake(qkv, wq, wk, cos, sin, valid_local_len, eps, head_dim):
        batch, seq, three_dim = qkv.shape
        num_heads = (three_dim // 3) // head_dim
        shape = (batch, num_heads, seq, head_dim)
        stats_shape = (batch, num_heads, 2 * head_dim)
        return (
            qkv.new_empty(shape),
            qkv.new_empty(shape),
            qkv.new_empty(shape),
            qkv.new_empty(stats_shape, dtype=torch.float32),
        )

    op.register_fake(fake)
    return op


_VALID_LOCAL_LEN_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}


def _resolve_valid_local_len(attn: Any, seq_local: int) -> int:
    """Return this rank's valid local token count ``in [0, seq_local]``."""
    attn_layer = getattr(attn, "attn", None)
    ring_runner = getattr(attn_layer, "ring_runner", None)
    sp_group = getattr(ring_runner, "_sp_group", None)
    if sp_group is None:
        return seq_local
    ring_size = int(getattr(sp_group, "ring_world_size", 1) or 1)
    uly_size = int(getattr(sp_group, "ulysses_world_size", 1) or 1)
    if ring_size <= 0 or uly_size <= 0:
        return seq_local
    try:
        from vllm_omni.diffusion.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )
    except ImportError:
        return seq_local
    if not is_forward_context_available():
        return seq_local
    ctx = get_forward_context()
    orig_seq = getattr(ctx, "sp_original_seq_len", None)
    pad_size = getattr(ctx, "sp_padding_size", 0) or 0
    if (
        not bool(getattr(ctx, "sp_ring_shard_padded", False))
        or pad_size <= 0
        or orig_seq is None
        or orig_seq % ring_size != 0
    ):
        return seq_local
    shard_real = int(orig_seq) // ring_size
    if not (0 < shard_real < seq_local * uly_size):
        return seq_local
    uly_rank = getattr(sp_group, "ulysses_rank", None)
    if uly_rank is None:
        from vllm_omni.diffusion.distributed.parallel_state import (
            get_ulysses_parallel_rank,
        )

        uly_rank = get_ulysses_parallel_rank()
    valid = shard_real - int(uly_rank) * seq_local
    return max(0, min(seq_local, valid))


def _get_valid_local_len_tensor(
    attn: Any, seq_local: int, device: torch.device
) -> torch.Tensor:
    """Return a cached, materialized ``int32[1]`` tensor for ``valid_local_len``."""
    valid_len = _resolve_valid_local_len(attn, seq_local)
    dev_key = f"{device.type}:{device.index if device.index is not None else 0}"
    cache_key = (dev_key, seq_local, valid_len)
    cached = _VALID_LOCAL_LEN_CACHE.get(cache_key)
    if cached is not None:
        return cached
    t = torch.tensor([valid_len], dtype=torch.int32, device=device)
    if device.type == "tpu":
        with contextlib.suppress(Exception):
            import torch_tpu

            torch_tpu.tpu.synchronize_tensors([t], wait=True)
    _VALID_LOCAL_LEN_CACHE[cache_key] = t
    return t


def _resolve_softmax_scale(attn: Any) -> float:
    attn_layer = getattr(attn, "attn", None)
    attn_impl = getattr(attn_layer, "attention", None)
    scale = getattr(attn_impl, "softmax_scale", None)
    if scale is None:
        scale = getattr(attn_layer, "softmax_scale", None)
    if scale is None:
        scale = 1.0 / math.sqrt(attn.head_dim)
    return float(scale)


def _table_3d(t: torch.Tensor, seq: int, head_dim: int) -> torch.Tensor:
    """Return ``(1 or B, seq, head_dim)`` repeated-pair RoPE table."""
    if t.ndim == 2 and t.shape[-1] == head_dim:
        return t.reshape(-1, seq, head_dim)
    if t.ndim == 3 and t.shape[-1] == head_dim:
        return t
    return _repeat_pairs(t.reshape(t.shape[0], seq, -1))


_PATCHED = "_tpu_wan_self_attention_bhsd_patched"


def can_use_wan_self_attention_bhsd(
    attn: Any, hidden_states: torch.Tensor, rotary_emb: Any, attn_metadata: Any = None
) -> bool:
    """Whether a fused head-major attention op takes this call."""
    from vllm_omni_torchtpu.kernels.megakernels.wan import (
        ring_ulysses_bhsd,
        ulysses_bhsd,
    )

    return can_fuse_qk_norm_rope(attn, hidden_states, rotary_emb) and (
        ulysses_bhsd.can_use_ulysses_bhsd(attn, hidden_states, attn_metadata)
        or ring_ulysses_bhsd.can_use_ring_ulysses_bhsd(
            attn, hidden_states, attn_metadata
        )
    )


def wan_self_attention_bhsd(
    attn: Any,
    hidden_states: torch.Tensor,
    rotary_emb: tuple,
    attn_metadata: Any = None,
) -> torch.Tensor:
    """``WanSelfAttention.forward`` with a fused head-major attention op.

    Same computation as vLLM-Omni's forward (QKV projection, q/k RMSNorm over
    all heads, interleaved half-dim RoPE, attention, output projection). The
    caller checks ``can_use_wan_self_attention_bhsd`` first.
    """
    from vllm_omni_torchtpu.kernels.megakernels.wan import (
        ring_ulysses_bhsd,
        ulysses_bhsd,
    )

    qkv, _ = attn.to_qkv(hidden_states)
    batch, seq, width = qkv.shape
    cos, sin = rotary_emb  # (1 or batch, seq, 1, head_dim / 2) or pre-expanded
    cos_3d = _table_3d(cos, seq, attn.head_dim)
    sin_3d = _table_3d(sin, seq, attn.head_dim)
    use_ulysses = ulysses_bhsd.can_use_ulysses_bhsd(attn, hidden_states, attn_metadata)

    value_bhsd: torch.Tensor | None = None
    qkv_stats: torch.Tensor | None = None
    use_qkv_stats = (
        not use_ulysses
        and _wan_qknorm_bhsd_enabled()
        and _wan_qkv_bhsd_enabled()
        and _wan_qkv_precompute_stats_enabled()
    )
    prescale = (
        use_qkv_stats
        and _wan_prescale_qk_enabled()
        and not getattr(getattr(attn, "attn", None), "causal", False)
        and getattr(attn_metadata, "attn_mask", None) is None
    )
    q_scale = _resolve_softmax_scale(attn) * LOG2_E if prescale else 1.0

    if use_qkv_stats:
        valid_len_t = _get_valid_local_len_tensor(attn, seq, qkv.device)
        stats_op = _qkv_norm_rope_bhsd_stats_op(prescaled=prescale)
        op_args: list[Any] = [
            qkv,
            attn.norm_q.weight,
            attn.norm_k.weight,
            cos_3d,
            sin_3d,
            valid_len_t,
            attn.norm_q.variance_epsilon,
            attn.head_dim,
        ]
        if prescale:
            op_args.append(q_scale)
        query, key, value_bhsd, qkv_stats = stats_op(*op_args)
    else:
        cos_2d = cos_3d.expand(batch, seq, attn.head_dim).reshape(batch * seq, -1)
        sin_2d = sin_3d.expand(batch, seq, attn.head_dim).reshape(batch * seq, -1)
        query, key = _qk_norm_rope_op()(
            qkv.reshape(batch * seq, width),
            attn.norm_q.weight,
            attn.norm_k.weight,
            cos_2d,
            sin_2d,
            attn.norm_q.variance_epsilon,
            attn.head_dim,
            1.0,  # q_scale
        )
        query = query.reshape(batch, seq, attn.num_heads, attn.head_dim)
        key = key.reshape(batch, seq, attn.num_heads, attn.head_dim)

    if use_ulysses:
        out = ulysses_bhsd.ulysses_flash_attention(
            query,
            key,
            qkv,
            attn,
            attn_metadata,
            qk_prescaled=prescale,
        )
        return attn.dropout(attn.to_out(out.type_as(qkv)))

    ring_kwargs: dict[str, Any] = {"qk_prescaled": prescale}
    if value_bhsd is not None:
        ring_kwargs["value_bhsd"] = value_bhsd
    if qkv_stats is not None:
        ring_kwargs["precomputed_stats"] = qkv_stats
    out = ring_ulysses_bhsd.ring_ulysses_flash_attention(
        query,
        key,
        qkv,
        attn,
        attn_metadata,
        **ring_kwargs,
    )
    return attn.dropout(attn.to_out(out.type_as(query)))


def patch_wan_self_attention_bhsd() -> None:
    """Route ``WanSelfAttention`` through the head-major ops when opted in.

    Runs after ``_patch_wan_fused_qk_norm_rope`` and wraps the forward that it
    installs.
    """
    from vllm_omni_torchtpu.kernels.megakernels.wan import (
        ring_ulysses_bhsd,
        ulysses_bhsd,
    )

    flags = [
        env
        for env, enabled in (
            (
                ring_ulysses_bhsd.RING_ULYSSES_BHSD_ENV,
                ring_ulysses_bhsd.ring_ulysses_bhsd_enabled(),
            ),
            (ulysses_bhsd.ULYSSES_BHSD_ENV, ulysses_bhsd.ulysses_bhsd_enabled()),
        )
        if enabled
    ]
    if not flags:
        return
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanSelfAttention

    current = WanSelfAttention.forward
    if getattr(current, _PATCHED, False):
        return

    def _bhsd_forward(
        self: Any,
        hidden_states: torch.Tensor,
        rotary_emb: Any = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        if not can_use_wan_self_attention_bhsd(
            self, hidden_states, rotary_emb, attn_metadata
        ):
            return current(self, hidden_states, rotary_emb, attn_metadata)
        return wan_self_attention_bhsd(self, hidden_states, rotary_emb, attn_metadata)

    setattr(_bhsd_forward, _PATCHED, True)
    WanSelfAttention.forward = _bhsd_forward
    logger.info(
        "Applied TPU patch: head-major Wan self-attention (%s).", ", ".join(flags)
    )
