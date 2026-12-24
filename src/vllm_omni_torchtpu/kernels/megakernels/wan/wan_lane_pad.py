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
"""Lane-multiple sequence padding for the sequence-parallel split (Wan2.2).

Opt-in with ``VLLM_OMNI_TPU_WAN_LANE_PAD=1``; unset (the default) nothing is
patched. Works standalone on ``c2u4`` (``TpuFlashAttentionImpl``), on
``c2r2u2`` (ring attention, symmetric per-ring-shard padding), and with
``VLLM_OMNI_TPU_ULYSSES_BHSD=1``.

For ``ring_size = R``, ``ulysses_size = U``, ``world = R * U``:
each ring shard of ``shard_real = seq_len // R`` rows is padded at its end by
``pad_per_ring = (-shard_real) % (U * 128)`` zeros, so every rank holds
``(shard_real + pad_per_ring) // U`` rows (Wan2.2 720p: ``75,600`` ->
``75,776`` on ``c2u4`` and ``37,888`` per ring shard on ``c2r2u2``, giving
``18,944 = 148 * 128`` rows on all 4 ranks). Every attention path masks K/V
beyond ``kv_seq_len = shard_real`` via ``ctx.sp_original_seq_len``, and
``proj_out`` gather drops the ``pad_per_ring`` tail from each ring shard.

The fused head-major ops mask the padding themselves. The default attention
kernels in ``attention.py`` do not know about it, so
``patch_wan_lane_pad_attention`` sends the padded calls that reach them to
masking kernels.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Any

import jax
import torch
from jax.sharding import PartitionSpec
from torch_tpu._internal import pallas
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

WAN_LANE_PAD_ENV = "VLLM_OMNI_TPU_WAN_LANE_PAD"
_LANES = 128
_PATCHED = "_tpu_wan_lane_pad_patched"
_GATHER_PATCHED = "_tpu_wan_lane_pad_gather_patched"
_ATTENTION_PATCHED = "_tpu_wan_lane_pad_attention_patched"


def wan_lane_pad_enabled() -> bool:
    return os.environ.get(WAN_LANE_PAD_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def lane_pad_size(seq_len: int, world_size: int) -> int:
    """Trailing pad that makes ``seq_len`` a multiple of ``world_size * 128``."""
    return (-seq_len) % (world_size * _LANES)


def ring_lane_pad_spec(seq_len: int, ring_size: int, uly_size: int) -> tuple[int, int]:
    """Return ``(shard_real, pad_per_ring)`` for symmetric per-ring-shard padding."""
    if ring_size <= 0 or uly_size <= 0 or seq_len % ring_size != 0:
        return seq_len, 0
    shard_real = seq_len // ring_size
    return shard_real, lane_pad_size(shard_real, uly_size)


def padded_self_attn_kv_seq_len(
    q_len: int, kv_len: int, *, ring_size: int = 1
) -> int | None:
    """Real K/V length per ring shard when ``wan_lane_pad`` padded self-attention."""
    from vllm_omni.diffusion.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    if q_len != kv_len or ring_size <= 0 or not is_forward_context_available():
        return None
    ctx = get_forward_context()
    real = ctx.sp_original_seq_len
    pad = ctx.sp_padding_size
    if real is None or not pad or real % ring_size != 0 or pad % ring_size != 0:
        return None
    shard_real = int(real) // ring_size
    shard_pad = int(pad) // ring_size
    if kv_len != shard_real + shard_pad:
        return None
    return shard_real


def padded_ring_kv_seq_len(q_len: int, kv_len: int, ring_size: int) -> int | None:
    """Real K/V rows per ring shard when ``patch_wan_lane_pad`` padded each one."""
    from vllm_omni.diffusion.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    if not is_forward_context_available() or not getattr(
        get_forward_context(), "sp_ring_shard_padded", False
    ):
        return None
    return padded_self_attn_kv_seq_len(q_len, kv_len, ring_size=ring_size)


@functools.cache
def _masked_flash_attention_op(kv_seq_len: int) -> Any:
    """Flash attention op over ``(B, S, H, D)`` that ignores K/V rows past the end."""
    from vllm_omni_torchtpu.kernels.megakernels.wan.ulysses_bhsd import (
        flash_attention_bhsd_local,
    )

    def masked_flash_attention(
        q: jax.Array, k: jax.Array, v: jax.Array, scale: float
    ) -> jax.Array:
        out = flash_attention_bhsd_local(
            q.swapaxes(1, 2),
            k.swapaxes(1, 2),
            v.swapaxes(1, 2),
            scale=scale,
            kv_seq_len=kv_seq_len,
        )
        return out.transpose(0, 3, 1, 2).astype(q.dtype)

    op = pallas.jax_op(
        f"pallas::wan_masked_flash_attention_kv{kv_seq_len}", masked_flash_attention
    )
    op.register_fake(lambda q, k, v, scale: q.new_empty((*q.shape[:3], v.shape[-1])))
    return op


@functools.cache
def _masked_ring_attention_op(
    outer_size: int, ring_size: int, uly_size: int, kv_seq_len: int
) -> Any:
    """1D ring attention op that ignores each ring shard's K/V rows past the end."""
    from vllm_omni_torchtpu.attention import validate_ring_mesh_groups
    from vllm_omni_torchtpu.kernels.megakernels.wan.ring_attention import (
        ring_flash_attention_bshd,
    )

    validate_ring_mesh_groups(outer_size, ring_size, uly_size)
    mesh = pallas.get_pallas_mesh(
        axis_names=("batch", "ring", "uly"),
        mesh_shape=(outer_size, ring_size, uly_size),
    )
    spec = PartitionSpec("batch", "ring", "uly", None, None, None, None)

    def _body(q: jax.Array, k: jax.Array, v: jax.Array, scale: float) -> jax.Array:
        out = ring_flash_attention_bshd(
            q[0, 0, 0],
            k[0, 0, 0],
            v[0, 0, 0],
            ring_axis="ring",
            scale=scale,
            kv_seq_len=kv_seq_len,
        )
        return out[None, None, None]

    def _fn(q: jax.Array, k: jax.Array, v: jax.Array, scale: float) -> jax.Array:
        return jax.shard_map(
            functools.partial(_body, scale=scale),
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )(q, k, v)

    # jax_op's stub types partition specs as tuple[tuple[str, ...], ...].
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        f"pallas::wan_masked_ring_attn_{outer_size}_{ring_size}_{uly_size}"
        f"_kv{kv_seq_len}",
        _fn,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec, None),
        output_partition_specs=(spec,),
    )
    op.register_fake(lambda q, k, v, scale: q.new_empty((*q.shape[:6], v.shape[-1])))
    return op


def _masked_ring_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float | None,
    *,
    ring_size: int,
    uly_size: int,
    outer_size: int | None,
    kv_seq_len: int,
) -> torch.Tensor:
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    if outer_size is None:
        block = ring_size * uly_size
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else block
        )
        outer_size = max(1, world_size // block)
    op = _masked_ring_attention_op(outer_size, ring_size, uly_size, kv_seq_len)
    q, k, v = (t.contiguous()[None, None, None] for t in (query, key, value))
    return op(q, k, v, float(scale)).reshape(*query.shape[:3], value.shape[-1])


def patch_wan_lane_pad_attention() -> None:
    """Mask the K/V padding in the calls that reach the default kernels.

    Must run before ``_patch_ring_attention``, which binds
    ``can_fuse_tpu_ring_ulysses`` and ``tpu_ring_flash_attention`` when it
    installs its hooks. Off unless ``VLLM_OMNI_TPU_WAN_LANE_PAD`` is set.
    """
    if not wan_lane_pad_enabled():
        return
    from vllm_omni_torchtpu import attention as attn_mod

    impl_cls = attn_mod.TpuFlashAttentionImpl
    if getattr(impl_cls.forward, _ATTENTION_PATCHED, False):
        return
    orig_forward = impl_cls.forward
    orig_can_fuse = attn_mod.can_fuse_tpu_ring_ulysses
    orig_ring = attn_mod.tpu_ring_flash_attention

    @functools.wraps(orig_forward)
    def _masked_forward(
        self: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        kv_len = padded_self_attn_kv_seq_len(query.shape[1], key.shape[1])
        if (
            kv_len is None
            or query.shape[2] % key.shape[2] != 0
            or self._sdpa_fallback_reason(query.dtype, attn_metadata) is not None
        ):
            return orig_forward(self, query, key, value, attn_metadata)
        extra = getattr(attn_metadata, "extra", None)
        prescaled = isinstance(extra, dict) and bool(
            extra.get(attn_mod.Q_PRESCALED_LOG2_KEY)
        )
        scale = 1.0 / attn_mod.LOG2_E if prescaled else self.softmax_scale
        return _masked_flash_attention_op(kv_len)(query, key, value, scale)

    @functools.wraps(orig_can_fuse)
    def _unpadded_can_fuse(
        attn_layer: Any,
        strategy: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        # The fused 2D kernel does not mask: run Ulysses outside and mask in
        # the 1D ring below.
        sp_group = getattr(getattr(attn_layer, "ring_runner", None), "_sp_group", None)
        ring_size = int(getattr(sp_group, "ring_world_size", 1))
        uly_size = int(getattr(sp_group, "ulysses_world_size", 1))
        padded = padded_ring_kv_seq_len(
            query.shape[1] * uly_size, key.shape[1] * uly_size, ring_size
        )
        return padded is None and orig_can_fuse(
            attn_layer, strategy, query, key, *args, **kwargs
        )

    @functools.wraps(orig_ring)
    def _masked_ring(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: float | None,
        *,
        ring_size: int,
        uly_size: int = 1,
        outer_size: int | None = None,
        fuse_ulysses: bool = False,
    ) -> torch.Tensor:
        kv_len = (
            None
            if fuse_ulysses
            else padded_ring_kv_seq_len(query.shape[1], key.shape[1], ring_size)
        )
        if kv_len is None or query.shape[2] % key.shape[2] != 0:
            return orig_ring(
                query,
                key,
                value,
                scale,
                ring_size=ring_size,
                uly_size=uly_size,
                outer_size=outer_size,
                fuse_ulysses=fuse_ulysses,
            )
        return _masked_ring_attention(
            query,
            key,
            value,
            scale,
            ring_size=ring_size,
            uly_size=uly_size,
            outer_size=outer_size,
            kv_seq_len=kv_len,
        )

    setattr(_masked_forward, _ATTENTION_PATCHED, True)
    impl_cls.forward = _masked_forward
    attn_mod.can_fuse_tpu_ring_ulysses = _unpadded_can_fuse
    attn_mod.tpu_ring_flash_attention = _masked_ring
    logger.info(
        "Applied TPU patch: %s (default attention kernels mask the K/V padding).",
        WAN_LANE_PAD_ENV,
    )


def patch_wan_lane_pad() -> None:
    """Install the symmetric lane-padded split and ring-aware gather hooks."""
    if not wan_lane_pad_enabled():
        return
    from vllm_omni.diffusion.hooks import sequence_parallel as sp_hooks

    split_cls = sp_hooks.SequenceParallelSplitHook
    orig = split_cls._shard_with_auto_pad
    if not getattr(orig, _PATCHED, False):

        def _lane_padded_shard(
            self: Any, x: torch.Tensor, dim: int, shard_group: str | None
        ) -> torch.Tensor:
            from vllm_omni.diffusion.distributed.parallel_state import (
                get_ring_parallel_rank,
                get_ring_parallel_world_size,
                get_sequence_parallel_world_size,
                get_ulysses_parallel_rank,
                get_ulysses_parallel_world_size,
            )
            from vllm_omni.diffusion.forward_context import (
                get_forward_context,
                is_forward_context_available,
            )

            world_size = get_sequence_parallel_world_size()
            ring_size = get_ring_parallel_world_size()
            uly_size = get_ulysses_parallel_world_size()
            seq_len = x.size(dim)
            _, pad_per_ring = ring_lane_pad_spec(seq_len, ring_size, uly_size)
            if (
                world_size == 1
                or shard_group is not None
                or uly_size <= 0
                or seq_len % ring_size != 0
                or pad_per_ring == 0
                or not is_forward_context_available()
            ):
                return orig(self, x, dim, shard_group)
            ctx = get_forward_context()
            total_pad = pad_per_ring * ring_size
            if ctx.sp_original_seq_len is None:
                ctx.sp_padding_size = total_pad
                ctx.sp_original_seq_len = seq_len
                if ring_size > 1:
                    ctx.sp_ring_shard_padded = True
            elif ctx.sp_original_seq_len != seq_len:
                # A second, differently sized sequence in the same region: leave
                # it to upstream rather than mix two padding schemes.
                return orig(self, x, dim, shard_group)
            ring_shard = (
                x.chunk(ring_size, dim=dim)[get_ring_parallel_rank()]
                if ring_size > 1
                else x
            )
            pad_shape = list(ring_shard.shape)
            pad_shape[dim] = pad_per_ring
            padded_shard = torch.cat(
                [ring_shard, ring_shard.new_zeros(pad_shape)], dim=dim
            )
            shard = padded_shard.chunk(uly_size, dim=dim)[get_ulysses_parallel_rank()]
            from vllm_omni_torchtpu.patches.wan_hlo_glue import wan_hlo_glue_enabled

            return shard.contiguous() if wan_hlo_glue_enabled() else shard

        setattr(_lane_padded_shard, _PATCHED, True)
        split_cls._shard_with_auto_pad = _lane_padded_shard

    gather_cls = sp_hooks.SequenceParallelGatherHook
    orig_gather_post = gather_cls.post_forward
    if not getattr(orig_gather_post, _GATHER_PATCHED, False):

        def _ring_aware_gather_post_forward(self: Any, module: Any, output: Any) -> Any:
            from vllm_omni.diffusion.distributed.parallel_state import (
                get_ring_parallel_world_size,
            )
            from vllm_omni.diffusion.forward_context import (
                get_forward_context,
                is_forward_context_available,
            )

            ring_size = get_ring_parallel_world_size()
            if ring_size <= 1 or not is_forward_context_available():
                return orig_gather_post(self, module, output)
            ctx = get_forward_context()
            orig_seq_len = ctx.sp_original_seq_len
            pad_size = ctx.sp_padding_size
            if orig_seq_len is None or not pad_size or orig_seq_len % ring_size != 0:
                return orig_gather_post(self, module, output)
            # Temporarily clear sp_original_seq_len so orig_gather_post does not
            # narrow(0, orig_seq_len) across per-ring-shard padding boundaries.
            ctx.sp_original_seq_len = None
            try:
                res = orig_gather_post(self, module, output)
            finally:
                ctx.sp_original_seq_len = orig_seq_len
            shard_real = orig_seq_len // ring_size
            is_tensor = isinstance(res, torch.Tensor)
            items = [res] if is_tensor else list(res)
            for i, spm in enumerate(self.metadata):
                if spm is None or spm.shard_group is not None:
                    continue
                t = items[i]
                if spm.expected_dims is not None and t.dim() != spm.expected_dims:
                    continue
                dim = spm.gather_dim
                if t.size(dim) == orig_seq_len + pad_size:
                    items[i] = (
                        t.unflatten(dim, (ring_size, -1))
                        .narrow(dim + 1, 0, shard_real)
                        .flatten(dim, dim + 1)
                    )
            return items[0] if is_tensor else type(res)(items)

        setattr(_ring_aware_gather_post_forward, _GATHER_PATCHED, True)
        gather_cls.post_forward = _ring_aware_gather_post_forward

    logger.info(
        "Applied TPU patch: %s (symmetric per-ring-shard pad to world/R x %d).",
        WAN_LANE_PAD_ENV,
        _LANES,
    )
