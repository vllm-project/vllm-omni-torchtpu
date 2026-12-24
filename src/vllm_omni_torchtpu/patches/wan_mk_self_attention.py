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
"""Run Wan2.2 self-attention as one Pallas op on a ring x Ulysses 2x2 mesh.

Gated on ``VLLM_OMNI_TPU_WAN_MK_SELF_ATTN=1`` (off by default; nothing is patched
otherwise).

The kernels need shards of a multiple of 256 tokens, and Wan2.2 720p has 18900
per rank. ``WanTransformer3DModel.forward`` therefore decides once per call
whether the kernels fit the request. If they do, the sequence-parallel hooks pad
every ring shard at its end, the blocks run the op, which never attends to the
padding, and the gather hook drops it. If not, the whole call runs as without the
flag. The decision cannot change between the split and the gather.
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import math
from typing import Any

import torch
from vllm_torchtpu.envs import env_bool
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)

WAN_MK_SELF_ATTN_ENV = "VLLM_OMNI_TPU_WAN_MK_SELF_ATTN"
_PATCHED = "_tpu_wan_mk_self_attn_patched"
_LANES = 128


@dataclasses.dataclass(frozen=True)
class _Plan:
    """What one transformer call needs to split, attend and gather."""

    outer_size: int
    seq_len: int
    pad: int  # rows added to each of the two ring shards

    @property
    def kv_seq_len(self) -> int | None:
        return self.seq_len // 2 if self.pad else None


_plan: contextvars.ContextVar[_Plan | None] = contextvars.ContextVar(
    "wan_mk_self_attention_plan", default=None
)


def _bf16_linear(linear: Any, in_features: int, out_features: int) -> bool:
    """A bf16 linear with a bias, on TPU, that is not wrapped or quantized."""
    qm = getattr(linear, "quant_method", None)
    if qm is not None and "Unquantized" not in qm.__class__.__name__:
        return False
    if (
        hasattr(linear, "base_layer")
        or getattr(linear, "lora_a", None) is not None
        or getattr(linear, "active_adapters", None)
        or "LoRA" in type(linear).__name__
    ):
        return False
    weight, bias = linear.weight, linear.bias
    return (
        isinstance(weight, torch.Tensor)
        and isinstance(bias, torch.Tensor)
        and weight.device.type == "tpu"
        and bias.device == weight.device
        and weight.dtype == bias.dtype == torch.bfloat16
        and weight.ndim == 2
        and weight.shape in ((out_features, in_features), (in_features, out_features))
        and bias.ndim == 1
        and bias.shape == (out_features,)
    )


def _valid_qk_norm_weight(norm: Any, dim: int) -> bool:
    weight = norm.weight
    return (
        isinstance(weight, torch.Tensor)
        and weight.device.type == "tpu"
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.shape == (dim,)
    )


def _attention_unsupported(attn: Any) -> str | None:
    """Why ``attn``, a ``WanSelfAttention``, cannot run as the op."""
    from vllm_omni.diffusion.layers.norm import RMSNorm

    from vllm_omni_torchtpu.attention import (
        TpuFlashAttentionImpl,
        uses_tpu_flash_diffusion_backend,
    )
    from vllm_omni_torchtpu.kernels.megakernels.wan.wan_kn_tile_pack import (
        _is_weight_flipped,
    )

    layer = attn.attn
    dim = attn.num_heads * attn.head_dim
    if attn.num_kv_heads != attn.num_heads or attn.to_gate_compress is not None:
        return "grouped or gate-compressed K/V"
    if not isinstance(attn.norm_q, RMSNorm) or not isinstance(attn.norm_k, RMSNorm):
        return "Q/K norm is not RMSNorm"
    if not _valid_qk_norm_weight(attn.norm_q, dim) or not _valid_qk_norm_weight(
        attn.norm_k, dim
    ):
        return "Q/K norm weights are not bf16/fp32 TPU tensors of shape (dim,)"
    if float(attn.norm_q.variance_epsilon) != float(attn.norm_k.variance_epsilon):
        return "Q/K norm variance_epsilon mismatch"
    if not _bf16_linear(attn.to_qkv, dim, 3 * dim) or not _bf16_linear(
        attn.to_out, dim, dim
    ):
        return "projections are not plain bf16 linears"
    try:
        _is_weight_flipped(attn.to_out)
    except ValueError:
        return "contradictory weight layout attributes on to_out"
    if layer.causal or layer._schedule_configured or layer.is_paged_kv_active():
        return "causal, scheduled or paged attention"
    if not layer.use_ring or not uses_tpu_flash_diffusion_backend(
        layer.ring_runner.attn_backend_pref
    ):
        return "not the TPU ring attention backend"
    if type(layer.attention) is not TpuFlashAttentionImpl:
        return "custom attention implementation"
    if layer.attention.softmax_scale is None:
        return "missing softmax_scale"
    return None


def _make_plan(
    model: Any, hidden_states: torch.Tensor, timestep: torch.Tensor
) -> tuple[_Plan | None, str]:
    """The plan for this call, or None and the reason."""
    from vllm_omni.diffusion.distributed.parallel_state import (
        get_ring_parallel_world_size,
        get_ulysses_parallel_world_size,
        is_pipeline_first_stage,
        is_pipeline_last_stage,
    )
    from vllm_omni.diffusion.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    from vllm_omni_torchtpu.attention import validate_ring_mesh_groups
    from vllm_omni_torchtpu.kernels.megakernels.wan import self_attention as kernels
    from vllm_omni_torchtpu.patches import omni_compile_mode

    ring_size = get_ring_parallel_world_size()
    uly_size = get_ulysses_parallel_world_size()
    if (ring_size, uly_size) != (kernels.RING_SIZE, kernels.ULY_SIZE):
        return None, f"ring={ring_size}, ulysses={uly_size}, not 2 and 2"
    if not is_pipeline_first_stage() or not is_pipeline_last_stage():
        return None, "pipeline parallelism"
    if torch.is_grad_enabled():
        return None, "autograd is enabled"
    if (
        torch.compiler.is_compiling()
        or omni_compile_mode() != "0"
        or not is_forward_context_available()
    ):
        return None, "torch.compile or no forward context"
    parallel_config = get_forward_context().omni_diffusion_config.parallel_config
    if parallel_config is not None and parallel_config.mask_sp_padding:
        return None, "mask_sp_padding is set"
    if hidden_states.device.type != "tpu" or hidden_states.dtype != torch.bfloat16:
        return None, f"{hidden_states.dtype} input on {hidden_states.device}"
    if len(hidden_states.shape) != 5 or len(model.config.patch_size) != 3:
        raise ValueError(
            f"expected 5D latents with 3D patch_size, got {hidden_states.shape} "
            f"and {model.config.patch_size}"
        )
    if hidden_states.shape[0] != 1 or timestep.ndim != 1:
        return None, "batched request or per-token timesteps"
    if not model.blocks:
        raise ValueError("WanTransformer3DModel has no blocks")
    first_attn = model.blocks[0].attn1
    expected_heads = (first_attn.num_heads, first_attn.head_dim)
    for block in model.blocks:
        if (block.attn1.num_heads, block.attn1.head_dim) != expected_heads:
            return None, "heterogeneous block dimensions"
        reason = _attention_unsupported(block.attn1)
        if reason is not None:
            return None, reason
        if any(True for _ in block.norm1.parameters()) or block.training:
            return None, "affine norm1 or training mode"

    seq_len = math.prod(
        size // patch
        for size, patch in zip(
            hidden_states.shape[2:], model.config.patch_size, strict=True
        )
    )
    if seq_len % ring_size != 0:
        return None, f"{seq_len} tokens do not split over the ring"
    shard = seq_len // ring_size
    pad = -shard % (uly_size * _LANES)
    if not kernels.supports_shape(
        first_attn.num_heads * first_attn.head_dim,
        first_attn.head_dim,
        (shard + pad) // uly_size,
        shard if pad else None,
    ):
        return None, f"no block sizes for {seq_len} tokens"

    world_size = torch.distributed.get_world_size()
    if world_size % (ring_size * uly_size) != 0:
        raise ValueError(
            f"world_size={world_size} is not divisible by {ring_size * uly_size}"
        )
    outer_size = world_size // (ring_size * uly_size)
    validate_ring_mesh_groups(outer_size, ring_size, uly_size)
    return _Plan(outer_size, seq_len, pad), ""


def _repeat_pairs(table: torch.Tensor, seq_local: int) -> torch.Tensor:
    """Half-width RoPE table to ``(1, 1, 1, S, D)``, every value twice."""
    half = table.reshape(1, 1, 1, seq_local, -1)
    return half.unsqueeze(-1).expand(*half.shape, 2).flatten(-2)


def _self_attention_residual(
    block: Any,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    gate: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    plan: _Plan,
) -> torch.Tensor:
    from vllm_omni_torchtpu.kernels.diffusion_attention.kernel import LOG2_E
    from vllm_omni_torchtpu.kernels.megakernels.wan.self_attention import (
        self_attention_op,
    )
    from vllm_omni_torchtpu.kernels.megakernels.wan.wan_kn_tile_pack import (
        _is_weight_flipped,
    )

    attn = block.attn1
    _, seq_local, dim = x.shape
    op = self_attention_op(
        plan.outer_size,
        attn.head_dim,
        plan.kv_seq_len,
        attn.to_qkv.weight.shape[0] == dim,
        # A square weight does not tell its layout.
        _is_weight_flipped(attn.to_out),
    )
    out = op(
        x.reshape(1, 1, 1, seq_local, dim),
        scale.reshape(1, 1, 1, 1, dim),
        shift.reshape(1, 1, 1, 1, dim),
        attn.to_qkv.weight,
        attn.to_qkv.bias,
        attn.norm_q.weight,
        attn.norm_k.weight,
        _repeat_pairs(rotary_emb[0], seq_local),
        _repeat_pairs(rotary_emb[1], seq_local),
        attn.to_out.weight,
        attn.to_out.bias,
        gate.reshape(1, 1, 1, 1, dim),
        float(block.norm1.eps),
        float(attn.norm_q.variance_epsilon),
        float(attn.attn.attention.softmax_scale) * LOG2_E,
    )
    return out.reshape(1, seq_local, dim)


def _patch_block(block_cls: Any) -> None:
    orig_forward = block_cls.forward

    @functools.wraps(orig_forward)
    def _forward(
        self: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        hidden_states_mask: torch.Tensor | None = None,
        vsa_dit_seq_shape: tuple[int, int, int] | None = None,
        preserve_vsa_all_blocks: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        plan = _plan.get()
        # vsa_dit_seq_shape is passed unconditionally by WanTransformer3DModel
        # for optional sparse-attention metadata and is unused by dense
        # TpuFlashAttentionImpl. Fall back on masks, VSA preservation, 4D
        # per-token temb, or unknown extra arguments.
        if (
            plan is None
            or temb.ndim != 3
            or hidden_states_mask is not None
            or preserve_vsa_all_blocks
            or args
            or kwargs
        ):
            return orig_forward(
                self,
                hidden_states,
                encoder_hidden_states,
                temb,
                rotary_emb,
                hidden_states_mask,
                vsa_dit_seq_shape,
                preserve_vsa_all_blocks,
                *args,
                **kwargs,
            )
        shift, scale, gate, c_shift, c_scale, c_gate = (
            self.scale_shift_table + temb
        ).chunk(6, dim=1)
        x = _self_attention_residual(
            self, hidden_states, shift, scale, gate, rotary_emb, plan
        )
        # The rest is WanTransformerBlock.forward.
        x = (x + self.attn2(self.norm2(x).type_as(x), encoder_hidden_states, None)).to(
            x.dtype
        )
        x = (x + self.ffn(self.norm3(x, c_scale, c_shift).type_as(x)) * c_gate).to(
            x.dtype
        )
        # One graph per block.
        synchronize_tensors([x], wait=False)
        return x

    block_cls.forward = _forward


def _patch_model(model_cls: Any) -> None:
    orig_forward = model_cls.forward

    @functools.wraps(orig_forward)
    def _forward(
        self: Any,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        plan, reason = _make_plan(self, hidden_states, timestep)
        if plan is None:
            logger.warning_once(
                "%s=1 has no effect on this request: %s.", WAN_MK_SELF_ATTN_ENV, reason
            )
        # Invalidate cached sharded RoPE when switching between padded and
        # unpadded calls on the same model instance (e.g. with #123 or an
        # upstream RoPE cache fix).
        want_pad = plan.pad if plan is not None else 0
        if getattr(self, "_tpu_wan_mk_rope_pad", None) != want_pad:
            if getattr(self, "_cached_rope_emb", None) is not None:
                self._cached_rope_resolution = None
                self._cached_rope_emb = None
            self._tpu_wan_mk_rope_pad = want_pad
        token = _plan.set(plan)
        try:
            return orig_forward(self, hidden_states, timestep, *args, **kwargs)
        finally:
            _plan.reset(token)

    setattr(_forward, _PATCHED, True)
    model_cls.forward = _forward


def _patch_split_hook(hook_cls: Any) -> None:
    orig_shard = hook_cls._shard_with_auto_pad

    # Not functools.wraps: it copies attributes, and a hook below may use one to
    # announce that it accepts a placeholder for x. This one reads x.
    def _shard(
        self: Any, x: torch.Tensor, dim: int, shard_group: str | None
    ) -> torch.Tensor:
        plan = _plan.get()
        if plan is None or not plan.pad:
            return orig_shard(self, x, dim, shard_group)
        from vllm_omni.diffusion.distributed.parallel_state import (
            get_ring_parallel_rank,
            get_ulysses_parallel_rank,
        )

        if shard_group is not None or x.size(dim) != plan.seq_len:
            raise ValueError(
                f"expected {plan.seq_len} tokens in one group, got {x.size(dim)} "
                f"in {shard_group!r}"
            )
        shard = x.chunk(2, dim=dim)[get_ring_parallel_rank()]
        padding = list(shard.shape)
        padding[dim] = plan.pad
        shard = torch.cat([shard, shard.new_zeros(padding)], dim=dim)
        return shard.chunk(2, dim=dim)[get_ulysses_parallel_rank()]

    hook_cls._shard_with_auto_pad = _shard


def _patch_gather_hook(hook_cls: Any) -> None:
    orig_post_forward = hook_cls.post_forward

    @functools.wraps(orig_post_forward)
    def _post_forward(self: Any, module: Any, output: Any) -> Any:
        output = orig_post_forward(self, module, output)
        plan = _plan.get()
        if plan is None or not plan.pad:
            return output
        if not isinstance(output, torch.Tensor) or len(self.metadata) != 1:
            raise ValueError("expected proj_out to return one tensor")
        dim = self.metadata[0].gather_dim
        if output.size(dim) != plan.seq_len + 2 * plan.pad:
            raise ValueError(
                f"expected {plan.seq_len + 2 * plan.pad} gathered tokens, "
                f"got {output.size(dim)}"
            )
        return (
            output.unflatten(dim, (2, -1))
            .narrow(dim + 1, 0, plan.seq_len // 2)
            .flatten(dim, dim + 1)
        )

    hook_cls.post_forward = _post_forward


def patch_wan_mk_self_attention() -> None:
    """Install the hooks if ``VLLM_OMNI_TPU_WAN_MK_SELF_ATTN=1``."""
    if not env_bool(WAN_MK_SELF_ATTN_ENV, False)():
        return
    from vllm_omni.diffusion.hooks import sequence_parallel
    from vllm_omni.diffusion.models.wan2_2 import wan2_2_transformer as wan

    if getattr(wan.WanTransformer3DModel.forward, _PATCHED, False):
        return
    _patch_block(wan.WanTransformerBlock)
    _patch_split_hook(sequence_parallel.SequenceParallelSplitHook)
    _patch_gather_hook(sequence_parallel.SequenceParallelGatherHook)
    _patch_model(wan.WanTransformer3DModel)
    logger.info("Applied TPU patch: Wan self-attention megakernel.")
