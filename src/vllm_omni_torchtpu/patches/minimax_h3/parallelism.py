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
"""Parallelism TPU patches for vLLM-Omni MiniMax-H3.

Covers video VAE tile-parallel equal-shape float all_gather and Ulysses
sequence-parallel full-span DiT embedding.
"""

from __future__ import annotations

import functools
import importlib
import types
from typing import Any

import torch
import torch.distributed
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.patches.minimax_h3.collectives import _synchronize
from vllm_omni_torchtpu.patches.minimax_h3.compat import (
    PIPELINE_MODULE,
    VAE_MODULE,
    _accelerator_is_tpu,
    _is_tpu,
    _loaded_module,
)

logger = init_logger(__name__)

TRANSFORMER_MODULE = "vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer"
SP_PARALLEL_STATE_MODULE = "vllm_omni.diffusion.distributed.parallel_state"


# -----------------------------------------------------------------------------
# Video VAE tile-parallel equal-shape gather.
# -----------------------------------------------------------------------------


def _vae_is_on_tpu(vae: Any) -> bool:
    device_target = getattr(vae, "_device_target", None)
    if _is_tpu(device_target):
        return True
    if device_target is not None:
        dtype = (
            device_target.split(":", 1)[0]
            if isinstance(device_target, str)
            else getattr(device_target, "type", None)
        )
        if dtype is not None and dtype != "privateuseone":
            return False
    return _accelerator_is_tpu()


def tpu_vae_tile_gather(
    self: Any,
    tasks: list[torch.Tensor],
    num_tiles: int,
) -> list[torch.Tensor]:
    """Equal-shape ``all_gather`` for ``MiniMaxH3VideoVAE`` tiled encode/decode.

    Pads short ranks with zeros to ``ceil(num_tiles / sp_size)``, gathers
    equal-shape tensors in ``tasks[0].dtype`` with device sync fences, and
    reassembles the ``num_tiles`` tiles in round-robin order.
    """
    state = self._native_parallel_state()
    group = state["sp_process_group"]
    sp_size = int(state["sp_size"])
    sp_rank = int(state["sp_rank"])

    if not tasks:
        raise ValueError(f"Found empty tasks on sp rank {sp_rank}")

    max_tasks = -(-num_tiles // sp_size)
    expected = -(-(num_tiles - sp_rank) // sp_size)
    if len(tasks) != expected:
        raise ValueError(
            f"sp rank {sp_rank} holds {len(tasks)} tiles but round-robin "
            f"ownership of {num_tiles} tiles across {sp_size} ranks gives it "
            f"{expected}"
        )
    if len(tasks) < max_tasks:
        pad = [torch.zeros_like(tasks[0]) for _ in range(max_tasks - len(tasks))]
        stacked = torch.stack(tasks + pad, dim=0).contiguous()
    else:
        stacked = torch.stack(tasks, dim=0).contiguous()

    gathered = [torch.empty_like(stacked) for _ in range(sp_size)]
    _synchronize(stacked.device)
    torch.distributed.all_gather(gathered, stacked, group=group)
    _synchronize(stacked.device)

    results: list[torch.Tensor] = [None] * num_tiles  # type: ignore[list-item]
    for rank in range(sp_size):
        num_rank_tasks = -(-(num_tiles - rank) // sp_size)
        for k in range(num_rank_tasks):
            results[k * sp_size + rank] = gathered[rank][k].clone()
    return results


def _install_tpu_tile_gather(vae: Any) -> None:
    if not _vae_is_on_tpu(vae):
        return
    model = getattr(vae, "model", None)
    if model is None:
        return
    current = getattr(model, "_all_gather_tiled_results", None)
    if (
        getattr(current, "__func__", None) is tpu_vae_tile_gather
        and getattr(current, "__self__", None) is vae
    ):
        return
    if getattr(vae, "_checkpoint_tile_gather", None) is None:
        vae._checkpoint_tile_gather = current
    model._all_gather_tiled_results = types.MethodType(tpu_vae_tile_gather, vae)
    logger.debug("[H3_VAE_GATHER] TPU tile gather bound on MiniMaxH3VideoVAE")


def _patch_video_vae_cls_tile_gather(cls: type) -> bool:
    if "_tpu_orig_init_tile_gather" in cls.__dict__:
        return False
    orig_init = getattr(cls, "__init__", None)
    if not callable(orig_init):
        return False

    @functools.wraps(orig_init)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        _install_tpu_tile_gather(self)

    cls._tpu_orig_init_tile_gather = orig_init
    cls.__init__ = __init__

    orig_set_parallel_size = getattr(cls, "set_parallel_size", None)
    if callable(orig_set_parallel_size):

        @functools.wraps(orig_set_parallel_size)
        def set_parallel_size(self: Any, *args: Any, **kwargs: Any) -> Any:
            result = orig_set_parallel_size(self, *args, **kwargs)
            _install_tpu_tile_gather(self)
            return result

        cls._tpu_orig_set_parallel_size = orig_set_parallel_size
        cls.set_parallel_size = set_parallel_size

    return True


def patch_video_vae_tile_gather(
    target: Any = None,
    *,
    import_if_missing: bool = False,
) -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once vllm-project/vllm-omni#12588
    # is merged and the vllm-omni pin includes it, then override
    # OmniTpuPlatform.supports_var_shape_tile_gather() -> False.
    #
    # Upstream:
    # 1. The released MiniMax-H3 remote-code video VAE
    #    (AutoencoderKLLegacy._all_gather_tiled_results, FL2VA/video_vae/
    #    klvae.py) gathers per-rank tile stacks of unequal length (e.g. 9
    #    tiles across 8 ranks at 768x768) with all_gather_var_shape, which
    #    first writes each rank's shape into an int64 device tensor with a
    #    slice write and all_gathers it. On torch_tpu (tpu_dist) the gathered
    #    shapes read back as zeros, so every gathered stack is empty, results
    #    stay None and tiled_decode fails with
    #    "AttributeError: 'NoneType' object has no attribute 'to'".
    # 2. MiniMaxH3VideoVAE._tile_gather_reuse_enabled (vllm_omni/diffusion/
    #    models/minimax_h3/vae.py:628-640 at vllm-omni 0.34.0) only enables
    #    its equal-shape replacement on XPU, and _persistent_tile_gather
    #    (:672-816, uint8 at :783) carves a torch.uint8 byte workspace with
    #    view(stacked.dtype) + dist.all_gather_into_tensor, which triggers
    #    dynamic bitcast / byte-workspace issues on XLA/TPU.
    #
    # Fix: on TPU, bind self.model._all_gather_tiled_results to
    # tpu_vae_tile_gather across MiniMaxH3VideoVAE.__init__ and
    # set_parallel_size. Short ranks pad to ceil(num_tiles / sp_size) with
    # zeros in the tile's float dtype, all ranks run one equal-shape
    # dist.all_gather between device sync fences, and tiles are reassembled
    # in round-robin order (results[k * sp_size + rank]).
    # -------------------------------------------------------------------------
    classes: list[type] = []
    if isinstance(target, type):
        classes.append(target)
    elif target is not None:
        cls = getattr(target, "MiniMaxH3VideoVAE", None)
        if isinstance(cls, type):
            classes.append(cls)
    vae_module = _loaded_module(VAE_MODULE)
    if vae_module is None and target is None and import_if_missing:
        try:
            vae_module = importlib.import_module(VAE_MODULE)
        except Exception as exc:  # A broken optional import must not stop startup.
            logger.warning(
                "minimax_h3 patch skipped: patch_video_vae_tile_gather: %r",
                exc,
            )
            return False
    if vae_module is not None:
        vae_cls = getattr(vae_module, "MiniMaxH3VideoVAE", None)
        if isinstance(vae_cls, type) and all(vae_cls is not c for c in classes):
            classes.append(vae_cls)
    if not classes and target is None:
        pipeline = _loaded_module(PIPELINE_MODULE)
        pipe_cls = getattr(pipeline, "MiniMaxH3VideoVAE", None)
        if isinstance(pipe_cls, type):
            classes.append(pipe_cls)
    if not classes:
        if target is not None or _loaded_module(PIPELINE_MODULE) is not None:
            logger.warning(
                "minimax_h3 patch skipped: patch_video_vae_tile_gather: "
                "MiniMaxH3VideoVAE not found"
            )
        else:
            logger.debug(
                "Skipping MiniMax-H3 video VAE tile gather patch: %s is not loaded.",
                VAE_MODULE,
            )
        return False

    patched = False
    for cls in classes:
        patched = _patch_video_vae_cls_tile_gather(cls) or patched
    if patched:
        logger.info("minimax_h3 patch installed: patch_video_vae_tile_gather")
    return patched


# -----------------------------------------------------------------------------
# DiT under Ulysses sequence parallelism.
# -----------------------------------------------------------------------------


def sequence_parallel_world_size() -> int:
    """vLLM-Omni's sequence-parallel world size, 1 when SP is not set up.

    Only reads ``parallel_state`` if it is already loaded. Its
    ``get_sp_group()`` asserts when the SP group is not initialized, which
    counts as no sequence parallelism.
    """
    module = _loaded_module(SP_PARALLEL_STATE_MODULE)
    getter = getattr(module, "get_sequence_parallel_world_size", None)
    if getter is None:
        return 1
    try:
        return int(getter())
    except AssertionError:
        return 1


def patch_ulysses_full_span_embed() -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once
    # vllm-project/vllm-omni#12590 is merged and the
    # vllm-omni pin includes it, then override
    # OmniTpuPlatform.supports_zero_size_collectives() -> False.
    #
    # Upstream: with strict Ulysses SP (ulysses_degree U > 1),
    # MiniMaxH3DiTModel._rope_local_span (minimax_h3_transformer.py:1001-1011
    # at vllm-omni 0.34.0) returns this rank's 1/U slice of the packed rows
    # (_sequence_parallel_local_span, :287-329). _embed (:1238-1344) then keeps
    # only the local rows of each modality through boolean position masks and
    # runs audio_patch_proj, a ColumnParallelLinear with gather_output=True
    # (:887-899, called at :1309), whose output is all-gathered over the TP
    # group.
    #
    # Problem on TPU: rows are packed as [text, video, audio, refs]. Under
    # Ulysses (U = 2 or 4), SP rank 0 holds no audio rows and every other rank
    # holds no text rows. On rank 0 that all_gather has a zero-size operand,
    # which XLA rejects at compile time:
    #   distributed.all_gather_into_tensor: error: dimension size of operand
    #   at 'all_gather_dim' cannot be zero
    #
    # Fix: on TPU with U > 1, _rope_local_span returns (0, seq_len), the same
    # plan upstream takes when Ulysses is not strict or seq_len % U != 0.
    # _embed and final_layer then run on all rows on every rank and sp_prepare
    # shards hidden / rope / combined over U. At U == 1, on CPU / CUDA, and
    # when SP is not set up, the upstream method runs.
    # -------------------------------------------------------------------------
    module = _loaded_module(TRANSFORMER_MODULE)
    cls = getattr(module, "MiniMaxH3DiTModel", None)
    if not isinstance(cls, type):
        if module is not None or _loaded_module(PIPELINE_MODULE) is not None:
            logger.warning(
                "minimax_h3 patch skipped: patch_ulysses_full_span_embed: "
                "%s.MiniMaxH3DiTModel not found",
                TRANSFORMER_MODULE,
            )
        else:
            logger.debug(
                "Skipping MiniMax-H3 Ulysses full-span embed TPU patch: "
                "%s is not loaded.",
                TRANSFORMER_MODULE,
            )
        return False
    if "_tpu_orig_rope_local_span" in cls.__dict__:
        return False
    original = getattr(cls, "_rope_local_span", None)
    if not callable(original):
        logger.warning(
            "minimax_h3 patch skipped: patch_ulysses_full_span_embed: "
            "_rope_local_span is not callable on %s.MiniMaxH3DiTModel",
            TRANSFORMER_MODULE,
        )
        return False

    @functools.wraps(original)
    def _rope_local_span(self: Any, seq_len: int) -> tuple[int, int]:
        if sequence_parallel_world_size() > 1 and _is_tpu(
            next(self.parameters(), None)
        ):
            return 0, seq_len
        return original(self, seq_len)

    cls._tpu_orig_rope_local_span = original
    cls._rope_local_span = _rope_local_span
    logger.info("minimax_h3 patch installed: patch_ulysses_full_span_embed")
    return True
