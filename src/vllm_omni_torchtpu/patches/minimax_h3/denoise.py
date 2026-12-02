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
"""Static-shape DiT denoise TPU patches for vLLM-Omni MiniMax-H3.

Covers AdaLN ExactProjectionCache bypass, fixed-width unique timestep padding,
and per-request precomputed RoPE table construction.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.patches.minimax_h3.compat import (
    PIPELINE_MODULE,
    _is_tpu,
    _loaded_module,
    _rebind_vllm_omni_importers,
)

logger = init_logger(__name__)

# -----------------------------------------------------------------------------
# DiT forward: exact AdaLN projection cache.
# -----------------------------------------------------------------------------

ADALN_CACHE_MODULE = "vllm_omni.diffusion.models.minimax_h3.adaln_cache"


def patch_adaln_projection_cache() -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once
    # vllm-project/vllm-omni#12590 is merged and the
    # vllm-omni pin includes it, then override
    # OmniTpuPlatform.prefers_exact_projection_cache() -> False.
    #
    # Upstream: MiniMaxH3DiTModel.forward calls adaln_cache.prepare(t_emb)
    # after the embedders and the token refiner (minimax_h3_transformer.py:
    # 1604-1605 at vllm-omni 0.34.0). ExactProjectionCache.prepare hashes
    # t_emb with tensor_digest, which copies it to the host
    # (exact_projection_cache.py:56-62, :175-180). Every AdaLN projection (50
    # blocks + the final layer, minimax_h3_blocks.py:736-751) then goes
    # through ExactProjectionCache.project, which at TP > 1 votes on the hit
    # with get_tp_group().all_reduce(vote).item() (exact_projection_cache.py:
    # 136-138) before it runs or skips the GEMM. The cache is on by default
    # (256 MiB, minimax_h3_transformer.py:803-850).
    #
    # Problem on TPU: under torch_tpu eager DEFER_AND_FUSE every host read is
    # a device sync, so each forward pays one digest sync plus 51 all-reduce
    # + .item() round trips, and the host cannot queue block i+1 before block
    # i has finished. Hits also execute a different (GEMM-free) program that
    # triggers extra XLA recompilation on repeated schedules.
    #
    # Fix: on TPU, prepare() leaves the cache unarmed (_input = _key = None),
    # the state upstream itself uses for max_bytes=0 and grad mode. project()
    # then returns compute() before the vote, so every forward runs the same
    # projections without a host round trip. Outputs are bit-identical. Other
    # devices keep the cache.
    # -------------------------------------------------------------------------
    module = _loaded_module(ADALN_CACHE_MODULE)
    cls = getattr(module, "MiniMaxH3RuntimeAdalnCache", None)
    if not isinstance(cls, type):
        if module is not None or _loaded_module(PIPELINE_MODULE) is not None:
            # Skipping on only some TP ranks would hang the TP all-reduce vote.
            logger.warning(
                "minimax_h3 patch skipped: patch_adaln_projection_cache: "
                "%s.MiniMaxH3RuntimeAdalnCache not found",
                ADALN_CACHE_MODULE,
            )
        else:
            logger.debug(
                "Skipping MiniMax-H3 AdaLN cache TPU patch: %s is not loaded.",
                ADALN_CACHE_MODULE,
            )
        return False
    if "_tpu_orig_prepare" in cls.__dict__:
        return False
    original = getattr(cls, "prepare", None)
    if not callable(original):
        logger.warning(
            "minimax_h3 patch skipped: patch_adaln_projection_cache: "
            "prepare is not callable on %s.MiniMaxH3RuntimeAdalnCache",
            ADALN_CACHE_MODULE,
        )
        return False

    @torch.compiler.disable
    @functools.wraps(original)
    def prepare(self: Any, embedding: torch.Tensor) -> None:
        if not _is_tpu(embedding):
            return original(self, embedding)
        self._input = None
        self._key = None
        # _sidecar_plan = None loses nothing on TPU because math_identity(device)
        # never matches a CUDA-built manifest.
        self._sidecar_plan = None
        return None

    cls._tpu_orig_prepare = original
    cls.prepare = prepare
    logger.info("minimax_h3 patch installed: patch_adaln_projection_cache")
    return True


# -----------------------------------------------------------------------------
# Denoise loop: fixed-width pad for the timestep table.
# -----------------------------------------------------------------------------

DENOISE_LOOP_MODULE = "vllm_omni.diffusion.models.minimax_h3.denoise_loop"

# Distinct row timesteps one request without latent edits can carry
# (adaln_cache.MODES): the video target (also the text and padding rows), the
# audio target, the image/video condition and the audio reference.
H3_UNIQUE_TIMESTEP_ROWS = 4


def pad_unique_timesteps(unique_timesteps: torch.Tensor, rows: int) -> torch.Tensor:
    """Pad a sorted ``[M]`` timestep table to ``[rows]`` with its last value.

    ``inverse_indices`` only address rows ``< M``, so the padded rows are
    computed but never read, and the table stays sorted. Tables that are not
    1-D, are empty, or already have ``rows`` or more entries (latent-edit
    schedules) are returned unchanged. The pad runs on the host so that the
    unpadded width never reaches a traced device program.
    """
    if unique_timesteps.dim() != 1:
        return unique_timesteps
    count = unique_timesteps.shape[0]
    if count == 0 or count >= rows:
        return unique_timesteps

    if unique_timesteps.is_cpu:
        return torch.cat((unique_timesteps, unique_timesteps[-1:].expand(rows - count)))

    host = unique_timesteps.detach().cpu()
    padded = torch.cat((host, host[-1:].expand(rows - count)))
    return padded.to(unique_timesteps.device)


def patch_denoise_branch_timestep_rows() -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once
    # vllm-project/vllm-omni#12590 is merged and the
    # vllm-omni pin includes it, then override
    # OmniTpuPlatform.prefers_static_timestep_table() -> True.
    #
    # Upstream: MiniMaxH3DenoiseBranch.forward_kwargs builds the DiT's
    # timestep table with fill_timesteps and torch.unique(timesteps,
    # sorted=True, return_inverse=True) (denoise_loop.py:184-217, :210 at
    # vllm-omni 0.34.0). Its length M is the number of distinct row
    # timesteps and changes across steps (e.g. M = 1 at step 0, M = 2 later
    # for T2VA; up to M = 4 for FL2VA / Ref2VA). t_emb [M, 2688], every
    # block's AdaLN output [3*M, 5376] (minimax_h3_blocks.py:736-751) and
    # the final layer depend on M.
    #
    # Problem on TPU: torch_tpu compiles every DiT program once per distinct M,
    # causing an extra multi-second full-DiT compilation at step 2.
    #
    # Fix: on TPU pad the timestep table to H3_UNIQUE_TIMESTEP_ROWS rows with
    # its last value so every step without latent edits runs one static set of
    # shapes. The padded rows only pass through row-independent ops (time
    # embedder, AdaLN linears) and are never gathered: inverse_indices and the
    # combined_indices derived from them are unchanged. Wider tables (latent
    # edits) and non-TPU devices keep the upstream table.
    # -------------------------------------------------------------------------
    module = _loaded_module(DENOISE_LOOP_MODULE)
    cls = getattr(module, "MiniMaxH3DenoiseBranch", None)
    if not isinstance(cls, type):
        if module is not None or _loaded_module(PIPELINE_MODULE) is not None:
            # Skipping on only some TP ranks would give them other DiT shapes.
            logger.warning(
                "minimax_h3 patch skipped: patch_denoise_branch_timestep_rows: "
                "%s.MiniMaxH3DenoiseBranch not found",
                DENOISE_LOOP_MODULE,
            )
        else:
            logger.debug(
                "Skipping MiniMax-H3 timestep table TPU patch: %s is not loaded.",
                DENOISE_LOOP_MODULE,
            )
        return False
    if "_tpu_orig_forward_kwargs" in cls.__dict__:
        return False
    original = getattr(cls, "forward_kwargs", None)
    if not callable(original):
        logger.warning(
            "minimax_h3 patch skipped: patch_denoise_branch_timestep_rows: "
            "forward_kwargs is not callable on %s.MiniMaxH3DenoiseBranch",
            DENOISE_LOOP_MODULE,
        )
        return False

    @functools.wraps(original)
    def forward_kwargs(self: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        result = original(self, *args, **kwargs)
        unique_timesteps = result.get("unique_timesteps")
        if isinstance(unique_timesteps, torch.Tensor) and _is_tpu(unique_timesteps):
            # forward_kwargs returns a fresh dict per call.
            result["unique_timesteps"] = pad_unique_timesteps(
                unique_timesteps, H3_UNIQUE_TIMESTEP_ROWS
            )
        return result

    cls._tpu_orig_forward_kwargs = original
    cls.forward_kwargs = forward_kwargs
    logger.info("minimax_h3 patch installed: patch_denoise_branch_timestep_rows")
    return True


# -----------------------------------------------------------------------------
# Denoise loop: per-request RoPE table.
# -----------------------------------------------------------------------------


def patch_denoise_loop_rope_table() -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once
    # vllm-project/vllm-omni#12590 is merged and the
    # vllm-omni pin includes it, then override
    # OmniTpuPlatform.prefers_precomputed_rope_table() -> True.
    #
    # Upstream: MiniMaxH3DiTModel.forward rebuilds the [S, 96] bf16 RoPE
    # table (rope frequencies of the packed position ids, then cos/sin) on
    # every call unless the caller passes static_kwargs["rope_table"]
    # (minimax_h3_transformer.py:1468-1497 at vllm-omni 0.34.0).
    # minimax_h3_denoise_loop builds that table once per denoise run with
    # MiniMaxH3DenoiseBranch.prepare_rope_table, but only on NPU
    # (denoise_loop.py:354-355).
    #
    # Problem on TPU: every step program repeats the position-frequency and
    # cos/sin work over S rows.
    #
    # Fix: on TPU build the table once per request before the loop, as on NPU.
    # prepare_rope_table runs the same ops on the same inputs
    # (minimax_h3_transformer.py:1013-1028), and forward validates the prepared
    # table's shape, device and dtype (:1493-1497).
    # -------------------------------------------------------------------------
    module = _loaded_module(DENOISE_LOOP_MODULE)
    if module is None:
        if _loaded_module(PIPELINE_MODULE) is not None:
            logger.warning(
                "minimax_h3 patch skipped: patch_denoise_loop_rope_table: "
                "%s is not loaded",
                DENOISE_LOOP_MODULE,
            )
        else:
            logger.debug(
                "Skipping MiniMax-H3 RoPE table TPU patch: %s is not loaded.",
                DENOISE_LOOP_MODULE,
            )
        return False
    marker = "_tpu_orig_minimax_h3_denoise_loop"
    original = getattr(module, marker, None)
    newly_installed = False
    if original is None:
        original = getattr(module, "minimax_h3_denoise_loop", None)
        if not inspect.isfunction(original):
            logger.warning(
                "minimax_h3 patch skipped: patch_denoise_loop_rope_table: "
                "minimax_h3_denoise_loop is not a function on %s",
                DENOISE_LOOP_MODULE,
            )
            return False

        @functools.wraps(original)
        def minimax_h3_denoise_loop(*args: Any, **kwargs: Any) -> Any:
            # Upstream's signature is keyword-only.
            positive = kwargs.get("positive")
            model = kwargs.get("model")
            if (
                positive is not None
                and model is not None
                and _is_tpu(kwargs.get("device"))
            ):
                positive.prepare_rope_table(model)
            return original(*args, **kwargs)

        setattr(module, marker, original)
        module.minimax_h3_denoise_loop = minimax_h3_denoise_loop
        newly_installed = True
    wrapper = module.minimax_h3_denoise_loop
    # pipeline_minimax_h3 binds the loop by name at import (:119-124).
    rebound = _rebind_vllm_omni_importers(
        "minimax_h3_denoise_loop", original, wrapper, exclude=module
    )
    if newly_installed:
        logger.info("minimax_h3 patch installed: patch_denoise_loop_rope_table")
    return newly_installed or rebound
