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
"""Static-shape and sync-free DiT denoise TPU patches for vLLM-Omni MiniMax-H3.

Covers AdaLN ExactProjectionCache bypass, fixed-width unique timestep padding,
host-built timestep tables, per-request precomputed RoPE tables, deferred
scheduler finite checks, and the sync-free denoise loop.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import types
from collections.abc import Callable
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


# -----------------------------------------------------------------------------
# Denoise loop: API contract checks, stream flush, deferred checks, host
# timestep table, and sync-free TPU loop.
# -----------------------------------------------------------------------------

SCHEDULER_MODULE = (
    "vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral"
)
SAMPLER_MODULE = "vllm_omni.diffusion.sampler"
SAMPLING_MODULE = "vllm_omni.diffusion.models.minimax_h3.sampling"

_HOST_TIME_KWARGS = frozenset(
    {"t_video", "t_audio", "imgvid_cond_timestep", "audio_ref_cond_timestep"}
)
_HOST_TABLE_KWARGS = _HOST_TIME_KWARGS | {"video_rows", "audio_rows"}
_EDIT_TIMESTEP_KWARGS = frozenset({"video_target_timesteps", "audio_target_timesteps"})
# Packed rows (branch.seq_len) above which forward_kwargs keeps upstream's table.
_HOST_TABLE_MAX_SEQ_LEN = 36_000
_DENOISE_LOOP_REQUIRED_ATTRS = (
    "MiniMaxH3Model",
    "MiniMaxH3ModelBatch",
    "SamplingState",
    "sampler_object",
    "minimax_h3_prepare_denoise_rows",
    "minimax_h3_publish_denoise_progress",
    "check_request_cancellation",
    "current_omni_platform",
)
_MINIMAX_H3_MODEL_REQUIRED_METHODS = (
    "rows_for",
    "prepare",
    "to_denoised",
    "validate_write_back",
    "write_back",
)


def _warn_skipped(helper: str, reason: str) -> None:
    logger.warning("minimax_h3 patch skipped: %s: %s", helper, reason)


def _signature_params(func: Any) -> tuple[str, ...] | None:
    try:
        return tuple(inspect.signature(func).parameters)
    except (TypeError, ValueError):
        return None


def _resolve_rf_v_to_x0(model_cls: Any) -> Callable[..., torch.Tensor] | None:
    """Resolve ``minimax_h3_rf_v_to_x0`` alongside ``MiniMaxH3Model``."""
    for mod in (
        _loaded_module(getattr(model_cls, "__module__", "")),
        _loaded_module(SAMPLING_MODULE),
        _loaded_module(SCHEDULER_MODULE),
    ):
        fn = getattr(mod, "minimax_h3_rf_v_to_x0", None) if mod is not None else None
        if callable(fn):
            return fn
    return None


def _host_timestep_table_contract(cls: type, original: Any) -> str | None:
    """Return ``None`` if ``cls`` matches the v0.34 host-table API contract."""
    if hasattr(cls, "_unique_step_timesteps"):
        return "MiniMaxH3DenoiseBranch._unique_step_timesteps already present upstream"
    fwd_params = _signature_params(original)
    if fwd_params is None:
        return "cannot inspect MiniMaxH3DenoiseBranch.forward_kwargs signature"
    missing_fwd = sorted((_HOST_TABLE_KWARGS | _EDIT_TIMESTEP_KWARGS) - set(fwd_params))
    if missing_fwd:
        return f"forward_kwargs missing expected parameters {missing_fwd}"
    fill_fn = getattr(cls, "fill_timesteps", None)
    fill_params = _signature_params(fill_fn) if callable(fill_fn) else None
    if fill_params is None:
        return "MiniMaxH3DenoiseBranch.fill_timesteps missing or uninspectable"
    missing = sorted((_HOST_TIME_KWARGS | _EDIT_TIMESTEP_KWARGS) - set(fill_params))
    if missing:
        return f"fill_timesteps missing expected parameters {missing}"
    return None


def _sync_free_denoise_loop_contract(
    module: types.ModuleType, original: Any
) -> str | None:
    """Return ``None`` if ``module``/``original`` match the v0.34 sampler contract."""
    missing_attrs = [a for a in _DENOISE_LOOP_REQUIRED_ATTRS if not hasattr(module, a)]
    if missing_attrs:
        return (
            f"denoise_loop missing helpers {missing_attrs} (0.34 sampler API required)"
        )
    model_cls = getattr(module, "MiniMaxH3Model", None)
    if not isinstance(model_cls, type):
        return "MiniMaxH3Model is not a class"
    missing_methods = [
        m
        for m in _MINIMAX_H3_MODEL_REQUIRED_METHODS
        if not callable(getattr(model_cls, m, None))
    ]
    if missing_methods:
        return f"MiniMaxH3Model missing expected methods {missing_methods}"
    if _resolve_rf_v_to_x0(model_cls) is None:
        return "minimax_h3_rf_v_to_x0 helper not available for MiniMaxH3Model"
    params = _signature_params(original)
    if params is None:
        return "cannot inspect minimax_h3_denoise_loop signature"
    param_set = set(params)
    if "on_step" in param_set and "update_progress" not in param_set:
        return "minimax_h3_denoise_loop uses legacy on_step (0.34 API required)"
    if param_set != _TPU_LOOP_EXPECTED_PARAMS:
        missing = sorted(_TPU_LOOP_EXPECTED_PARAMS - param_set)
        extra = sorted(param_set - _TPU_LOOP_EXPECTED_PARAMS)
        return f"minimax_h3_denoise_loop param drift missing={missing} extra={extra}"
    return None


_sync_tensors_fn: Callable[..., None] | None = None


def _synchronize_tensors() -> Callable[..., None]:
    global _sync_tensors_fn
    if _sync_tensors_fn is None:
        from vllm_torchtpu.utils import synchronize_tensors

        _sync_tensors_fn = synchronize_tensors
    return _sync_tensors_fn


def _flush_stream(device: Any) -> None:
    """Start materializing deferred torch_tpu ops without blocking host."""
    device = getattr(device, "device", device)
    kind = (
        device.split(":", 1)[0]
        if isinstance(device, str)
        else getattr(device, "type", None)
    )
    if kind == "tpu":
        _synchronize_tensors()(wait=False)


class _DeferredChecks:
    """Device-side results of upstream's finite / range checks for one run."""

    def __init__(self) -> None:
        self._checks: list[tuple[str, torch.Tensor, bool]] = []

    def record(self, message: str, flag: torch.Tensor, *, fails_if: bool) -> None:
        self._checks.append((message, flag, fails_if))

    def raise_first_failure(self) -> None:
        """One host read for the whole run; raise upstream's first error."""
        if not self._checks:
            return
        flags = torch.stack([flag for _, flag, _ in self._checks]).cpu().tolist()
        for (message, _, fails_if), flag in zip(self._checks, flags, strict=True):
            if bool(flag) == fails_if:
                raise ValueError(message)


_DEFERRED_CHECK_SCOPES: list[_DeferredChecks] = []


def _active_deferred_checks() -> _DeferredChecks | None:
    return _DEFERRED_CHECK_SCOPES[-1] if _DEFERRED_CHECK_SCOPES else None


def _branch_timestep_plan(
    branch: Any,
) -> tuple[torch.Tensor, tuple[int, ...], dict[tuple[int, ...], torch.Tensor]]:
    """Row groups of the branch's packed timestep table, built once on CPU.

    Group ids follow fill_timesteps (denoise_loop.py:219-268 at vllm-omni
    0.34.0): 0 = fill (text/pad, t_video), 1 = video target, 2 = video
    condition, 3 = audio target, 4 = audio reference.
    """
    plan = branch.__dict__.get("_tpu_timestep_plan")
    if plan is None:
        groups = torch.zeros(branch.seq_len, dtype=torch.long)
        img_pos, audio_pos = branch.img_pos.cpu(), branch.audio_pos.cpu()
        update, audio_update = branch.update_mask.cpu(), branch.audio_update_mask.cpu()
        if img_pos.numel():
            groups.index_copy_(0, img_pos, torch.where(update, 1, 2))
        if audio_pos.numel():
            groups.index_copy_(0, audio_pos, torch.where(audio_update, 3, 4))
        plan = (groups, tuple(torch.unique(groups).tolist()), {})
        branch._tpu_timestep_plan = plan
    return plan


def host_timestep_table(
    branch: Any,
    *,
    t_video: float,
    t_audio: float,
    imgvid_cond_timestep: float,
    audio_ref_cond_timestep: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute upstream's ``torch.unique`` timestep table on host."""
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once the vllm-omni pin includes
    # vllm-project/vllm-omni#10859.
    #
    # Upstream: MiniMaxH3DenoiseBranch.forward_kwargs builds the timestep table
    # via fill_timesteps (4 boolean-mask indexes at denoise_loop.py:257,:267)
    # and torch.unique (:210 at vllm-omni 0.34.0), causing 6 blocking host
    # syncs per step on TPU. Below _HOST_TABLE_MAX_SEQ_LEN packed rows, compute
    # the identical sorted unique values and inverse indices on host and upload
    # fresh buffers with one non-blocking stream flush.
    # -------------------------------------------------------------------------
    groups, present, inverse_by_order = _branch_timestep_plan(branch)
    values = (
        float(t_video),
        float(t_video),
        float(imgvid_cond_timestep),
        1.0 if branch.locked_audio_rows is not None else float(t_audio),
        float(audio_ref_cond_timestep),
    )
    unique, order = torch.unique(
        torch.tensor([values[group] for group in present], dtype=torch.float32),
        sorted=True,
        return_inverse=True,
    )
    key = tuple(order.tolist())
    inverse = inverse_by_order.get(key)
    if inverse is None:
        lut = torch.zeros(5, dtype=torch.int64)
        lut[list(present)] = order
        inverse = lut[groups].to(branch.device)
        inverse_by_order[key] = inverse
    return pad_unique_timesteps(unique, H3_UNIQUE_TIMESTEP_ROWS), inverse


def _without_latent_edits(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Whether a forward_kwargs call is a plain step without latent edits."""
    if args or not kwargs.keys() >= _HOST_TABLE_KWARGS:
        return False
    if kwargs.keys() - _HOST_TABLE_KWARGS - _EDIT_TIMESTEP_KWARGS:
        return False
    return all(kwargs.get(name) is None for name in _EDIT_TIMESTEP_KWARGS)


def _forward_kwargs_host_table(
    branch: Any,
    *,
    video_rows: torch.Tensor,
    audio_rows: torch.Tensor,
    **time_kwargs: float,
) -> dict[str, Any]:
    """``forward_kwargs`` (denoise_loop.py:184-217) via ``host_timestep_table``."""
    x = branch.x_base.clone()
    x[0].index_copy_(0, branch.img_pos_dev, video_rows)
    audio_x = branch.audio_x_base.clone()
    audio_x[0].index_copy_(0, branch.audio_pos_dev, audio_rows)
    _flush_stream(branch.device)  # upstream fill_timesteps first mask sync (:257)
    unique_timesteps, inverse_indices = host_timestep_table(branch, **time_kwargs)
    return {
        **branch.static_kwargs,
        "x": x,
        "audio_x": audio_x,
        "unique_timesteps": unique_timesteps.to(branch.device),
        "inverse_indices": inverse_indices,
    }


def patch_denoise_branch_timestep_rows() -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once
    # vllm-project/vllm-omni#12590 is merged and the
    # vllm-omni pin includes it, then override
    # OmniTpuPlatform.prefers_static_timestep_table() -> True.
    #
    # Upstream: MiniMaxH3DenoiseBranch.forward_kwargs builds the DiT's
    # unique_timesteps via torch.unique(timesteps) (denoise_loop.py:210 at
    # vllm-omni 0.34.0). Its length M is the number of distinct row
    # timesteps in the packed sequence (1..4 depending on task and whether
    # the step's video and audio sigmas coincide or cross the anchor
    # thresholds).
    #
    # Problem on TPU: M changes across denoise steps (e.g. M=1 on step 0 of
    # T2VA where t_v == t_a == 0, M=2 on later steps, M=3 on FL2VA/Ref2VA
    # steps) and triggers a fresh PJRT graph compilation for every distinct M.
    #
    # Fix: on TPU, pad unique_timesteps (when 0 < M < 4) to 4 rows by
    # repeating the last value. inverse_indices is unchanged (all entries
    # remain in 0..M-1), and every downstream consumer (time_embedder,
    # AdaLN projection, index_select) is row-independent, so padded rows
    # cannot affect any real token.
    # -------------------------------------------------------------------------
    module = _loaded_module(DENOISE_LOOP_MODULE)
    cls = (
        getattr(module, "MiniMaxH3DenoiseBranch", None) if module is not None else None
    )
    if cls is None:
        if module is not None or _loaded_module(PIPELINE_MODULE) is not None:
            logger.warning(
                "minimax_h3 patch skipped: patch_denoise_branch_timestep_rows: "
                "MiniMaxH3DenoiseBranch not found on %s",
                DENOISE_LOOP_MODULE,
            )
        else:
            logger.debug(
                "Skipping MiniMax-H3 timestep-table patch: %s is not loaded.",
                DENOISE_LOOP_MODULE,
            )
        return False

    if getattr(cls, "_tpu_orig_forward_kwargs", None) is not None:
        return False

    original = getattr(cls, "forward_kwargs", None)
    if not callable(original):
        logger.warning(
            "minimax_h3 patch skipped: patch_denoise_branch_timestep_rows: "
            "forward_kwargs is not callable on MiniMaxH3DenoiseBranch"
        )
        return False

    host_table_mismatch = _host_timestep_table_contract(cls, original)
    use_host_table = host_table_mismatch is None

    @functools.wraps(original)
    def forward_kwargs(self: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if (
            use_host_table
            and _without_latent_edits(args, kwargs)
            and _is_tpu(getattr(self, "device", None))
            and self.seq_len < _HOST_TABLE_MAX_SEQ_LEN
        ):
            return _forward_kwargs_host_table(
                self, **{name: kwargs[name] for name in _HOST_TABLE_KWARGS}
            )
        result = original(self, *args, **kwargs)
        unique_timesteps = result.get("unique_timesteps")
        if isinstance(unique_timesteps, torch.Tensor) and _is_tpu(unique_timesteps):
            padded = pad_unique_timesteps(unique_timesteps, H3_UNIQUE_TIMESTEP_ROWS)
            if padded is not unique_timesteps:
                result = {**result, "unique_timesteps": padded}
        return result

    cls._tpu_orig_forward_kwargs = original
    cls.forward_kwargs = forward_kwargs
    logger.info("minimax_h3 patch installed: patch_denoise_branch_timestep_rows")
    if use_host_table:
        logger.info("minimax_h3 patch installed: host_timestep_table")
    else:
        _warn_skipped("host_timestep_table", host_table_mismatch)
    return True


# -----------------------------------------------------------------------------
# Precomputed branch RoPE table on TPU.
# -----------------------------------------------------------------------------


def _has_active_reference_kv_state(
    model: Any,
    positive: Any,
    sigmas_video: Any,
    sigmas_audio: Any,
) -> bool:
    """Non-allocating predicate for whether upstream creates reference-KV state.

    Matches ``minimax_h3_denoise_loop`` (``denoise_loop.py:381-387``) and
    ``MiniMaxH3DiTModel.create_reference_kv_state``
    (``minimax_h3_transformer.py:1346-1372`` at vllm-omni 0.34.0) without
    calling ``create_reference_kv_state``. Also returns ``True`` when upstream
    would raise ``ValueError`` (invalid ``kv_offload_config``, ``vdn_config``
    set, or unsupported compaction with ``global_reference_rows > 0``) so the
    caller delegates and surfaces the exact upstream error.
    """
    if not hasattr(sigmas_video, "__len__") or not hasattr(sigmas_audio, "__len__"):
        return False
    if len(sigmas_video) != len(sigmas_audio) or len(sigmas_video) < 2:
        return False
    if not callable(getattr(model, "create_reference_kv_state", None)):
        return False
    if not hasattr(positive, "update_mask"):
        return False
    kv_offload_config = getattr(
        getattr(model, "od_config", None), "kv_offload_config", None
    )
    if kv_offload_config is None:
        return False
    try:
        from vllm_omni.diffusion.kv_offload_config import parse_reference_kv_config
    except ImportError:
        return True
    try:
        if parse_reference_kv_config(kv_offload_config) is None:
            return False
    except ValueError:
        return True
    if getattr(model, "vdn_config", None) is not None:
        return True
    update_mask = positive.update_mask
    if getattr(getattr(update_mask, "device", None), "type", "cpu") != "cpu":
        return True
    # MiniMaxH3ReferenceKVTier2State.from_config (reference_kv_cache.py:239-241)
    # returns None when global_reference_rows <= 0.
    return int((~update_mask).sum()) > 0


def patch_denoise_loop_rope_table() -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once
    # vllm-project/vllm-omni#12590 is merged and the
    # vllm-omni pin includes it, then override
    # OmniTpuPlatform.prefers_precomputed_rope_table() -> True.
    #
    # Upstream: MiniMaxH3DiTModel.forward rebuilds the [S, 96] bf16 RoPE
    # table on every denoise step unless static_kwargs["rope_table"] is set.
    # minimax_h3_denoise_loop calls positive.prepare_rope_table(model) only
    # when current_omni_platform.is_npu() (denoise_loop.py:354-355 at
    # vllm-omni 0.34.0).
    #
    # Problem on TPU: img_position_ids is constant across all denoise steps,
    # so rebuilding the [S, 96] cos/sin table per step adds redundant compute
    # and device-side position math.
    #
    # Fix: wrap minimax_h3_denoise_loop so on TPU it calls
    # positive.prepare_rope_table(model) once before running the sync-free
    # TPU loop (or delegating to upstream). Rebind pipeline_minimax_h3 and any
    # other loaded vllm_omni importer.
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
                "Skipping MiniMax-H3 RoPE table patch: %s is not loaded.",
                DENOISE_LOOP_MODULE,
            )
        return False

    marker = "_tpu_orig_minimax_h3_denoise_loop"
    original = getattr(module, marker, None)
    newly_installed = False
    loop_mismatch: str | None = None
    if original is None:
        original = getattr(module, "minimax_h3_denoise_loop", None)
        if not inspect.isfunction(original):
            logger.warning(
                "minimax_h3 patch skipped: patch_denoise_loop_rope_table: "
                "minimax_h3_denoise_loop is not a function on %s",
                DENOISE_LOOP_MODULE,
            )
            return False

        loop_mismatch = _sync_free_denoise_loop_contract(module, original)
        use_tpu_loop = loop_mismatch is None

        @functools.wraps(original)
        def minimax_h3_denoise_loop(*args: Any, **kwargs: Any) -> Any:
            # Upstream's signature is keyword-only.
            positive = kwargs.get("positive")
            model = kwargs.get("model")
            on_tpu = _is_tpu(kwargs.get("device"))
            if positive is not None and model is not None and on_tpu:
                positive.prepare_rope_table(model)
            if use_tpu_loop and on_tpu and not args:
                arguments = _tpu_denoise_loop_arguments(original, kwargs)
                if arguments is not None and not _has_active_reference_kv_state(
                    arguments["model"],
                    arguments["positive"],
                    arguments["sigmas_video"],
                    arguments["sigmas_audio"],
                ):
                    return minimax_h3_denoise_loop_tpu(module, **arguments)
            return original(*args, **kwargs)

        setattr(module, marker, original)
        module.minimax_h3_denoise_loop = minimax_h3_denoise_loop
        newly_installed = True

    rebound = _rebind_vllm_omni_importers(
        "minimax_h3_denoise_loop",
        original,
        module.minimax_h3_denoise_loop,
        exclude=module,
        priority_modules=(PIPELINE_MODULE,),
    )
    if newly_installed:
        logger.info("minimax_h3 patch installed: patch_denoise_loop_rope_table")
        if loop_mismatch is None:
            logger.info("minimax_h3 patch installed: minimax_h3_denoise_loop_tpu")
        else:
            _warn_skipped("minimax_h3_denoise_loop_tpu", loop_mismatch)
    return newly_installed or rebound


# -----------------------------------------------------------------------------
# Denoise loop: deferred finite checks and the sync-free TPU loop.
# -----------------------------------------------------------------------------


def _deferred_require_finite_tensor(
    original: Callable[[torch.Tensor, str], None],
) -> Callable[[torch.Tensor, str], None]:
    @functools.wraps(original)
    def _require_finite_tensor(tensor: torch.Tensor, name: str) -> None:
        checks = _active_deferred_checks()
        if checks is None or not _is_tpu(tensor):
            return original(tensor, name)
        # sampler.py:24-26 and scheduling_minimax_h3_euler_ancestral.py:15-17
        # at vllm-omni 0.34.0.
        checks.record(
            f"{name} must be finite", torch.isfinite(tensor).all(), fails_if=False
        )
        _flush_stream(tensor.device)
        return None

    return _require_finite_tensor


def _deferred_validate_unit_timestep(
    original: Callable[[torch.Tensor, str], None],
) -> Callable[[torch.Tensor, str], None]:
    @functools.wraps(original)
    def _validate_unit_timestep(timestep: torch.Tensor, name: str) -> None:
        checks = _active_deferred_checks()
        if (
            checks is None
            or not isinstance(timestep, torch.Tensor)
            or not _is_tpu(timestep)
        ):
            return original(timestep, name)
        # scheduling_minimax_h3_euler_ancestral.py:20-28 at vllm-omni 0.34.0.
        if not torch.is_floating_point(timestep):
            raise ValueError(f"{name} must be a floating point tensor")
        checks.record(
            f"{name} must be finite", torch.isfinite(timestep).all(), fails_if=False
        )
        _flush_stream(timestep.device)
        out_of_range = (timestep < 0) | (timestep > 1)
        checks.record(f"{name} must be in [0, 1]", out_of_range.any(), fails_if=True)
        _flush_stream(timestep.device)
        return None

    return _validate_unit_timestep


_SCHEDULER_VALIDATORS = (
    ("_require_finite_tensor", _deferred_require_finite_tensor, ("tensor", "name")),
    (
        "_validate_unit_timestep",
        _deferred_validate_unit_timestep,
        ("timestep", "name"),
    ),
)
_SAMPLER_VALIDATORS = (
    ("_require_finite_tensor", _deferred_require_finite_tensor, ("tensor", "name")),
)


def _patch_module_validators(
    module: types.ModuleType,
    validators: tuple[tuple[str, Callable[..., Any], tuple[str, ...]], ...],
) -> tuple[bool, bool]:
    newly_installed = False
    rebound = False
    for name, deferred, expected_params in validators:
        marker = f"_tpu_orig_{name}"
        original = getattr(module, marker, None)
        if original is None:
            original = getattr(module, name, None)
            if not inspect.isfunction(original):
                _warn_skipped(
                    "patch_scheduler_finite_checks",
                    f"{name} is not a function on {module.__name__}",
                )
                continue
            got_params = _signature_params(original)
            if got_params != expected_params:
                _warn_skipped(
                    "patch_scheduler_finite_checks",
                    f"{name} signature mismatch on {module.__name__} "
                    f"(expected {expected_params}, got {got_params})",
                )
                continue
            setattr(module, marker, original)
            setattr(module, name, deferred(original))
            newly_installed = True
        rebound = (
            _rebind_vllm_omni_importers(
                name, original, getattr(module, name), exclude=module
            )
            or rebound
        )
    return newly_installed, rebound


def patch_scheduler_finite_checks() -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once vllm-project/vllm-omni#11153 is merged and
    # the vllm-omni pin includes it.
    #
    # Upstream: minimax_h3_rf_v_to_x0 (scheduling_minimax_h3_euler_ancestral.py
    # :15-28, :65-73) and sampler.py (_require_finite_tensor at :24-26, called
    # from euler_eta0_step :69,:70,:85, _evaluate :191,:201, and _commit :234
    # at vllm-omni 0.34.0) validate every tensor with blocking .item() host
    # syncs on every denoise step.
    #
    # Fix: inside minimax_h3_denoise_loop_tpu, record each TPU tensor's
    # device-side check flag with a non-blocking stream flush and read all
    # flags once after the loop, raising upstream's first ValueError in order.
    # Calls outside the loop or off TPU run upstream's checks unchanged.
    # -------------------------------------------------------------------------
    sampler_mod = _loaded_module(SAMPLER_MODULE)
    if getattr(sampler_mod, "deferred_checks", None) is not None:
        _warn_skipped(
            "patch_scheduler_finite_checks",
            "upstream sampler.deferred_checks already present",
        )
        return False

    scheduler_mod = _loaded_module(SCHEDULER_MODULE)
    if scheduler_mod is None and sampler_mod is None:
        if _loaded_module(PIPELINE_MODULE) is not None:
            _warn_skipped(
                "patch_scheduler_finite_checks", f"{SCHEDULER_MODULE} is not loaded"
            )
        else:
            logger.debug(
                "Skipping scheduler finite checks: %s and %s not loaded.",
                SCHEDULER_MODULE,
                SAMPLER_MODULE,
            )
        return False

    newly_installed = False
    rebound = False
    if scheduler_mod is not None:
        sched_new, sched_rebound = _patch_module_validators(
            scheduler_mod, _SCHEDULER_VALIDATORS
        )
        newly_installed = newly_installed or sched_new
        rebound = rebound or sched_rebound
    elif _loaded_module(PIPELINE_MODULE) is not None:
        _warn_skipped(
            "patch_scheduler_finite_checks", f"{SCHEDULER_MODULE} is not loaded"
        )

    if sampler_mod is not None:
        samp_new, samp_rebound = _patch_module_validators(
            sampler_mod, _SAMPLER_VALIDATORS
        )
        newly_installed = newly_installed or samp_new
        rebound = rebound or samp_rebound
    elif _loaded_module(PIPELINE_MODULE) is not None:
        _warn_skipped(
            "patch_scheduler_finite_checks", f"{SAMPLER_MODULE} is not loaded"
        )

    if newly_installed:
        logger.info("minimax_h3 patch installed: patch_scheduler_finite_checks")
    return newly_installed or rebound


def _tpu_denoise_loop_arguments(
    original: Callable[..., Any], kwargs: dict[str, Any]
) -> dict[str, Any] | None:
    """Bound arguments if minimax_h3_denoise_loop_tpu covers this call."""
    params = _signature_params(original)
    if params is None or set(params) != _TPU_LOOP_EXPECTED_PARAMS:
        return None
    try:
        bound = inspect.signature(original).bind(**kwargs)
    except TypeError:
        return None
    bound.apply_defaults()
    arguments = dict(bound.arguments)
    model = arguments.get("model")
    positive = arguments.get("positive")
    static_kwargs = getattr(positive, "static_kwargs", None)
    if (
        arguments.get("sampler") != "euler"
        or arguments.get("video_edit") is not None
        or arguments.get("audio_edit") is not None
        or getattr(getattr(model, "arch", None), "pdd_steps", None) is not None
        or getattr(model, "pdd_steps", None) is not None
        or (
            isinstance(static_kwargs, dict)
            and static_kwargs.get("reference_kv_state") is not None
        )
    ):
        return None
    return arguments


def _branch_row_indices(
    positive: Any, device: Any
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Indices of the update / condition rows of one branch, uploaded once.

    ``(video target, video condition, audio target, audio reference)`` rows,
    from the branch's CPU masks, so a step indexes rows without a nonzero.
    """
    cached = positive.__dict__.get("_tpu_row_indices")
    if cached is None or cached[0] != str(device):
        update = positive.update_mask.cpu()
        audio_update = positive.audio_update_mask.cpu()
        indices = tuple(
            torch.nonzero(mask).flatten().to(device)
            for mask in (update, ~update, audio_update, ~audio_update)
        )
        cached = (str(device), indices)
        positive._tpu_row_indices = cached
    return cached[1]


def _make_tpu_model_adapter(
    module: types.ModuleType,
    *,
    model: Any,
    positive: Any,
    rows: tuple[torch.Tensor, torch.Tensor],
    cond_timesteps: tuple[float, float],
    target_indices: tuple[torch.Tensor, torch.Tensor],
) -> Any:
    """Build a ``MiniMaxH3Model`` subclass that replaces boolean masks and syncs."""
    base_cls = module.MiniMaxH3Model
    rf_v_to_x0 = _resolve_rf_v_to_x0(base_cls)
    assert rf_v_to_x0 is not None
    target_counts = tuple(int(idx.shape[0]) for idx in target_indices)

    class _TpuMiniMaxH3Model(base_cls):  # type: ignore[valid-type, misc]
        def rows_for(self, latents):
            model_rows = self.model_rows
            for row, idx, latent in zip(
                model_rows, target_indices, latents, strict=True
            ):
                _flush_stream(row.device)
                row.index_put_((idx,), latent)
            if self.branch.locked_audio_rows is not None:
                _flush_stream(model_rows[1].device)
                model_rows[1].index_put_(
                    (target_indices[1],), self.branch.locked_audio_rows
                )
            return tuple(model_rows)

        def to_denoised(self, prepared, velocities):
            in_rows, _model_rows, times, _ = prepared
            denoised = []
            for row, idx, t, v in zip(
                in_rows, target_indices, times, velocities, strict=True
            ):
                v_float = v.float()
                _flush_stream(row.device)
                v_target = v_float.index_select(0, idx)
                del v_float
                _flush_stream(row.device)
                x_target = row.index_select(0, idx)
                denoised.append(rf_v_to_x0(x_target, v_target, row.new_tensor(t)))
            return tuple(denoised)

        def validate_write_back(self, state):
            if self.branch.locked_audio_rows is not None:
                state.latents = (state.latents[0], self.branch.locked_audio_rows)
            checks = _active_deferred_checks()
            for row, count, latent in zip(
                self.rows, target_counts, state.latents, strict=True
            ):
                shape = (count, *row.shape[1:])
                if (
                    latent.shape != shape
                    or latent.dtype != row.dtype
                    or latent.device != row.device
                ):
                    raise ValueError(
                        "Sampled latents must match the target rows' shape, "
                        "dtype, and device"
                    )
                if checks is not None and _is_tpu(latent):
                    checks.record(
                        "Sampled latents must be finite before writing rows",
                        torch.isfinite(latent).all(),
                        fails_if=False,
                    )
                    _flush_stream(latent.device)
                elif not bool(torch.isfinite(latent).all().item()):
                    raise ValueError(
                        "Sampled latents must be finite before writing rows"
                    )

        def write_back(self, state):
            for row, idx, latent in zip(
                self.rows, target_indices, state.latents, strict=True
            ):
                _flush_stream(row.device)
                row.index_put_((idx,), latent)
            return self.rows

    return _TpuMiniMaxH3Model(
        model,
        positive,
        rows,
        (None, None),
        cond_timesteps,
    )


def minimax_h3_denoise_loop_tpu(
    module: types.ModuleType,
    *,
    model: Any,
    positive: Any,
    initial_video_rows: torch.Tensor,
    initial_audio_rows: torch.Tensor,
    keyframe_cond_rows: torch.Tensor | None,
    audio_ref_rows: torch.Tensor | None,
    video_edit: Any,
    audio_edit: Any,
    sigmas_video: list[float],
    sigmas_audio: list[float],
    device: torch.device,
    imgvid_cond_noise_aug_for_inference: float,
    audio_cond_noise_aug_for_inference: float,
    update_progress: Callable[[int, torch.Tensor, torch.Tensor], None] | None,
    step_profiler: Callable[[int], contextlib.AbstractContextManager] | None,
    sampler: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once the vllm-omni pin includes
    # vllm-project/vllm-omni#10859 and #11153.
    #
    # Upstream (vllm-omni 0.34.0 / #9088 sampler_object API): on the default
    # Euler path, minimax_h3_denoise_loop pays four per-step host sync classes
    # on TPU:
    # (1) sampler.py:24-26 _require_finite_tensor (:69,:70,:85,:191,:201,:234)
    #     and scheduling_minimax_h3_euler_ancestral.py:15-28 finite/unit checks;
    # (2) sampling.py:91,94 MiniMaxH3Model.validate_write_back
    #     (mask.count_nonzero().item() and torch.isfinite(latent).all().item());
    # (3) boolean mask indexing row[mask] at sampling.py:52,78,100 and
    #     denoise_loop.py:397;
    # (4) denoise_loop.py:405 check_request_cancellation(synchronize=True).
    #
    # Fix: precompute static integer row indices once per request
    # (_branch_row_indices), drive sampler_object("euler") with a sync-free
    # MiniMaxH3Model subclass (index_select/index_put_, static target counts,
    # deferred finite checks), avoid synchronize=True in the per-step
    # cancellation check, and read all deferred check flags in one transfer
    # after the loop. Non-Euler samplers, reference_kv_state, pdd_steps, and
    # video_edit/audio_edit delegate cleanly to upstream minimax_h3_denoise_loop.
    # Guarded by _sync_free_denoise_loop_contract.
    # -------------------------------------------------------------------------
    del video_edit, audio_edit
    if len(sigmas_video) != len(sigmas_audio):
        raise ValueError("video/audio sigma schedules must have equal length")
    if len(sigmas_video) < 2:
        raise ValueError("sigma schedules need at least 2 entries")
    if module.current_omni_platform.is_npu():
        positive.prepare_rope_table(model)
    video_rows, audio_rows = module.minimax_h3_prepare_denoise_rows(
        positive=positive,
        initial_video_rows=initial_video_rows,
        initial_audio_rows=initial_audio_rows,
        keyframe_cond_rows=keyframe_cond_rows,
        audio_ref_rows=audio_ref_rows,
        device=device,
    )
    update_idx, _cond_idx, audio_update_idx, _audio_ref_idx = _branch_row_indices(
        positive, device
    )
    adapter = _make_tpu_model_adapter(
        module,
        model=model,
        positive=positive,
        rows=(video_rows, audio_rows),
        cond_timesteps=(
            imgvid_cond_noise_aug_for_inference,
            audio_cond_noise_aug_for_inference,
        ),
        target_indices=(update_idx, audio_update_idx),
    )
    state = module.SamplingState(
        (
            video_rows.index_select(0, update_idx),
            audio_rows.index_select(0, audio_update_idx),
        ),
        (sigmas_video, sigmas_audio),
    )

    def write_back_and_update_progress(cur_state: Any) -> None:
        nonlocal video_rows, audio_rows
        adapter.validate_write_back(cur_state)
        video_rows, audio_rows = adapter.write_back(cur_state)
        if update_progress is not None:
            update_progress(cur_state.step_index - 1, video_rows, audio_rows)
        module.check_request_cancellation()

    def step_context(states: Any) -> contextlib.AbstractContextManager:
        module.check_request_cancellation()
        return (
            step_profiler(states[0].step_index)
            if step_profiler is not None
            else contextlib.nullcontext()
        )

    checks = _DeferredChecks()
    _DEFERRED_CHECK_SCOPES.append(checks)
    try:
        with torch.inference_mode():
            module.sampler_object(sampler).sample(
                module.MiniMaxH3ModelBatch({state: adapter}),
                [state],
                callback=write_back_and_update_progress,
                step_context=step_context,
            )
    except Exception:
        try:
            checks.raise_first_failure()
        except ValueError:
            raise
        except Exception:  # noqa: S110
            pass
        raise
    finally:
        _DEFERRED_CHECK_SCOPES.remove(checks)
        module.minimax_h3_publish_denoise_progress(None, None, None)
    checks.raise_first_failure()
    return video_rows, audio_rows


_TPU_LOOP_EXPECTED_PARAMS = frozenset(
    inspect.signature(minimax_h3_denoise_loop_tpu).parameters
) - {"module"}
