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
"""Load-time fusion of LightX2V Turbo LoRAs into the MiniMax-H3 checkpoint.

vLLM-Omni serves ``lightx2v/Minimax-h3-Turbo`` adapters on the dynamic LoRA
route (``lora_backend="peft"``), which keeps the rank-128 factors separate and
cannot be combined with online FP8 quantization of the DiT. With
``lora_backend="distill"`` and ``lora_path`` naming one Turbo ``.safetensors``
file, this patch instead adds ``(alpha / rank) * lora_scale * (B @ A)`` to every
targeted weight in FP32 while the checkpoint streams into the pipeline, before
any sharding or online quantization, and marks the LoRA as fused so the worker
skips the dynamic LoRA manager.

The sigma ladder is not touched: a fused Turbo adapter samples on the uniform
shifted schedule, so ``num_inference_steps`` is the number of denoiser
forwards and ``flow_shift`` / ``audio_flow_shift`` come from the request.
"""

from __future__ import annotations

import sys
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

PIPELINE_MODULE = "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3"

_PATCHED_ATTR = "_tpu_turbo_lora_fusion_patched"


def resolve_tpu_turbo_fusion(od_config: Any, pipeline: Any) -> tuple[str, Any] | None:
    """Build the checkpoint-stream fusion for a LightX2V Turbo LoRA.

    Returns ``(checkpoint prefix, FastH3WeightFusion)`` or ``None`` when
    ``lora_backend`` is not ``distill`` or ``lora_path`` does not name a
    MiniMax-H3 Turbo artifact. The prefix is the DiT stream the adapter
    belongs to: ``transformer.`` for FL2VA/T2VA adapters, and for Ref2VA
    adapters ``transformer.`` on the ``ref2va`` partition or
    ``transformers_ref.`` on ``combined``.
    """
    lora_backend = getattr(od_config, "lora_backend", None)
    backend_val = str(getattr(lora_backend, "value", lora_backend) or "").lower()
    if backend_val != "distill":
        return None
    lora_path = getattr(od_config, "lora_path", None)
    if isinstance(lora_path, (list, tuple)):
        if len(lora_path) != 1:
            return None
        lora_path = lora_path[0]
    if not lora_path:
        return None

    from safetensors import safe_open
    from vllm_omni.diffusion.models.minimax_h3 import fasth3
    from vllm_omni.diffusion.models.minimax_h3 import lora as h3_lora

    lora_file = h3_lora._select_turbo_file(lora_path)
    if lora_file is None:
        return None
    spec = h3_lora.parse_turbo_filename(lora_file.name)
    if spec is None:
        return None

    partition = str(getattr(pipeline, "partition", "fl2va"))
    if spec.task_family == "ref2v":
        if partition == "ref2va":
            target_prefix = "transformer."
            target_dit = getattr(pipeline, "transformer", None)
        elif getattr(pipeline, "transformers_ref", None) is not None:
            target_prefix = "transformers_ref."
            target_dit = pipeline.transformers_ref
        else:
            raise ValueError(
                f"{spec.filename} is a Ref2VA Turbo artifact, "
                f"but partition={partition!r} has no Ref2VA transformer loaded."
            )
    else:
        if partition == "ref2va":
            raise ValueError(
                f"{spec.filename} is an FL2VA/T2VA Turbo artifact, "
                f"but partition={partition!r} loads only Ref2VA."
            )
        target_prefix = "transformer."
        target_dit = getattr(pipeline, "transformer", None)

    if target_dit is None:
        return None

    with safe_open(lora_file, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        raw_alpha = metadata.get("alpha")
        alpha = float(raw_alpha) if raw_alpha is not None else float(spec.alpha)
        # Validates the published 52-block x 6-projection layout and swaps the
        # diffusers [value, gate] lora_B rows of ff.net.0.proj to H3's
        # gate-first mlp.fc1 order.
        tensors = h3_lora._validate_and_convert_tensors(checkpoint)

    raw_scale = getattr(od_config, "lora_scale", 1.0)
    if isinstance(raw_scale, (list, tuple)):
        raw_scale = raw_scale[0] if raw_scale else 1.0
    lora_scale = float(1.0 if raw_scale is None else raw_scale)
    eff_scale = (alpha / float(spec.rank)) * lora_scale

    patches: dict[str, Any] = {}
    for name, tensor in tensors.items():
        split = fasth3._split_adapter_key(name)
        if split is None:
            raise ValueError(f"Unrecognized Turbo LoRA key: {name!r}")
        module, role = split
        target = fasth3._resolve_native_target(module)
        if target is None:
            raise ValueError(f"Unsupported Turbo LoRA target module: {module!r}")
        native_module, layout, _ = target
        # _validate_and_convert_tensors already swapped the fc1 halves, so a
        # second swap inside FastH3WeightFusion.fuse would undo it.
        eff_layout = fasth3._PLAIN if layout == fasth3._SWAP_HALVES else layout
        native_param = f"{native_module}.weight"
        patch = patches.setdefault(native_param, fasth3._ParamPatch(layout=eff_layout))
        if role == "lora_b":
            tensor = tensor.to(torch.float32) * eff_scale
        elif role != "lora_a":
            raise ValueError(f"Unexpected Turbo LoRA tensor role {role!r} for {name!r}")
        a, b = patch.low_rank.get(eff_layout, (None, None))
        patch.low_rank[eff_layout] = (tensor, b) if role == "lora_a" else (a, tensor)

    fusion = fasth3.FastH3WeightFusion(
        source=lora_file,
        patches=patches,
        head_dim=target_dit.arch.attention_head_dim,
        requires_vsa=False,
    )
    logger.info(
        "Prepared TPU load-time Turbo LoRA fusion %s -> %s "
        "(rank=%d, alpha=%g, scale=%g, eff_scale=%g, lora_tensors=%d, params=%d)",
        spec.filename,
        target_prefix,
        spec.rank,
        alpha,
        lora_scale,
        eff_scale,
        len(tensors),
        len(patches),
    )
    return target_prefix, fusion


def patch_minimax_h3_turbo_lora_fusion(pipeline_module: Any = None) -> bool:
    """Fuse ``lora_backend="distill"`` Turbo adapters while weights load.

    The fusion is resolved lazily, on the first ``load_weights`` or
    ``lora_is_fused`` access, because the patch is installed while
    ``MiniMaxH3Pipeline.__init__`` is still on the call stack.
    """
    module = pipeline_module or sys.modules.get(PIPELINE_MODULE)
    if module is None:
        return False
    pipe_cls = getattr(module, "MiniMaxH3Pipeline", None)
    if pipe_cls is None or getattr(pipe_cls, _PATCHED_ATTR, False):
        return False
    orig_load_weights = getattr(pipe_cls, "load_weights", None)
    if not callable(orig_load_weights):
        return False

    def _ensure_tpu_turbo_fusion(self: Any) -> tuple[str, Any] | None:
        if getattr(self, "_tpu_turbo_fusion_resolved", False):
            return getattr(self, "_tpu_turbo_fusion", None)
        self._tpu_turbo_fusion_resolved = True
        self._tpu_turbo_fusion = None
        if (
            getattr(self, "_fasth3", None) is None
            and getattr(self, "_vdn", None) is None
            and getattr(self, "_regenerate", None) is None
        ):
            self._tpu_turbo_fusion = resolve_tpu_turbo_fusion(
                getattr(self, "od_config", None), self
            )
        return self._tpu_turbo_fusion

    def _tpu_load_weights(self: Any, weights: Any) -> set[str]:
        turbo_fusion = _ensure_tpu_turbo_fusion(self)
        if turbo_fusion is None:
            return orig_load_weights(self, weights)
        target_prefix, fusion = turbo_fusion

        def _fused_stream(raw_weights: Any) -> Any:
            for name, tensor in raw_weights:
                if name.startswith(target_prefix):
                    yield name, fusion.fuse(name[len(target_prefix) :], tensor)
                else:
                    yield name, tensor

        loaded_with_prefix = orig_load_weights(self, _fused_stream(weights))
        sub_loaded = {
            n[len(target_prefix) :]
            for n in loaded_with_prefix
            if n.startswith(target_prefix)
        }
        # Raises if any adapter delta never met its parameter.
        fusion.validate_fully_applied(sub_loaded)
        logger.info(
            "Fused Turbo LoRA %s into %s at load time.",
            fusion.source.name,
            target_prefix,
        )
        return loaded_with_prefix

    def _get_lora_is_fused(self: Any) -> bool:
        return bool(
            getattr(self, "_fasth3", None) is not None
            or getattr(self, "_vdn", None) is not None
            or getattr(self, "_regenerate", None) is not None
            or _ensure_tpu_turbo_fusion(self) is not None
            or getattr(self, "_tpu_lora_is_fused_flag", False)
        )

    def _set_lora_is_fused(self: Any, value: bool) -> None:
        self._tpu_lora_is_fused_flag = bool(value)

    pipe_cls._tpu_orig_load_weights = orig_load_weights
    pipe_cls.load_weights = _tpu_load_weights
    pipe_cls.lora_is_fused = property(_get_lora_is_fused, _set_lora_is_fused)
    setattr(pipe_cls, _PATCHED_ATTR, True)
    logger.info("Applied TPU patch: MiniMax-H3 load-time Turbo LoRA fusion.")
    return True
