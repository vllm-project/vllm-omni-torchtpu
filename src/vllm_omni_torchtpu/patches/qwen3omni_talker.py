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
"""TPU patches for Qwen3 Talker stages (Qwen3-Omni and Qwen3-TTS) and Code Predictor.

Targets ``vllm-omni==0.34.0`` (where ``qwen3_code_predictor`` CustomOps already
dispatch ``forward_oot`` to ``forward_native`` on TPU):

1. Code Predictor 15-step residual AR loop (Qwen3-Omni Talker & Qwen3-TTS Talker):
   ``CodePredictorWrapper.forward`` runs 15 sequential 1-token transformer
   steps per 80 ms frame (5 layers, hidden size 1024) with Gumbel-max sampling.
   When invoked with TPU tensors, the wrapper keeps the small 5-layer predictor
   on CPU (requiring ``tensor_parallel_size=1`` and CPU RNG generators), runs
   upstream ``CodePredictorWrapper.forward`` via ``_setup_compile()``, and
   moves the returned codes (and optional projected buffer) back to TPU.

2. Qwen3-Omni Talker preprocess:
   Detaches ``update_dict["codes"]["audio"]`` to CPU during prefill so
   inter-stage serialization never touches a TPU tensor.

TODO(vllm-project/vllm-omni-torchtpu#22): migrate patch registration to the
lifecycle-staged patch registry and retire once vllm-omni supports native TPU
execution for Qwen3 Talker stages.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from vllm_omni.model_executor.models.common import qwen3_code_predictor as cp
from vllm_omni.model_executor.models.qwen3_omni import (
    qwen3_omni as qwen3_omni_mod,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_QWEN3_OMNI_TALKER_ARCHS = frozenset(
    {
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen3OmniMoeTalkerForConditionalGeneration",
    }
)
_QWEN3_CODE_PREDICTOR_ARCHS = _QWEN3_OMNI_TALKER_ARCHS | frozenset(
    {
        "Qwen3TTSTalkerForConditionalGeneration",
    }
)


def _require_cpu_generator(gen: torch.Generator | None, name: str) -> None:
    if gen is not None and gen.device.type != "cpu":
        raise NotImplementedError(
            f"CodePredictorWrapper CPU offload on TPU requires CPU RNG generators "
            f"({name} is on {gen.device.type!r})."
        )


def _validate_cpu_offload_preconditions(
    codec_embeddings: Sequence[Any],
    generator: torch.Generator | None,
    generators: Sequence[torch.Generator | None] | None,
) -> None:
    """Reject configs unsupported by single-chip CPU CodePredictor offload."""
    for emb in codec_embeddings:
        tp_size = getattr(emb, "tp_size", 1)
        if tp_size > 1:
            raise NotImplementedError(
                "CodePredictorWrapper CPU offload on TPU requires "
                f"tensor_parallel_size=1 (got VocabParallelEmbedding "
                f"tp_size={tp_size})."
            )
    _require_cpu_generator(generator, "generator")
    if generators is not None:
        for idx, gen in enumerate(generators):
            _require_cpu_generator(gen, f"generators[{idx}]")


def _cpu_offloaded_cp_forward(
    self: Any,
    layer0_code: torch.Tensor,
    layer0_embed: torch.Tensor,
    last_talker_hidden: torch.Tensor,
    do_sample: bool = True,
    temperature: float = 0.9,
    top_k: int = 50,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
    generators: Sequence[torch.Generator | None] | None = None,
    sample_uniforms: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run ``CodePredictorWrapper.forward`` on CPU for TPU inputs.

    Delegates the residual autoregressive loop and ``_setup_compile()`` directly
    to the unpatched ``vllm-omni@0.34.0`` ``CodePredictorWrapper.forward``
    (``vllm_omni/model_executor/models/common/qwen3_code_predictor.py``).
    """
    orig_forward = cp.CodePredictorWrapper._tpu_orig_forward
    device = layer0_code.device
    if device.type == "tpu":
        _validate_cpu_offload_preconditions(
            self.model.codec_embedding, generator, generators
        )
        if next(self.parameters()).device.type != "cpu":
            self.to("cpu")
            # Force upstream _setup_compile() to rebind cached lists/buffers on CPU.
            self._compiled_model_fwd = None
            self._compiled_kv_fwd = None
        result = orig_forward(
            self,
            layer0_code=layer0_code.cpu(),
            layer0_embed=layer0_embed.cpu(),
            last_talker_hidden=last_talker_hidden.cpu(),
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
            generators=generators,
            sample_uniforms=(
                sample_uniforms.cpu() if sample_uniforms is not None else None
            ),
        )
        if isinstance(result, tuple):
            codes, proj_buf = result
            return codes.to(device=device), proj_buf.to(device=device)
        return result.to(device=device)
    return orig_forward(
        self,
        layer0_code,
        layer0_embed,
        last_talker_hidden,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        generator=generator,
        generators=generators,
        sample_uniforms=sample_uniforms,
    )


def _detach_talker_preprocess(
    self: Any,
    input_ids: torch.Tensor,
    input_embeds: torch.Tensor,
    *args: Any,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Detach prefill ``update_dict['codes']['audio']`` to CPU on TPU.

    Wraps ``vllm-omni@0.34.0``
    ``Qwen3OmniMoeForConditionalGeneration.talker_preprocess``
    (``vllm_omni/model_executor/models/qwen3_omni/qwen3_omni.py``).
    """
    orig_preprocess = (
        qwen3_omni_mod.Qwen3OmniMoeForConditionalGeneration._tpu_orig_talker_preprocess
    )
    ids, embeds, update_dict = orig_preprocess(
        self, input_ids, input_embeds, *args, **kwargs
    )
    codes = update_dict.get("codes")
    if codes is not None and "audio" in codes:
        codes["audio"] = codes["audio"].detach().cpu()
    return ids, embeds, update_dict


def maybe_patch_qwen3_omni_talker(
    architectures: Sequence[str] | None = None,
) -> bool:
    """Apply TPU patches for Qwen3-Omni / Qwen3-TTS Talker and Code Predictor.

    Patches ``CodePredictorWrapper.forward`` for Qwen3-Omni Talker and
    Qwen3-TTS Talker checkpoints
    (``Qwen3TTSTalkerCodePredictorForConditionalGenerationVLLM`` subclasses
    ``CodePredictorWrapper`` and delegates via ``super().forward``),
    and patches ``Qwen3OmniMoeForConditionalGeneration.talker_preprocess`` for
    Qwen3-Omni checkpoints. Returns ``True`` when any target is newly patched,
    and ``False`` when ``architectures`` does not match or all applicable
    patches are already installed.
    """
    if not architectures:
        return False
    want_cp = bool(_QWEN3_CODE_PREDICTOR_ARCHS.intersection(architectures))
    want_omni_preprocess = bool(_QWEN3_OMNI_TALKER_ARCHS.intersection(architectures))
    if not want_cp and not want_omni_preprocess:
        return False

    patched = False
    if want_cp and cp.CodePredictorWrapper.forward is not _cpu_offloaded_cp_forward:
        cp.CodePredictorWrapper._tpu_orig_forward = cp.CodePredictorWrapper.forward
        cp.CodePredictorWrapper.forward = _cpu_offloaded_cp_forward
        patched = True

    if want_omni_preprocess:
        omni_cls = qwen3_omni_mod.Qwen3OmniMoeForConditionalGeneration
        if omni_cls.talker_preprocess is not _detach_talker_preprocess:
            omni_cls._tpu_orig_talker_preprocess = omni_cls.talker_preprocess
            omni_cls.talker_preprocess = _detach_talker_preprocess
            patched = True

    if patched:
        logger.info("Applied TPU patch: Qwen3 Talker and Code Predictor.")
    return patched
