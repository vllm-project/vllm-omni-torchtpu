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
"""TPU FP8 quantization support for vLLM-Omni diffusion transformers.

Hooks into ``vllm_omni.quantization.factory.register_quantization_override``
for ``"fp8"`` so ``Omni(..., quantization_config="fp8")`` (or a per-component /
dict ``quantization_config`` with ``ignored_layers``) quantizes eligible DiT
``LinearBase`` projections on TPU via :class:`VllmFp8LinearMethodTPU`
(K-major ``float8_e4m3fn`` weights + per-channel ``float32`` scales + dynamic
FP8 activations in ``xla_quantized_matmul``) while keeping precision-sensitive
modulation, conditioning, refiner, boundary, and text-encoder layers in
BF16/FP32. Quantization remains OFF by default unless the caller explicitly
passes ``quantization_config="fp8"`` (or a dict selecting ``"method": "fp8"``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
        QuantizeMethodBase,
    )

logger = init_logger(__name__)

# Precision-sensitive diffusion / multimodal submodules kept unquantized (BF16)
# by default during online load-time FP8 quantization unless explicitly disabled
# with ``skip_modulation_layers=False``:
#   - AdaLN / modulation projections (zero-init shift/scale/gate, M <= 4 rows)
#   - Prompt conditioning & text-refiner blocks (executed once per request)
#   - Patch / timestep / final output heads & standalone text encoders
DEFAULT_DIFFUSION_FP8_SKIP_PATTERNS: tuple[str, ...] = (
    "*adaln_proj*",
    "*adaLN_modulation*",
    "*img_mod*",
    "*txt_mod*",
    "*scale_shift_table*",
    "condition_proj*",
    "*condition_proj*",
    "token_refiner*",
    "*token_refiner*",
    "time_embed*",
    "*time_embed*",
    "final_layer*",
    "*final_layer*",
    "*patch_proj*",
    "*patch_embed*",
    "text_encoder*",
)


_tpu_omni_fp8_config_cls: type[Any] | None = None


def _prebuild_quantized_matmul_op() -> None:
    # Builds the Pallas op before any compiled forward because building it
    # during Dynamo tracing is a graph break.
    from vllm_torchtpu.layers.adapter.linear_common import _get_quantized_matmul_op

    _get_quantized_matmul_op()


def _get_tpu_omni_fp8_config_cls() -> type[Any]:
    """Lazily define :class:`TpuOmniFp8Config` on first FP8 quantization use.

    Keeps heavy ``vllm.model_executor.layers`` and
    ``vllm_torchtpu.layers.adapter.quantization`` imports out of plugin load
    and ``OmniTpuPlatform.__init__`` when FP8 quantization is not requested.
    """
    global _tpu_omni_fp8_config_cls
    if _tpu_omni_fp8_config_cls is not None:
        return _tpu_omni_fp8_config_cls

    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
        should_ignore_layer,
    )
    from vllm_torchtpu.layers.adapter.quantization.fp8 import (
        VllmFp8Config,
        VllmFp8LinearMethodTPU,
        VllmFp8MoEMethodTPU,
        resolve_online_fp8,
    )
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedFusedMoEMethod,
        VllmUnquantizedLinearMethod,
    )

    class TpuOmniFp8Config(VllmFp8Config):
        """TPU FP8 quantization config for vLLM-Omni diffusion and omni models."""

        def __init__(
            self,
            is_checkpoint_fp8_serialized: bool = False,
            activation_scheme: str = "dynamic",
            ignored_layers: list[str] | None = None,
            weight_block_size: list[int] | None = None,
            store_dtype: str | None = None,
            skip_modulation_layers: bool = True,
        ) -> None:
            effective_ignored = list(ignored_layers or [])
            if not is_checkpoint_fp8_serialized and skip_modulation_layers:
                for pat in DEFAULT_DIFFUSION_FP8_SKIP_PATTERNS:
                    if pat not in effective_ignored:
                        effective_ignored.append(pat)
            super().__init__(
                is_checkpoint_fp8_serialized=is_checkpoint_fp8_serialized,
                activation_scheme=activation_scheme,
                ignored_layers=effective_ignored,
                weight_block_size=weight_block_size,
                store_dtype=store_dtype,
            )
            self.skip_modulation_layers = skip_modulation_layers

        def _is_skipped(self, prefix: str) -> bool:
            if not self.ignored_layers:
                return False
            return should_ignore_layer(
                prefix,
                ignore=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
                use_fnmatch=True,
            )

        def _get_checkpoint_quant_method(
            self,
            layer: torch.nn.Module,
            prefix: str,
        ) -> QuantizeMethodBase | None:
            if isinstance(layer, RoutedExperts):
                moe_config = self.get_moe_config(layer)
                if self._is_skipped(prefix):
                    return VllmUnquantizedFusedMoEMethod(moe_config)
                return VllmFp8MoEMethodTPU(self, moe_config)

            if isinstance(layer, LinearBase):
                if self._is_skipped(prefix):
                    return VllmUnquantizedLinearMethod()
                # Builds the Pallas op before any compiled forward because
                # building it during Dynamo tracing is a graph break.
                _prebuild_quantized_matmul_op()
                return VllmFp8LinearMethodTPU(
                    self, self.get_linear_config(layer), prefix=prefix
                )

            if isinstance(layer, Attention):
                return None
            return None

        def get_quant_method(
            self, layer: torch.nn.Module, prefix: str
        ) -> QuantizeMethodBase | None:
            base_method = self._get_checkpoint_quant_method(layer, prefix)
            method = resolve_online_fp8(self, layer, prefix, base_method)
            if isinstance(method, VllmFp8LinearMethodTPU):
                _prebuild_quantized_matmul_op()
            return method

    TpuOmniFp8Config.__module__ = __name__
    TpuOmniFp8Config.__qualname__ = "TpuOmniFp8Config"
    _tpu_omni_fp8_config_cls = TpuOmniFp8Config
    return TpuOmniFp8Config


def __getattr__(name: str) -> Any:
    if name == "TpuOmniFp8Config":
        return _get_tpu_omni_fp8_config_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_tpu_omni_fp8_config(**kw: Any) -> QuantizationConfig:
    """Builder registered with ``vllm_omni.quantization.factory`` for ``fp8``."""
    if kw.get("weight_scheme") == "per_channel":
        from vllm_omni.quantization.fp8_config import (
            SerializedPerChannelFp8Config,
        )

        return SerializedPerChannelFp8Config.from_config(kw)
    ignored = kw.get("ignored_layers")
    if not ignored and "modules_to_not_convert" in kw:
        ignored = kw["modules_to_not_convert"]
    return _get_tpu_omni_fp8_config_cls()(
        is_checkpoint_fp8_serialized=bool(
            kw.get("is_checkpoint_fp8_serialized", False)
        ),
        activation_scheme=str(kw.get("activation_scheme", "dynamic")),
        ignored_layers=list(ignored) if ignored is not None else None,
        weight_block_size=kw.get("weight_block_size"),
        store_dtype=kw.get("store_dtype"),
        skip_modulation_layers=bool(kw.get("skip_modulation_layers", True)),
    )


_fp8_override_registered: bool = False


def register_omni_tpu_quantization() -> bool:
    """Register TPU-native ``fp8`` quantization builder in vLLM-Omni (opt-in)."""
    # -------------------------------------------------------------------------
    # TODO: Revisit this override once vLLM-Omni natively supports TPU FP8
    # quantization config selection for diffusion models without a plugin
    # factory override.
    #
    # Upstream: vllm_omni.quantization.factory.build_quant_config (factory.py:451,
    # _build_fp8 at :98-115 in vllm-omni 0.34.0) builds CUDA-oriented
    # DiffusionFp8Config/Fp8Config by default for quantization_config="fp8",
    # which does not dispatch to VllmFp8LinearMethodTPU
    # or skip diffusion modulation/refiner/boundary projections.
    #
    # Fix: register build_tpu_omni_fp8_config via
    # register_quantization_override("fp8", ...). This is strictly opt-in and
    # remains inactive unless the user explicitly configures FP8 quantization.
    # -------------------------------------------------------------------------
    global _fp8_override_registered
    if _fp8_override_registered:
        return False
    try:
        from vllm_omni.quantization.factory import (
            register_quantization_override,
        )
    except ImportError:
        logger.warning(
            "minimax_h3 patch skipped: register_omni_tpu_quantization: "
            "vllm_omni.quantization.factory.register_quantization_override unavailable"
        )
        return False
    register_quantization_override("fp8", build_tpu_omni_fp8_config)
    _fp8_override_registered = True
    logger.info("TPU patch installed: register_omni_tpu_quantization")
    return True
