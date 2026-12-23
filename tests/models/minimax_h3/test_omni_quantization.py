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
"""CPU unit tests for TpuOmniFp8Config layer quantization policy."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import torch
from vllm.model_executor.layers.linear import LinearBase
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
    _resolve_component_quant_config,
    _resolve_minimax_h3_text_encoder_quant_config,
)
from vllm_omni.quantization.factory import build_quant_config
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedLinearMethod,
)

from vllm_omni_torchtpu import quantization
from vllm_omni_torchtpu.quantization import (
    TpuOmniFp8Config,
    build_tpu_omni_fp8_config,
    register_omni_tpu_quantization,
)


def _capture_logs(monkeypatch) -> tuple[list[str], list[str]]:
    infos: list[str] = []
    warnings: list[str] = []

    def _fmt(msg, *args):
        return msg % args if args else str(msg)

    monkeypatch.setattr(
        quantization.logger, "info", lambda msg, *a: infos.append(_fmt(msg, *a))
    )
    monkeypatch.setattr(
        quantization.logger, "warning", lambda msg, *a: warnings.append(_fmt(msg, *a))
    )
    return infos, warnings


def test_tpu_omni_fp8_config_minimax_h3_blocks_2_to_46_policy() -> None:
    register_omni_tpu_quantization()
    ignored_boundary = [
        "blocks.0.*",
        "blocks.1.*",
        "blocks.47.*",
        "blocks.48.*",
        "blocks.49.*",
    ]
    cfg = build_quant_config(
        {
            "transformer": {
                "method": "fp8",
                "ignored_layers": ignored_boundary,
            },
            "default": None,
        }
    )
    dit_cfg = _resolve_component_quant_config(cfg, "transformer")
    assert isinstance(dit_cfg, TpuOmniFp8Config)
    assert not dit_cfg.is_checkpoint_fp8_serialized
    assert _resolve_minimax_h3_text_encoder_quant_config(cfg) is None

    dummy = LinearBase(128, 128, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1)
    for skipped_prefix in (
        "blocks.0.attn.qkv_proj",
        "blocks.1.mlp.fc1",
        "blocks.47.attn.qkv_proj",
        "blocks.48.mlp.fc2",
        "blocks.49.attn.out_proj",
        "blocks.5.adaln_proj.linear",
        "condition_proj",
        "token_refiner.blocks.0.attn.qkv_proj",
        "token_refiner.blocks.1.mlp.fc1",
        "time_embedder.proj_in",
        "video_patch_proj",
        "audio_patch_proj",
        "final_layer.adaln_proj.linear",
        "final_layer.video_proj",
        "text_encoder.model.layers.0.self_attn.qkv_proj",
    ):
        method = dit_cfg.get_quant_method(dummy, skipped_prefix)
        assert isinstance(method, VllmUnquantizedLinearMethod), skipped_prefix

    for quant_prefix in (
        "blocks.2.attn.qkv_proj",
        "blocks.2.attn.out_proj",
        "blocks.25.mlp.fc1",
        "blocks.46.mlp.fc2",
    ):
        method = dit_cfg.get_quant_method(dummy, quant_prefix)
        assert isinstance(method, VllmFp8LinearMethodTPU), quant_prefix


def test_tpu_omni_fp8_is_opt_in_and_respects_flags() -> None:
    register_omni_tpu_quantization()
    assert build_quant_config(None) is None
    assert _resolve_component_quant_config(None, "transformer") is None

    # skip_modulation_layers=False quantizes adaln_proj too unless explicitly ignored.
    cfg_no_skip = build_tpu_omni_fp8_config(skip_modulation_layers=False)
    assert isinstance(cfg_no_skip, TpuOmniFp8Config)
    dummy = LinearBase(128, 128, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1)
    assert isinstance(
        cfg_no_skip.get_quant_method(dummy, "blocks.5.adaln_proj.linear"),
        VllmFp8LinearMethodTPU,
    )

    # modules_to_not_convert alias maps to ignored_layers.
    cfg_alias = build_tpu_omni_fp8_config(
        modules_to_not_convert=["blocks.2.*"],
        skip_modulation_layers=False,
    )
    assert isinstance(
        cfg_alias.get_quant_method(dummy, "blocks.2.attn.qkv_proj"),
        VllmUnquantizedLinearMethod,
    )


def test_register_omni_tpu_quantization_logging_and_import_error(monkeypatch) -> None:
    infos, warnings = _capture_logs(monkeypatch)
    monkeypatch.setattr(quantization, "_fp8_override_registered", False)
    assert register_omni_tpu_quantization() is True
    assert "TPU patch installed: register_omni_tpu_quantization" in infos
    assert register_omni_tpu_quantization() is False
    assert not warnings

    monkeypatch.setattr(quantization, "_fp8_override_registered", False)
    monkeypatch.setitem(sys.modules, "vllm_omni.quantization.factory", None)
    assert register_omni_tpu_quantization() is False
    assert any(
        "minimax_h3 patch skipped: register_omni_tpu_quantization:" in w
        for w in warnings
    )


def test_plugin_import_does_not_eagerly_import_fp8_or_layers() -> None:
    """Fresh-interpreter check: plugin load keeps FP8 and layer imports lazy."""
    script = textwrap.dedent(
        """
        import sys
        import types

        import vllm_omni_torchtpu
        import vllm_omni_torchtpu.patches
        import vllm_omni_torchtpu.quantization as quantization

        forbidden = (
            "vllm.model_executor.layers",
            "vllm_torchtpu.layers.adapter",
            "vllm_omni.quantization.fp8_config",
        )
        loaded = sorted(
            name
            for name in sys.modules
            if any(name == p or name.startswith(p + ".") for p in forbidden)
        )
        assert not loaded, f"plugin import loaded forbidden modules: {loaded}"
        assert quantization._tpu_omni_fp8_config_cls is None

        # Registering against a lightweight factory also loads no layer/FP8 modules.
        registered = {}
        fake_factory = types.ModuleType("vllm_omni.quantization.factory")
        fake_factory.register_quantization_override = (
            lambda method, builder: registered.setdefault(method, builder)
        )
        sys.modules["vllm_omni"] = types.ModuleType("vllm_omni")
        sys.modules["vllm_omni.quantization"] = types.ModuleType(
            "vllm_omni.quantization"
        )
        sys.modules["vllm_omni.quantization.factory"] = fake_factory

        assert quantization.register_omni_tpu_quantization() is True
        assert registered["fp8"] is quantization.build_tpu_omni_fp8_config
        loaded_after = sorted(
            name
            for name in sys.modules
            if any(name == p or name.startswith(p + ".") for p in forbidden)
        )
        assert not loaded_after, (
            f"register_omni_tpu_quantization loaded forbidden modules: {loaded_after}"
        )
        assert quantization._tpu_omni_fp8_config_cls is None
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"subprocess exited with {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\n"
        f"stderr:\n{proc.stderr}"
    )


def test_omni_tpu_platform_init_keeps_fp8_adapters_lazy() -> None:
    """Fresh-interpreter check: OmniTpuPlatform() defers FP8 adapter imports."""
    script = textwrap.dedent(
        """
        import sys

        from vllm_omni_torchtpu import quantization
        from vllm_omni_torchtpu.platform import OmniTpuPlatform

        OmniTpuPlatform()

        forbidden = (
            "vllm_torchtpu.layers.adapter",
            "vllm.model_executor.layers.quantization.compressed_tensors.utils",
            "vllm_omni.quantization.fp8_config",
        )
        loaded = sorted(
            name
            for name in sys.modules
            if any(name == p or name.startswith(p + ".") for p in forbidden)
        )
        assert not loaded, f"OmniTpuPlatform() eagerly loaded FP8 modules: {loaded}"
        assert quantization._tpu_omni_fp8_config_cls is None
        assert quantization._fp8_override_registered is True

        # Only requesting FP8 quantization constructs TpuOmniFp8Config.
        from vllm_omni.quantization.factory import build_quant_config

        cfg = build_quant_config("fp8")
        assert isinstance(cfg, quantization.TpuOmniFp8Config)
        assert "vllm_torchtpu.layers.adapter.quantization.fp8" in sys.modules
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"subprocess exited with {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\n"
        f"stderr:\n{proc.stderr}"
    )


_REGISTERED_QUANT_STUB_OPS: dict[str, object] = {}


def test_fp8_linear_method_prebuilds_quantized_matmul_op_for_zero_graph_breaks(
    monkeypatch,
) -> None:
    """FP8 init builds quantized_matmul_kernel eagerly so torch.compile has 0 breaks."""
    from vllm_torchtpu.layers.adapter import linear_common

    stub_calls: list[str] = []

    def fake_jax_op(name: str, fn, *args, **kwargs):
        del fn, args, kwargs
        stub_calls.append(name)
        if name in _REGISTERED_QUANT_STUB_OPS:
            return _REGISTERED_QUANT_STUB_OPS[name]

        @torch.library.custom_op(name, mutates_args=())
        def _cpu_op(
            x: torch.Tensor,
            w_q: torch.Tensor,
            w_s: torch.Tensor,
            w8a16_max_rows: int = 0,
        ) -> torch.Tensor:
            del w8a16_max_rows
            return (x.float() @ w_q.float()).to(x.dtype) * w_s.to(x.dtype)

        @_cpu_op.register_fake
        def _(
            x: torch.Tensor,
            w_q: torch.Tensor,
            w_s: torch.Tensor,
            w8a16_max_rows: int = 0,
        ) -> torch.Tensor:
            del w_s, w8a16_max_rows
            return torch.empty(
                x.shape[0], w_q.shape[-1], dtype=x.dtype, device=x.device
            )

        _REGISTERED_QUANT_STUB_OPS[name] = _cpu_op
        return _cpu_op

    monkeypatch.setattr(linear_common.pallas, "jax_op", fake_jax_op)
    monkeypatch.setattr(linear_common, "_quantized_matmul_kernel_op", None)

    cfg = build_tpu_omni_fp8_config(ignored_layers=["blocks.0.*"])
    dummy_base = LinearBase(64, 64, params_dtype=torch.bfloat16, tp_rank=0, tp_size=1)

    # Skipped (BF16) layers must not build the FP8 Pallas op.
    skipped_method = cfg.get_quant_method(dummy_base, "blocks.0.attn.qkv_proj")
    assert isinstance(skipped_method, VllmUnquantizedLinearMethod)
    assert linear_common._quantized_matmul_kernel_op is None
    assert stub_calls == []

    # First FP8 linear method creation eagerly builds the op once.
    fp8_method = cfg.get_quant_method(dummy_base, "blocks.2.attn.qkv_proj")
    assert isinstance(fp8_method, VllmFp8LinearMethodTPU)
    assert linear_common._quantized_matmul_kernel_op is not None
    assert stub_calls == ["pallas::quantized_matmul_kernel"]

    # Subsequent FP8 linear methods reuse the already-built op.
    fp8_method_2 = cfg.get_quant_method(dummy_base, "blocks.3.attn.qkv_proj")
    assert isinstance(fp8_method_2, VllmFp8LinearMethodTPU)
    assert stub_calls == ["pallas::quantized_matmul_kernel"]

    class _Fp8LinearModule(torch.nn.Module):
        def __init__(self, method: VllmFp8LinearMethodTPU) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(64, 64, dtype=torch.bfloat16), requires_grad=False
            )
            self.weight_scale = torch.nn.Parameter(
                torch.ones(64, dtype=torch.float32), requires_grad=False
            )
            self.quant_method = method

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.quant_method.apply(self, x, None)

    torch.manual_seed(0)
    mod = _Fp8LinearModule(fp8_method)
    x = torch.randn(4, 64, dtype=torch.bfloat16)

    torch._dynamo.reset()
    try:
        with torch.no_grad():
            eager_out = mod(x)
            explanation = torch._dynamo.explain(mod)(x)
        assert explanation.graph_count == 1, explanation
        assert explanation.graph_break_count == 0, explanation.break_reasons

        torch._dynamo.reset()
        graphs = []

        def recording_backend(gm, example_inputs):
            del example_inputs
            graphs.append(gm)
            return gm.forward

        compiled = torch.compile(
            mod, backend=recording_backend, fullgraph=True, dynamic=False
        )
        with torch.no_grad():
            compiled_out = compiled(x)
        assert len(graphs) == 1
        torch.testing.assert_close(compiled_out, eager_out, rtol=0, atol=0)
    finally:
        torch._dynamo.reset()
